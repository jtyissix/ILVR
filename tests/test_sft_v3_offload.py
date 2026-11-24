"""CPU coverage of the v2 CPU-offload training loop."""
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
from pytest import MonkeyPatch
from sft_v3.sft2.config import Stage2Config


def test_default_configs_select_zero2_and_cpu_optimizer_offload():
    from sft_v3.sft1.config import WarmupConfig
    from src.sft1.train import configure_deepspeed as configure_sft1
    from sft_v3.sft2.config import configure_deepspeed as configure_sft2
    stage1 = configure_sft1(WarmupConfig.load())
    stage2 = configure_sft2(Stage2Config.load())
    assert stage1['zero_optimization']['stage'] == 2
    assert not stage1['zero_optimization'].get('offload_optimizer')
    assert stage2['zero_optimization']['stage'] == 2
    assert stage2['zero_optimization']['offload_optimizer'] == {'device': 'cpu', 'pin_memory': True}
    assert not stage2['zero_optimization'].get('offload_param')
    assert stage2['zero_force_ds_cpu_optimizer'] is True


def test_cpu_adam_constructor_preserves_all_v2_parameter_groups():
    from sft_v3.sft2.train import create_optimizer, optimizer_groups
    from tests.test_sft_v3_model import make_model
    model = make_model(2)
    captured = {}
    sentinel = object()
    def constructor(groups, **kwargs):
        captured.update(groups=groups, kwargs=kwargs)
        return sentinel
    with MonkeyPatch.context() as modules:
        modules.setitem(sys.modules, 'deepspeed.ops.adam', SimpleNamespace(DeepSpeedCPUAdam=constructor))
        assert create_optimizer(model, model.recipe) is sentinel
    expected = optimizer_groups(model, model.recipe)
    assert len(captured['groups']) == len(expected)
    for actual, wanted in zip(captured['groups'], expected):
        assert [id(p) for p in actual['params']] == [id(p) for p in wanted['params']]
        assert actual['lr'] == wanted['lr']
        assert actual['weight_decay'] == wanted['weight_decay']
    assert captured['kwargs'] == dict(betas=(.9, .999), eps=1e-8,
                                     adamw_mode=True, fp32_optimizer_states=True)


class OffloadLaunchAndCacheTest(unittest.TestCase):
    def test_independent_train_loop_reaches_metrics_checkpoint_export_and_completion(self):
        """Run actual tiny four-loss forward/backward; only CUDA/DS are replaced.

        Native offload/collective correctness has a separate multiprocess test.
        This catches dependency/import regressions in the standalone loop itself.
        """
        from sft_v3.sft2 import train as training
        from tests import test_sft2_deepspeed as fixture
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
            stack.enter_context(patch.object(fixture, "ACCUMULATION", 4))
            config = Stage2Config(kv_cache_layer=2, fusion_dim=16, fusion_heads=2, fusion_ffn_dim=32,
                                  attention_backend='sdpa', gradient_accumulation_steps=4).resolve_paths()
            config.output_dir, config.max_steps, config.num_workers = temporary, 1, 0
            config.warmup_ratio = 0.
            config.epochs = 1
            from tests.test_sft_v3_model import make_model
            model = make_model(2, gradient_accumulation_steps=4)
            model.recipe = config
            model.model_config.to_dict = lambda: {"hidden_size": 24}
            visual = torch.nn.Linear(3, 24)
            local = fixture.rank_window(0, 1, 0)
            batches = []
            for batch, features in local:
                batch["sample_count"] = int(batch["sample_mask"].sum())
                batch["fixture_features"] = features
                batches.append(batch)
            class Dataset:
                manifest = {"samples": 4, "fixture": "standalone-offload-loop"}
                records = [{"source": "comt", "segments": [], "length": 4, "teacher_record": {"input_ids": [1]}}
                           for _ in range(4)]
                def __len__(self):
                    return 4
            dataset = Dataset()
            receipt = {"warmup_fingerprint": "warmup"}
            class Engine:
                def __init__(self, model, optimizer, lr_scheduler, **kwargs):
                    self.module, self.optimizer, self.scheduler = model, optimizer, lr_scheduler
                    self.global_steps, self.microsteps = 0, 0
                def train(self):
                    self.module.train()
                def __call__(self, batch, image_features):
                    return self.module(batch, image_features)
                def backward(self, loss):
                    (loss / 4).backward()
                def step(self):
                    self.microsteps += 1
                    if self.microsteps % 4 == 0:
                        self.optimizer.step()
                        self.optimizer.zero_grad(set_to_none=True)
                        self.scheduler.step()
                        self.global_steps += 1
            initialized = []
            def initialize(**kwargs):
                engine = Engine(**kwargs)
                initialized.append(engine)
                return engine, None, None, None
            fake_ds = SimpleNamespace(__version__="0.18.0", init_distributed=lambda **kwargs: None,
                                      initialize=initialize)
            fake_cuda = SimpleNamespace(is_available=lambda: True, set_device=lambda index: None,
                is_bf16_supported=lambda: True, manual_seed_all=lambda seed: None,
                get_device_name=lambda: "CPU loop fixture", reset_peak_memory_stats=lambda: None,
                synchronize=lambda: None, max_memory_allocated=lambda: 0)
            class TorchProxy:
                cuda = fake_cuda
                @staticmethod
                def device(*args):
                    return torch.device("cpu")
                def __getattr__(self, name):
                    return getattr(torch, name)
            modules = stack.enter_context(MonkeyPatch.context())
            modules.setitem(sys.modules, "deepspeed", fake_ds)
            patches = [
                patch.object(training, "torch", TorchProxy()),
                patch.object(training, "validate_local_inputs"),
                patch("sft_v3.metadata.initialize_run", return_value=receipt),
                patch("sft_v3.metadata.dataset_identity", return_value="dataset"),
                patch("sft_v3.data.check_layout"),
                patch("sft_v3.sft2.data.Stage2Dataset", return_value=dataset),
                patch("sft_v3.sft2.teacher.validate_teacher_cache", return_value={"identity": "teacher"}),
                patch("sft_v3.sft2.data.load_processor", return_value=object()),
                patch("sft_v3.sft2.model.load_training_components", return_value=(model, visual)),
                patch("sft_v3.sft2.data.Stage2Collator", return_value=object()),
                patch.object(training, "create_optimizer", side_effect=lambda student, config:
                             torch.optim.AdamW(training.optimizer_groups(student, config))),
                patch.object(training, "install_ordered_offload", return_value=SimpleNamespace(
                             order_sha256="fixture-order", peak_pending_bytes=0)),
                # This loop fixture uses ordinary AdamW in place of ZeRO.
                patch.object(training.NumericalGuard, "check_state"),
                patch.object(training, "resume_signature", return_value="fixture-signature"),
                patch.object(training, "DataLoader", return_value=batches),
                patch.object(training, "encode_images", side_effect=lambda visual, batch: batch["fixture_features"]),
            ]
            for context in patches:
                stack.enter_context(context)
            saved = stack.enter_context(patch.object(training, "save_training"))
            exported = stack.enter_context(patch.object(training, "export_stage2"))
            training.train(config)
            self.assertEqual(initialized[0].global_steps, 1)
            saved.assert_called_once()
            exported.assert_called_once()
            result = json.loads((Path(temporary) / "completion.json").read_text(encoding="utf-8"))
            self.assertEqual(result["global_steps"], 1)
            info = json.loads((Path(temporary) / "run_info.json").read_text(encoding="utf-8"))
            self.assertEqual(info["optimizer_offload"], "cpu")
            self.assertGreater(info["memory_budget"]["trainable_parameters"], 0)
            metrics = json.loads((Path(temporary) / "metrics.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(set(metrics["loss_counts"]), {"ce", "visual", "action_words", "action_state"})
            self.assertTrue(all("teacher_record" not in record for record in dataset.records))
