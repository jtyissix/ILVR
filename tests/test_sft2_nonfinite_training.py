"""Actual v2/v3 train loops with CPU model/Adam and an explicit ZeRO lifecycle fixture."""
import copy
from contextlib import ExitStack, redirect_stdout
import importlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pytest import MonkeyPatch
import torch

from tests.test_sft2_nonfinite_skip import assert_tree_equal


class LoopOptimizer:
    def __init__(self, optimizer, model):
        self.optimizer = optimizer
        self.single_partition_of_fp32_groups = [p for p in model.parameters() if p.requires_grad]
        self.bit16_groups_flat = [p.detach() for p in self.single_partition_of_fp32_groups]
        self.accumulated_grads_in_cpu = {}
        self.cpu_offload = self.partition_gradients = True
        self.local_overflow = self.overflow = self.check_grad_overflow = False
        self._global_grad_norm = 0.
        self.clip_grad = 0.

    def check_overflow(self, partition_gradients=True):
        self.overflow = self.local_overflow

    def step(self, closure=None):
        if self.check_grad_overflow:
            self.check_overflow(partition_gradients=True)
        self.local_overflow = False
        if self.overflow:
            # Exercise the trainer's after_skip branch against a stale norm.
            self._global_grad_norm = float("inf")
            return
        self._global_grad_norm = sum(float(p.grad.double().square().sum())
                                     for p in self.single_partition_of_fp32_groups if p.grad is not None) ** .5
        self.optimizer.step()


class SkipTrainingLoopTest(unittest.TestCase):
    def test_v2_v3_skip_then_learn_next_epoch_and_write_correct_metrics(self):
        from tests import test_sft2_deepspeed as fixture
        torch.set_num_threads(1)
        for version in ("v2", "v3"):
            training = importlib.import_module(f"sft_{version}.sft2.train")
            model_fixture = importlib.import_module(f"tests.test_sft_{version}_model")
            with self.subTest(version=version), tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
                stack.enter_context(patch.object(fixture, "ACCUMULATION", 4))
                model = model_fixture.make_model(2, gradient_accumulation_steps=4,
                                                skip_nonfinite_gradients=True, detach_history=version == "v3")
                config = model.recipe.resolve_paths()
                config.output_dir, config.max_steps, config.num_workers = directory, None, 0
                config.epochs, config.log_steps, config.save_steps, config.warmup_ratio = 2, 1, 1, 0.
                model.model_config.to_dict = lambda: {"hidden_size": 24}
                visual = torch.nn.Linear(3, 24)
                batches = []
                for batch, features in fixture.rank_window(0, 1, 0):
                    batch.update(sample_count=int(batch["sample_mask"].sum()), fixture_features=features)
                    batches.append(batch)
                class Dataset:
                    manifest = {"samples": 4, "fixture": "skip-loop"}
                    records = [{"source": "comt", "segments": [], "length": 4,
                                "teacher_record": {"input_ids": [1]}} for _ in range(4)]
                    def __len__(self):
                        return 4
                class Engine:
                    def __init__(self, model, optimizer, lr_scheduler, **kwargs):
                        self.module, self.scheduler = model, lr_scheduler
                        self.optimizer = LoopOptimizer(optimizer, model)
                        self.global_steps = self.microsteps = self.skipped_steps = 0
                        self._sft2_offload_ordered_zero2 = object()
                        self.records = []
                    def train(self):
                        self.module.train()
                    def __call__(self, batch, image_features):
                        return self.module(batch, image_features)
                    def backward(self, loss):
                        (loss / 4).backward()
                        params = self.optimizer.single_partition_of_fp32_groups
                        if self.microsteps == 1:
                            params[0].grad.reshape(-1)[0] = float("inf")
                        for name, parameter in self.module.named_parameters():
                            if parameter.grad is not None:
                                self.optimizer._sft2_numerics.observe_gradient("raw_gradient", name, parameter.grad)
                    def state(self):
                        return copy.deepcopy((self.module.state_dict(), self.optimizer.optimizer.state_dict(),
                                              self.scheduler.state_dict()))
                    def step(self):
                        self.microsteps += 1
                        if self.microsteps % 4 == 0:
                            before = self.state()
                            self.optimizer.step()
                            if self.optimizer.overflow:
                                self.skipped_steps += 1
                            else:
                                self.scheduler.step()
                            self.optimizer.optimizer.zero_grad(set_to_none=True)
                            self.global_steps += 1
                            self.records.append((before, self.state(), self.optimizer.overflow))
                initialized = []
                def initialize(**kwargs):
                    engine = Engine(**kwargs)
                    initialized.append(engine)
                    return engine, None, None, None
                fake_ds = SimpleNamespace(__version__="0.18.0", init_distributed=lambda **kwargs: None,
                                          initialize=initialize)
                fake_cuda = SimpleNamespace(is_available=lambda: True, set_device=lambda index: None,
                    is_bf16_supported=lambda: True, manual_seed_all=lambda seed: None,
                    get_device_name=lambda: "CPU skip-loop fixture", reset_peak_memory_stats=lambda: None,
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
                    patch(f"sft_{version}.metadata.initialize_run", return_value={"warmup_fingerprint": "warmup"}),
                    patch(f"sft_{version}.metadata.dataset_identity", return_value="dataset"),
                    patch(f"sft_{version}.data.check_layout"),
                    patch(f"sft_{version}.sft2.data.Stage2Dataset", return_value=Dataset()),
                    patch(f"sft_{version}.sft2.teacher.validate_teacher_cache", return_value={"identity": "teacher"}),
                    patch(f"sft_{version}.sft2.data.load_processor", return_value=object()),
                    patch(f"sft_{version}.sft2.model.load_training_components", return_value=(model, visual)),
                    patch(f"sft_{version}.sft2.data.Stage2Collator", return_value=object()),
                    patch.object(training, "create_optimizer", side_effect=lambda student, cfg:
                                 torch.optim.AdamW(training.optimizer_groups(student, cfg))),
                    patch.object(training, "install_ordered_offload", return_value=SimpleNamespace(
                                 order_sha256="fixture-order", peak_pending_bytes=0)),
                    patch.object(training, "resume_signature", return_value="fixture-signature"),
                    patch.object(training, "DataLoader", return_value=batches),
                    patch.object(training, "encode_images", side_effect=lambda visual, batch: batch["fixture_features"]),
                ]
                for context in patches:
                    stack.enter_context(context)
                saved = stack.enter_context(patch.object(training, "save_training"))
                exported = stack.enter_context(patch.object(training, "export_stage2"))
                with redirect_stdout(io.StringIO()):
                    training.train(config)
                engine = initialized[0]
                self.assertEqual((engine.global_steps, engine.skipped_steps, engine.microsteps), (2, 1, 8))
                self.assertEqual([record[2] for record in engine.records], [True, False])
                assert_tree_equal(engine.records[0][0], engine.records[0][1])
                self.assertTrue(any(not torch.equal(engine.records[1][0][0][name], value)
                                    for name, value in engine.records[1][1][0].items()))
                self.assertEqual(saved.call_count, 2)
                exported.assert_called_once()
                result = json.loads((Path(directory) / "completion.json").read_text(encoding="utf-8"))
                self.assertEqual((result["global_steps"], result["skipped_windows"],
                                  result["successful_optimizer_steps"], result["skipped_window_rate"]), (2, 1, 1, .5))
                self.assertTrue(result["finished_all_epochs"])
                metrics = [json.loads(line) for line in (Path(directory) / "metrics.jsonl").read_text().splitlines()]
                self.assertEqual([row["optimizer_step_skipped"] for row in metrics], [True, False])
                self.assertNotIn("grad_norm_before_clip", metrics[0])
                self.assertIn("grad_norm_before_clip", metrics[1])
                stages = [json.loads(line)["stage"] for line in
                          (Path(directory) / "numerics" / "rank-00000.jsonl").read_text().splitlines()]
                self.assertEqual(stages.count("after_skip"), 1)
                self.assertEqual(stages.count("after_update"), 1)


if __name__ == "__main__":
    unittest.main()
