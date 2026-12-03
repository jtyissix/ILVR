"""Legacy SFT2 v2/v3 configs and full checkpoints keep their exact identities."""
import copy
import importlib
import json
from pathlib import Path
import tempfile
import unittest

from src.interaction.data import stable_hash


def historical_signature(module, config, dataset="data", warmup="warmup", teacher="teacher"):
    """The pre-switch hash recipe, with a pre-switch serialized config."""
    values = config.to_dict()
    values.pop("skip_nonfinite_gradients", None)
    if not values.get("detach_history", False):
        values.pop("detach_history", None)
    for key in ("output_dir", "resume", "max_steps", "smoke_steps", "mode", "save_steps", "log_steps",
                "num_workers", "prefetch_factor", "prepared_dir", "gpu_ids", "num_gpus",
                "prepare_workers", "prepare_log_seconds", "warmup_path", "teacher_cache_dir"):
        values.pop(key, None)
    values["deepspeed"] = json.loads(Path(config.deepspeed).read_text(encoding="utf-8"))
    return stable_hash({"format": module.FORMAT, "config": values, "dataset": dataset,
                        "warmup": warmup, "teacher": teacher, "world_size": 1})


class NonfiniteCompatibilityTest(unittest.TestCase):
    def test_missing_field_defaults_off_and_only_booleans_are_allowed(self):
        for version in ("v2", "v3"):
            config_module = importlib.import_module(f"sft_{version}.sft2.config")
            with self.subTest(version=version), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "legacy.json"
                path.write_text("{}", encoding="utf-8")
                self.assertIs(config_module.Stage2Config.load(path).skip_nonfinite_gradients, False)
                for flag in (False, True):
                    path.write_text(json.dumps({"skip_nonfinite_gradients": flag}), encoding="utf-8")
                    self.assertIs(config_module.Stage2Config.load(path).skip_nonfinite_gradients, flag)
                for bad in ("true", "false", 0, 1, None, [], {}):
                    with self.subTest(value=bad), self.assertRaisesRegex(ValueError, "must be boolean"):
                        config_module.Stage2Config(skip_nonfinite_gradients=bad).validate()

    def test_every_existing_sft2_recipe_still_loads(self):
        root = Path(__file__).resolve().parents[1]
        for version in ("v2", "v3"):
            config_module = importlib.import_module(f"sft_{version}.sft2.config")
            recipes = sorted((root / "configs" / f"sft_{version}").rglob("sft2*.json"))
            self.assertTrue(recipes)
            for path in recipes:
                with self.subTest(recipe=path.name, version=version):
                    raw = json.loads(path.read_text(encoding="utf-8"))
                    config = config_module.Stage2Config.load(path)
                    self.assertIs(config.skip_nonfinite_gradients, raw.get("skip_nonfinite_gradients", False))
                    config.skip_nonfinite_gradients = False
                    original_ds = config_module.configure_deepspeed(config)
                    config.skip_nonfinite_gradients = True
                    self.assertEqual(config_module.configure_deepspeed(config), original_ds)

    def test_policy_changes_preserve_exact_historical_resume_signature(self):
        for version in ("v2", "v3"):
            config_module = importlib.import_module(f"sft_{version}.sft2.config")
            checkpoint = importlib.import_module(f"sft_{version}.sft2.checkpoint")
            with self.subTest(version=version), tempfile.TemporaryDirectory() as directory:
                ds = Path(directory) / "zero.json"
                ds.write_text('{"zero_optimization": {"stage": 2}}', encoding="utf-8")
                for detach in (False, True):
                    config = config_module.Stage2Config(deepspeed=str(ds), detach_history=detach)
                    expected = historical_signature(checkpoint, config)
                    for flag in (False, True, False):
                        config.skip_nonfinite_gradients = flag
                        self.assertEqual(checkpoint.resume_signature(config, "data", "warmup", "teacher"), expected)
                    # Policy compatibility must not relax model/training checks.
                    for key, value in (("visual_weight", 2.), ("detach_history", not detach),
                                       ("gradient_accumulation_steps", 3)):
                        changed = copy.deepcopy(config)
                        setattr(changed, key, value)
                        self.assertNotEqual(checkpoint.resume_signature(changed, "data", "warmup", "teacher"), expected)
                    for args in (("other-data", "warmup", "teacher"), ("data", "other-warmup", "teacher"),
                                 ("data", "warmup", "other-teacher")):
                        self.assertNotEqual(checkpoint.resume_signature(config, *args), expected)
                    if version == "v3":
                        changed = copy.deepcopy(config)
                        changed.kv_cache_layer += 1
                        self.assertNotEqual(checkpoint.resume_signature(changed, "data", "warmup", "teacher"), expected)

    def test_legacy_checkpoint_loads_with_policy_off_or_on(self):
        from tests.test_sft2_checkpoint import LocalEngine
        from tests.test_sft2_nonfinite_skip import assert_tree_equal
        for version in ("v2", "v3"):
            config_module = importlib.import_module(f"sft_{version}.sft2.config")
            checkpoint = importlib.import_module(f"sft_{version}.sft2.checkpoint")
            with self.subTest(version=version), tempfile.TemporaryDirectory() as directory:
                ds = Path(directory) / "zero.json"
                ds.write_text('{"zero_optimization": {"stage": 2}}', encoding="utf-8")
                config = config_module.Stage2Config(deepspeed=str(ds))
                original = LocalEngine()
                original.step()
                old_signature = historical_signature(checkpoint, config)
                path = checkpoint.save_training(original, Path(directory) / "checkpoints", 0, 1,
                                                old_signature, "warmup", "teacher")
                # The saved schema deliberately has no new mandatory client-state key.
                complete = json.loads((path / "complete.json").read_text(encoding="utf-8"))
                self.assertNotIn("skip_nonfinite_gradients", complete)
                for flag in (False, True):
                    config.skip_nonfinite_gradients = flag
                    restored = LocalEngine()
                    signature = checkpoint.resume_signature(config, "data", "warmup", "teacher")
                    self.assertEqual(checkpoint.load_training(restored, path, signature, "warmup", "teacher"), (0, 1))
                    assert_tree_equal(restored.module.state_dict(), original.module.state_dict())
                    assert_tree_equal(restored.optimizer.state_dict(), original.optimizer.state_dict())
                    self.assertEqual(restored.scheduler.state_dict(), original.scheduler.state_dict())
                    self.assertEqual(restored.global_steps, original.global_steps)
                ds.write_text('{"zero_optimization": {"stage": 1}}', encoding="utf-8")
                changed_signature = checkpoint.resume_signature(config, "data", "warmup", "teacher")
                with self.assertRaisesRegex(ValueError, "Resume rejected"):
                    checkpoint.load_training(LocalEngine(), path, changed_signature, "warmup", "teacher")


if __name__ == "__main__":
    unittest.main()
