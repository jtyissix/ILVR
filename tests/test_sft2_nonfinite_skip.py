"""CPU policy/adapter tests; native ZeRO/CPUAdam acceptance is a separate module.

The optimizer below is an explicit lifecycle fixture with real AdamW state. It
does not validate DeepSpeed's CUDA transport or native CPUAdam implementation.
"""
import copy
from datetime import timedelta
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch
import torch.distributed as dist

from src.sft2_offload.numerics import NumericalGuard
from src.sft2_offload.skip import install_nonfinite_skip


def batch_fixture():
    return {"record_ids": ["repeatable-sample"], "source_lines": [837],
            "attention_mask": torch.ones(1, 2), "input_ids": torch.zeros(1, 2),
            "actions": [[{}]], "segments": [[]], "loss_counts": {"ce": 1}}


class NativeLifecycleFixture:
    """Emulate only the public fields and native overflow branch we wrap."""
    def __init__(self):
        self.master = torch.nn.Parameter(torch.tensor([.3, -.7, .4]))
        self.master.grad = torch.zeros_like(self.master)
        self.optimizer = torch.optim.AdamW([self.master], lr=.03, weight_decay=.1)
        self.single_partition_of_fp32_groups = [self.master]
        self.bit16_groups_flat = [self.master.detach()]
        self.accumulated_grads_in_cpu = {0: torch.zeros_like(self.master)}
        self.cpu_offload = self.partition_gradients = True
        self.check_grad_overflow = False
        self.local_overflow = self.overflow = False
        self.micro_step_id = -1
        self._global_grad_norm = 0.
        self.clip_grad = 0.

    def check_overflow(self, partition_gradients=True):
        assert partition_gradients
        flag = torch.tensor(int(self.local_overflow))
        if dist.is_initialized():
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        self.overflow = bool(flag.item())

    def step(self, closure=None):
        assert closure is None
        self.micro_step_id = -1
        if self.check_grad_overflow:
            self.check_overflow(partition_gradients=True)
        if self.overflow:
            # Native reset_cpu_buffers leaves pinned gradient allocations alive.
            self.local_overflow = False
            return
        self._global_grad_norm = float(self.master.grad.double().norm())
        self.optimizer.step()
        self.local_overflow = False


class EngineFixture:
    def __init__(self, gas):
        self.optimizer = NativeLifecycleFixture()
        self._sft2_offload_ordered_zero2 = object()
        self.lr_scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer.optimizer, 1, gamma=.9)
        self.gas, self.microsteps, self.global_steps, self.skipped_steps = gas, 0, 0, 0

    def step(self):
        self.microsteps += 1
        if self.microsteps % self.gas == 0:
            self.optimizer.step()
            if self.optimizer.overflow:
                self.skipped_steps += 1
            else:
                self.lr_scheduler.step()
            self.global_steps += 1


def fixture_window(engine, guard, injection=None, value=float("inf")):
    """Consume the complete window even when its first bad microstep is early."""
    guard.begin_window()
    optimizer = engine.optimizer
    latches = []
    buffer_ids = {key: value.data_ptr() for key, value in optimizer.accumulated_grads_in_cpu.items()}
    for microstep in range(engine.gas):
        guard.begin(engine.global_steps + 1, 0, engine.global_steps, microstep, batch_fixture(), [])
        optimizer.micro_step_id += 1
        if microstep == 0:
            optimizer.accumulated_grads_in_cpu[0].zero_()
        # Real quadratic gradient and real optimizer/moments; only ZeRO's
        # partition/offload lifecycle is represented by this tiny fixture.
        raw = (optimizer.master.detach() - torch.tensor([1., -2., .5])) * (2. / engine.gas)
        if microstep == injection:
            raw[0] = value
        guard.observe_gradient("raw_gradient", "weight", raw)
        optimizer.local_overflow |= not bool(torch.isfinite(raw).all())
        optimizer.accumulated_grads_in_cpu[0].add_(raw)
        optimizer.master.grad.copy_(optimizer.accumulated_grads_in_cpu[0])
        guard.observe_gradient("accumulated_gradient", "weight", optimizer.master.grad)
        guard.check("backward", gradients=True)
        latches.append(guard.window_invalid)
        if microstep == engine.gas - 1:
            guard.check_state(optimizer, "before_update")
        engine.step()
        if microstep == engine.gas - 1:
            guard.check_state(optimizer, "after_skip" if optimizer.overflow else "after_update")
    assert buffer_ids == {key: value.data_ptr() for key, value in optimizer.accumulated_grads_in_cpu.items()}
    return latches


def snapshot(engine):
    return copy.deepcopy({"master": engine.optimizer.master.detach(),
                          "adam": engine.optimizer.optimizer.state_dict(),
                          "scheduler": engine.lr_scheduler.state_dict()})


def assert_tree_equal(actual, expected):
    if isinstance(actual, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    elif isinstance(actual, dict):
        assert actual.keys() == expected.keys(), (actual.keys(), expected.keys())
        for key in actual:
            assert_tree_equal(actual[key], expected[key])
    elif isinstance(actual, (list, tuple)):
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected):
            assert_tree_equal(left, right)
    else:
        assert actual == expected, (actual, expected)


def synchronized_skip_worker(rank, rendezvous, directory):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=60))
    try:
        engine = EngineFixture(4)
        guard = NumericalGuard(directory, "cpu", skip_nonfinite_gradients=True)
        install_nonfinite_skip(engine, guard)
        fixture_window(engine, guard)
        before = snapshot(engine)
        for bad in (float("inf"), float("nan")):
            latches = fixture_window(engine, guard, injection=1 if rank == 1 else None, value=bad)
            assert latches == [False, True, True, True], latches
            assert_tree_equal(snapshot(engine), before)
            assert not bool(engine.optimizer.master.grad.any())
            assert not bool(engine.optimizer.accumulated_grads_in_cpu[0].any())
        # The same record is not blacklisted and contributes to the next update.
        assert fixture_window(engine, guard) == [False] * 4
        assert engine.skipped_steps == 2
        assert not torch.equal(engine.optimizer.master, before["master"])
        agreed = [torch.empty_like(engine.optimizer.master) for _ in range(2)]
        dist.all_gather(agreed, engine.optimizer.master.detach())
        torch.testing.assert_close(agreed[0], agreed[1], rtol=0, atol=0)
        # A fatal condition on one rank still aborts every rank, even while the
        # other rank only sees an otherwise recoverable contaminated gradient.
        guard.window_invalid = True
        guard.observations = {}
        guard.gradients = []
        if rank == 1:
            guard.observe("student_hidden", torch.tensor(float("nan")))
        else:
            guard.observe_gradient("raw_gradient", "weight", torch.tensor(float("inf")))
        try:
            guard.check("backward", gradients=True)
        except FloatingPointError:
            pass
        else:
            raise AssertionError("A remote forward/state failure must remain fatal on all ranks")
    finally:
        dist.destroy_process_group()


class NonfiniteSkipPolicyTest(unittest.TestCase):
    def test_default_and_false_preserve_fail_fast_and_noop_install(self):
        with tempfile.TemporaryDirectory() as directory:
            for kwargs in ({}, {"skip_nonfinite_gradients": False}):
                guard = NumericalGuard(directory, "cpu", **kwargs)
                engine = SimpleNamespace(optimizer=object())
                before = engine.__dict__.copy()
                install_nonfinite_skip(engine, guard)
                self.assertEqual(engine.__dict__, before)
                guard.observe_gradient("raw_gradient", "weight", torch.tensor(float("inf")))
                with self.assertRaises(FloatingPointError):
                    guard.check("backward", gradients=True)
                self.assertFalse(guard.window_invalid)

    def test_boolean_validation_rejects_strings_and_numbers(self):
        with tempfile.TemporaryDirectory() as directory:
            for value in ("false", "true", 0, 1, None, [], {}):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    NumericalGuard(directory, "cpu", skip_nonfinite_gradients=value)

    def test_mark_is_sticky_across_microbatches_and_reset_only_by_begin_window(self):
        with tempfile.TemporaryDirectory() as directory:
            guard = NumericalGuard(directory, "cpu", skip_nonfinite_gradients=True)
            guard.begin_window()
            guard.begin(1, 0, 0, 1, batch_fixture(), [])
            guard.observe_gradient("raw_gradient", "weight", torch.tensor(float("inf")))
            self.assertFalse(guard.check("backward", gradients=True))
            first = copy.deepcopy(guard.window_first_failure)
            guard.begin(1, 0, 0, 2, batch_fixture(), [])
            guard.observe_gradient("raw_gradient", "weight", torch.tensor(1.))
            self.assertTrue(guard.check("backward", gradients=True))
            self.assertTrue(guard.window_invalid)
            self.assertEqual(guard.window_first_failure, first)
            guard.begin_window()
            self.assertFalse(guard.window_invalid)
            self.assertIsNone(guard.window_first_failure)

    def test_before_update_gradient_recovers_but_parameter_or_forward_corruption_never_does(self):
        with tempfile.TemporaryDirectory() as directory:
            guard = NumericalGuard(directory, "cpu", skip_nonfinite_gradients=True)
            engine = EngineFixture(1)
            engine.optimizer.master.grad[0] = float("inf")
            guard.check_state(engine.optimizer, "before_update")
            self.assertTrue(guard.window_invalid)
            with torch.no_grad():
                engine.optimizer.master[0] = float("nan")
            with self.assertRaises(FloatingPointError):
                guard.check_state(engine.optimizer, "before_update")
            for stage, name in (("inputs", "image_features"), ("forward", "loss"),
                                ("backward", "student_hidden"), ("after_update", "gradient_partition.0")):
                with self.subTest(stage=stage, name=name):
                    guard.observations = {}
                    with self.assertRaises(FloatingPointError):
                        guard.check(stage, {name: torch.tensor(float("inf"))})

    def test_optimizer_and_model_state_corruption_stays_fatal_after_a_skip(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = EngineFixture(1)
            guard = NumericalGuard(directory, "cpu", skip_nonfinite_gradients=True)
            install_nonfinite_skip(engine, guard)
            fixture_window(engine, guard)
            fixture_window(engine, guard, injection=0)
            engine.optimizer._global_grad_norm = float("inf")
            guard.check_state(engine.optimizer, "after_skip")
            moments = engine.optimizer.optimizer.state[engine.optimizer.master]
            moments["exp_avg"][0] = float("nan")
            with self.assertRaises(FloatingPointError):
                guard.check_state(engine.optimizer, "after_skip")
            moments["exp_avg"][0] = 0
            engine.optimizer.bit16_groups_flat = [torch.tensor([float("inf")])]
            with self.assertRaises(FloatingPointError):
                guard.check_state(engine.optimizer, "after_skip")

    def test_skip_first_middle_last_or_gas_one_preserves_state_and_next_update(self):
        with tempfile.TemporaryDirectory() as directory:
            for gas, microstep in ((4, 0), (4, 1), (4, 3), (1, 0)):
                for value in (float("inf"), float("nan")):
                    with self.subTest(gas=gas, microstep=microstep, value=value):
                        engine, baseline = EngineFixture(gas), EngineFixture(gas)
                        guard = NumericalGuard(Path(directory) / "skip", "cpu", skip_nonfinite_gradients=True)
                        clean_guard = NumericalGuard(Path(directory) / "clean", "cpu")
                        install_nonfinite_skip(engine, guard)
                        fixture_window(engine, guard)
                        fixture_window(baseline, clean_guard)
                        before = snapshot(engine)
                        for _ in range(2):
                            marks = fixture_window(engine, guard, injection=microstep, value=value)
                            self.assertEqual(marks, [False] * microstep + [True] * (gas - microstep))
                            assert_tree_equal(snapshot(engine), before)
                            self.assertEqual(engine.optimizer.micro_step_id, -1)
                            self.assertFalse(bool(engine.optimizer.master.grad.any()))
                            self.assertFalse(bool(engine.optimizer.accumulated_grads_in_cpu[0].any()))
                        fixture_window(engine, guard)
                        fixture_window(baseline, clean_guard)
                        assert_tree_equal(snapshot(engine), snapshot(baseline))
                        self.assertEqual(engine.global_steps, 4)
                        self.assertEqual(engine.skipped_steps, 2)
                        self.assertFalse(torch.equal(before["master"], engine.optimizer.master))

    def test_raw_invalid_mark_can_skip_even_when_final_partition_is_finite(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = EngineFixture(1)
            guard = NumericalGuard(directory, "cpu", skip_nonfinite_gradients=True)
            install_nonfinite_skip(engine, guard)
            before = snapshot(engine)
            guard.observe_gradient("raw_gradient", "unowned_weight", torch.tensor(float("inf")))
            guard.check("backward", gradients=True)
            engine.optimizer.master.grad.fill_(1.)
            engine.step()
            assert_tree_equal(snapshot(engine), before)
            self.assertEqual(engine.skipped_steps, 1)
            self.assertTrue(engine.optimizer.overflow)

    def test_install_is_idempotent_but_rejects_unsupported_optimizer_or_other_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = EngineFixture(1)
            guard = NumericalGuard(directory, "cpu", skip_nonfinite_gradients=True)
            install_nonfinite_skip(engine, guard)
            wrapper = engine.optimizer.step
            install_nonfinite_skip(engine, guard)
            self.assertIs(engine.optimizer.step, wrapper)
            other = NumericalGuard(directory, "cpu", skip_nonfinite_gradients=True)
            with self.assertRaises(RuntimeError):
                install_nonfinite_skip(engine, other)
            bad = EngineFixture(1)
            del bad._sft2_offload_ordered_zero2
            with self.assertRaises(RuntimeError):
                install_nonfinite_skip(bad, guard)
            bad = EngineFixture(1)
            bad.optimizer.partition_gradients = False
            with self.assertRaises(RuntimeError):
                install_nonfinite_skip(bad, guard)

    def test_one_bad_rank_causes_synchronized_skip_and_remote_fatal_still_aborts(self):
        import torch.multiprocessing as mp
        with tempfile.TemporaryDirectory() as directory:
            rendezvous = (Path(directory) / "rendezvous").as_uri()
            mp.spawn(synchronized_skip_worker, args=(rendezvous, directory), nprocs=2, join=True)
            records = [json.loads(line) for path in (Path(directory) / "numerics").glob("rank*.jsonl")
                       for line in path.read_text(encoding="utf-8").splitlines()]
            skipped = [record for record in records if record["stage"] == "skip_window"]
            self.assertEqual(len(skipped), 4)
            first = [record for record in records if record["stage"] == "backward"
                     and record.get("failure_action") == "skip_window" and record["microbatch"] == 1]
            self.assertEqual(len(first), 4)
            self.assertEqual(sum(record["local_nonfinite_count"] == 0 for record in first), 2)
            self.assertEqual(len(list((Path(directory) / "numerics").glob("failure*.json"))), 18)


if __name__ == "__main__":
    unittest.main()
