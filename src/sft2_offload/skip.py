"""Opt-in whole-window rejection through native ZeRO-2 overflow handling.

The engine still consumes every microbatch and reaches its normal GAS boundary.
Native DeepSpeed skips Adam/weight decay and the LR scheduler, resets its micro
step, and increments its attempted/skipped counters. Never emulate a skipped
update by handing zero gradients to Adam.
"""
from __future__ import annotations

import inspect

import torch


def install_nonfinite_skip(engine, numerics):
    """Install after the ordered adapter and checkpoint restore, on this engine.

    Changing this runtime failure policy does not change the DeepSpeed JSON or
    checkpoint signatures. An absent/false switch leaves the optimizer intact.
    """
    if not numerics.skip_nonfinite_gradients:
        return
    installed = getattr(engine, "_sft2_nonfinite_skip", None)
    if installed is not None:
        if installed is not numerics:
            raise RuntimeError("Nonfinite skip is already attached to a different NumericalGuard")
        return
    if not hasattr(engine, "_sft2_offload_ordered_zero2"):
        raise RuntimeError("Nonfinite skip requires the ordered ZeRO-2 CPU offload adapter")
    optimizer = engine.optimizer
    if not optimizer.cpu_offload or not optimizer.partition_gradients:
        raise RuntimeError("Nonfinite skip requires ZeRO-2 CPU optimizer offload")
    for name, arguments in (("check_overflow", ("partition_gradients",)), ("step", ("closure",))):
        if tuple(inspect.signature(getattr(optimizer, name)).parameters) != arguments:
            raise RuntimeError(f"DeepSpeed's {name} API changed; revalidate nonfinite skip")
    native_check = optimizer.check_overflow
    native_step = optimizer.step

    def check_overflow(partition_gradients=True):
        # Even a raw nonfinite outside this rank's final owned partition must
        # invalidate the window. Pass the sticky decision INTO native DP sync.
        optimizer.local_overflow = bool(optimizer.local_overflow) or numerics.window_invalid
        native_check(partition_gradients=partition_gradients)
        if optimizer.overflow:
            numerics.window_invalid = True

    def step(closure=None):
        result = native_step(closure=closure)
        if optimizer.overflow:
            # Native reset_cpu_buffers only clears norm/overflow bookkeeping.
            # Keep pinned allocations, but remove poisoned history/partition
            # contents after pending D2H writes. No parameter/moment is touched.
            if numerics.device.type == "cuda":
                torch.cuda.synchronize(numerics.device)
            with torch.no_grad():
                for gradient in optimizer.accumulated_grads_in_cpu.values():
                    gradient.zero_()
                for master in optimizer.single_partition_of_fp32_groups:
                    if master.grad is not None:
                        master.grad.zero_()
            numerics.write({"stage": "skip_window", "window_invalid": True,
                            "optimizer_update_applied": False,
                            "first_failure": numerics.window_first_failure})
        return result

    # BF16 need not enable native overflow checks by default. Enable them on
    # this optimizer only; native step checks before the custom FP64 norm/clip.
    optimizer.check_grad_overflow = True
    optimizer.check_overflow = check_overflow
    optimizer.step = step
    engine._sft2_nonfinite_skip = numerics
