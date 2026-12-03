"""Native distributed nonfinite-window acceptance for tiny SFT2 v2/v3 models.

Linux/CUDA/NCCL/real DeepSpeedCPUAdam:
    python -m tests.test_sft2_nonfinite_deepspeed
    python -m tests.test_sft2_nonfinite_deepspeed --bf16

Optional native ZeRO CPU/Gloo numerical fixture (NOT CPUAdam/CUDA acceptance):
    python -m tests.test_sft2_nonfinite_deepspeed --cpu --cpu-test-optimizer

Both variants, original/detached histories and GAS=4/GAS=1 run by default.
Only rank 1 receives injected raw-gradient Inf/NaN. Validate first/middle/last
microsteps, repeated rejection, unchanged weights/masters/Adam/LR, clean-next-
window equivalence, and exact checkpoint continuation after a skipped window.
Missing prerequisites explicitly report skipped; no production pass is claimed.
"""
from __future__ import annotations

import argparse
import gc
import importlib
import json
import os
from pathlib import Path
import socket
import tempfile


def cpu_tree(value):
    import copy
    import torch
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(item) for item in value)
    return copy.deepcopy(value)


def state_snapshot(engine):
    return cpu_tree({"model": engine.module.state_dict(),
                     "masters": engine.optimizer.single_partition_of_fp32_groups,
                     "adam": engine.optimizer.optimizer.state_dict(),
                     "scheduler": engine.lr_scheduler.state_dict()})


def make_engine(config, device, variant, cpu_test_optimizer, bf16, checkpoint=None, directory=None):
    import torch
    from unittest.mock import patch
    from src.sft2_offload.skip import install_nonfinite_skip
    from tests import test_sft2_deepspeed as base
    from tests import test_sft2_offload_deepspeed as native
    model_fixture = importlib.import_module(f"tests.test_sft_{variant}_model")
    def model_factory(cfg, device):
        torch.manual_seed(20261203)
        model = model_fixture.make_model(2, activation_checkpointing=True,
                                        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
                                        detach_history=cfg.detach_history)
        model.recipe = cfg
        return model.to(device)
    with patch.object(base, "make_model", side_effect=model_factory):
        engine = native.initialize(config, device, cpu_test_optimizer, bf16=bf16)
    if checkpoint is not None:
        checkpoint_module = importlib.import_module(f"sft_{variant}.sft2.checkpoint")
        checkpoint_module.load_training(engine, checkpoint, "native-skip-acceptance", "tiny", "synthetic")
    guard = engine.optimizer._sft2_numerics
    guard.skip_nonfinite_gradients = True
    if directory is not None:
        guard.directory = Path(directory) / f"diagnostics-{engine.global_steps}" / "numerics"
        guard.directory.mkdir(parents=True, exist_ok=True)
        guard.path = guard.directory / f"rank-{guard.rank:05d}.jsonl"
    # Match production: install the runtime policy AFTER checkpoint restore.
    install_nonfinite_skip(engine, guard)
    guard.check_state(engine.optimizer, "startup")
    return engine


def update(engine, config, rank, world_size, data_window, device, injection=None):
    import torch
    from src.interaction.distributed import sum_scalar
    from src.sft2.train import LOSS_NAMES, combined_loss, loss_weights, to_device
    from tests.test_sft2_deepspeed import rank_window
    local = rank_window(rank, world_size, data_window)
    counts = {name: sum_scalar(sum(batch["loss_counts"][name] for batch, _ in local), device)
              for name in LOSS_NAMES}
    guard = engine.optimizer._sft2_numerics
    guard.begin_window()
    initial_steps, initial_skips = engine.global_steps, engine.skipped_steps
    marks = []
    for microstep, (batch, features) in enumerate(local):
        guard.begin(initial_steps + 1, 0, data_window, microstep, batch, [])
        batch = to_device(batch, device)
        dtype = next(engine.module.parameters()).dtype
        features = None if features is None else features.to(device=device, dtype=dtype)
        guard.inputs(batch, features)
        losses = engine(batch, features)
        loss = combined_loss(losses, counts, loss_weights(config), config.gradient_accumulation_steps, world_size)
        guard.check("forward", {**losses, "combined_loss": loss})
        handle = None
        if injection is not None and rank == 1 and microstep == injection[0]:
            parameter = next(parameter for parameter in engine.module.parameters() if parameter.requires_grad)
            def poison(gradient):
                result = gradient.clone()
                result.reshape(-1)[0] = injection[1]
                return result
            handle = parameter.register_hook(poison)
        try:
            engine.backward(loss)
        finally:
            if handle is not None:
                handle.remove()
        guard.check("backward", gradients=True)
        marks.append(guard.window_invalid)
        boundary = microstep == config.gradient_accumulation_steps - 1
        if boundary:
            guard.check_state(engine.optimizer, "before_update")
        engine.step()
        if boundary:
            guard.check_state(engine.optimizer, "after_skip" if engine.optimizer.overflow else "after_update")
        if engine.global_steps != initial_steps + int(boundary):
            raise AssertionError("Native engine changed accumulation boundaries")
    if injection is None:
        assert marks == [False] * config.gradient_accumulation_steps, marks
        assert engine.skipped_steps == initial_skips
    else:
        assert marks == [False] * injection[0] + [True] * (config.gradient_accumulation_steps - injection[0]), marks
        assert engine.skipped_steps == initial_skips + 1
        for gradient in engine.optimizer.accumulated_grads_in_cpu.values():
            assert not bool(gradient.any()), "Poisoned offload history survived a skipped update"
        for master in engine.optimizer.single_partition_of_fp32_groups:
            assert master.grad is None or not bool(master.grad.any()), "Poisoned master gradient survived"


def acceptance(config, device, rank, world_size, directory, variant, cpu_test_optimizer, bf16):
    from tests.test_sft1_deepspeed import assert_rank_agreement
    from tests.test_sft2_nonfinite_skip import assert_tree_equal
    from tests.test_sft2_offload_deepspeed import destroy_engine
    checkpoint = importlib.import_module(f"sft_{variant}.sft2.checkpoint")
    engine = make_engine(config, device, variant, cpu_test_optimizer, bf16, directory=directory)
    update(engine, config, rank, world_size, 0, device)
    before = state_snapshot(engine)
    clean_checkpoint = checkpoint.save_training(engine, directory, 0, 1,
                                               "native-skip-acceptance", "tiny", "synthetic")
    gas = config.gradient_accumulation_steps
    bad_steps = [0, gas // 2, gas - 1] if gas > 1 else [0, 0]
    for index, microstep in enumerate(bad_steps):
        update(engine, config, rank, world_size, index + 1, device,
               injection=(microstep, float("nan") if index % 2 else float("inf")))
        assert_tree_equal(state_snapshot(engine), before)
        assert_rank_agreement(engine.module)
    skip_count, attempted_count = engine.skipped_steps, engine.global_steps
    after_skip_checkpoint = checkpoint.save_training(engine, directory, 0, attempted_count,
                                                    "native-skip-acceptance", "tiny", "synthetic")
    update(engine, config, rank, world_size, 5, device)
    continued = state_snapshot(engine)
    assert_rank_agreement(engine.module)
    destroy_engine(engine)
    del engine
    gc.collect()
    # Independent history: warmup checkpoint -> only the clean window. Identical
    # parameters, FP32 masters, moments and LR prove no residue from bad windows.
    baseline = make_engine(config, device, variant, cpu_test_optimizer, bf16,
                           checkpoint=clean_checkpoint, directory=directory)
    update(baseline, config, rank, world_size, 5, device)
    assert_tree_equal(state_snapshot(baseline), continued)
    destroy_engine(baseline)
    del baseline
    gc.collect()
    resumed = make_engine(config, device, variant, cpu_test_optimizer, bf16,
                          checkpoint=after_skip_checkpoint, directory=directory)
    assert (resumed.global_steps, resumed.skipped_steps) == (attempted_count, skip_count)
    update(resumed, config, rank, world_size, 5, device)
    assert_tree_equal(state_snapshot(resumed), continued)
    assert_rank_agreement(resumed.module)
    destroy_engine(resumed)
    del resumed
    gc.collect()
    return {"variant": variant, "detach_history": config.detach_history, "gas": gas,
            "injected_microsteps": bad_steps, "skipped_windows": skip_count,
            "unchanged_weights_master_adam_scheduler_on_skip": True,
            "next_clean_update_matches_baseline_exactly": True,
            "resume_after_skip_matches_exactly": True}


def worker(rank, processes, port, directory, cpu, cpu_test_optimizer, bf16, variants, gas_values):
    from datetime import timedelta
    import torch
    import torch.distributed as dist
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank),
                      WORLD_SIZE=str(processes), LOCAL_RANK=str(rank), LOCAL_SIZE=str(processes))
    torch.set_num_threads(1)
    if cpu:
        device = torch.device("cpu")
    else:
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    import deepspeed
    if cpu:
        comm = importlib.import_module("deepspeed.comm.torch")
        if hasattr(comm, "build_shm_op"):
            comm.build_shm_op = lambda: None
    deepspeed.init_distributed(dist_backend="gloo" if cpu else "nccl", auto_mpi_discovery=False,
                              timeout=timedelta(minutes=3))
    from tests import test_sft2_deepspeed as base
    from tests import test_sft2_offload_deepspeed as native
    results = []
    for variant in variants:
        fixture = importlib.import_module(f"tests.test_sft_{variant}_model")
        for gas in gas_values:
            base.ACCUMULATION = native.ACCUMULATION = gas
            for detach in (False, True):
                config = fixture.make_model(2, gradient_accumulation_steps=gas,
                                            detach_history=detach, activation_checkpointing=True).recipe
                config.backbone_lr, config.fusion_lr, config.aux_decoder_lr = .002, .004, .003
                config.weight_decay = .01
                case_directory = str(Path(directory) / f"{variant}-gas{gas}-detach{int(detach)}")
                results.append(acceptance(config, device, rank, processes, case_directory,
                                          variant, cpu_test_optimizer, bf16))
    if rank == 0:
        result = {"status": "passed", "deepspeed": deepspeed.__version__,
                  "backend": "cpu-gloo" if cpu else "cuda-nccl", "world_size": processes,
                  "precision": "bf16" if bf16 else "fp32",
                  "optimizer": "torch-AdamW-test-substitute" if cpu_test_optimizer else "DeepSpeedCPUAdam",
                  "production_cpuadam_tested": not cpu_test_optimizer,
                  "cases": results}
        (Path(directory) / "nonfinite_acceptance_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2), flush=True)
    dist.barrier()
    dist.destroy_process_group()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--cpu-test-optimizer", action="store_true")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--processes", type=int, default=2)
    parser.add_argument("--variant", choices=("v2", "v3"), nargs="+", default=["v2", "v3"])
    parser.add_argument("--gas", type=int, nargs="+", default=[4, 1])
    parser.add_argument("--checkpoint-dir")
    args = parser.parse_args(argv)
    if args.cpu_test_optimizer and not args.cpu:
        parser.error("--cpu-test-optimizer requires --cpu; CUDA acceptance uses real CPUAdam")
    if any(value < 1 for value in args.gas):
        parser.error("--gas values must be positive")
    if args.cpu:
        os.environ.update(DS_ACCELERATOR="cpu", CUDA_VISIBLE_DEVICES="")
        os.environ.setdefault("USE_LIBUV", "0")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from tests.test_sft2_deepspeed import prerequisites
    reason = prerequisites(args.cpu, args.processes)
    if reason:
        print(json.dumps({"status": "skipped", "reason": reason,
                          "note": "No native distributed acceptance ran."}, indent=2))
        return 0
    import torch.multiprocessing as mp
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    directory = args.checkpoint_dir or tempfile.mkdtemp(prefix="sft2-nonfinite-native-")
    Path(directory).mkdir(parents=True, exist_ok=True)
    mp.spawn(worker, args=(args.processes, port, str(Path(directory).resolve()), args.cpu,
                          args.cpu_test_optimizer, args.bf16, args.variant, args.gas),
             nprocs=args.processes, join=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
