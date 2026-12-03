"""Opt-in per-loss activation VJPs, without running ZeRO parameter hooks.

These probes identify which objective sends large gradients through action or
visual inputs. They do not replace the normal parameter-gradient finite check.
"""
from __future__ import annotations

import json
import os

import torch

from src.interaction.distributed import normalized_loss
from src.sft2.train import LOSS_NAMES
from src.sft2_offload.numerics import clean_json


def activation_gradients(loss, nodes):
    """Keep the original graph for the subsequent, ordinary engine.backward.

Only non-leaf activations are requested. Parameter AccumulateGrad nodes (and
their DeepSpeed hooks) must not run during these diagnostic traversals.
"""
    if not nodes:
        return []
    if any(not value.requires_grad or value.is_leaf for _, value in nodes):
        raise ValueError("Loss probes require attached, non-leaf activations")
    gradients = torch.autograd.grad(loss, [value for _, value in nodes],
                                    retain_graph=True, create_graph=False, allow_unused=True)
    result = []
    for (name, _), gradient in zip(nodes, gradients):
        if gradient is None:
            result.append({"node": name, "connected": False})
            continue
        value = gradient.detach().double()
        finite = bool(torch.isfinite(value).all())
        result.append({"node": name, "connected": True, "finite": finite,
                       "abs_max": float(value.abs().max()),
                       "l2": float(torch.linalg.vector_norm(value))})
    return result


class LossGradientProbe:
    def __init__(self, guard, update=None, microbatch=0):
        self.guard = guard
        self.update, self.microbatch = update, microbatch
        self.trajectory = None

    @classmethod
    def from_environment(cls, guard, accumulation_steps):
        update = os.environ.get("ILVR_LOSS_PROBE_UPDATE")
        microbatch = os.environ.get("ILVR_LOSS_PROBE_MICROBATCH", "0")
        if update is None:
            if "ILVR_LOSS_PROBE_MICROBATCH" in os.environ:
                raise ValueError("ILVR_LOSS_PROBE_MICROBATCH requires ILVR_LOSS_PROBE_UPDATE")
            return cls(guard)
        try:
            update, microbatch = int(update), int(microbatch)
        except ValueError as exc:
            raise ValueError("Loss probe update/microbatch must be integers") from exc
        if update < 1 or not 0 <= microbatch < accumulation_steps:
            raise ValueError("Loss probe update is 1-based; microbatch must be in [0, GAS)")
        return cls(guard, update, microbatch)

    @property
    def selected(self):
        return (self.update is not None and self.guard.context.get("update") == self.update
                and self.guard.context.get("microbatch") == self.microbatch)

    def install(self, student):
        if self.update is None:
            return
        native = student.trajectory

        def trajectory(*args, **kwargs):
            result = native(*args, **kwargs)
            if self.selected:
                self.trajectory = result
            return result

        student.trajectory = trajectory

    def run(self, losses, counts, weights, accumulation_steps, world_size, combined):
        if not self.selected:
            return
        trajectory, self.trajectory = self.trajectory, None
        if trajectory is None:
            raise RuntimeError("Loss probe did not capture the selected trajectory")
        nodes = [("decoder_output", trajectory.hidden)]
        for kind, values in (("action", trajectory.actions), ("visual", trajectory.visuals)):
            nodes.extend((f"{kind}[row={row},segment={segment},step={step}]", value)
                         for (row, segment, step), value in sorted(values.items()))
        # Match each objective's scale immediately before DP averaging: the
        # trainer compensates GAS and DeepSpeed divides the loss by GAS again.
        objectives = {
            name: normalized_loss(losses[name], counts[name], accumulation_steps, world_size)
                  * weights[name] / accumulation_steps
            for name in LOSS_NAMES if counts[name] > 0 and weights[name] != 0
        }
        objectives["combined"] = combined / accumulation_steps
        reports = {}
        for name, objective in objectives.items():
            entries = activation_gradients(objective, nodes)
            connected = [entry for entry in entries if entry["connected"]]
            finite = [entry for entry in connected if entry["finite"]]
            reports[name] = {
                "scaled_loss": float(objective.detach()),
                "nonfinite_nodes": [entry["node"] for entry in connected if not entry["finite"]],
                "largest_finite_nodes": sorted(finite, key=lambda entry: entry["abs_max"],
                                                reverse=True)[:5],
                "nodes": entries,
            }
            # Flush each completed objective, even if a later diagnostic fails.
            self.guard.write({"stage": "loss_gradient_probe", "objective": name,
                              "report": reports[name]})
            summary = clean_json({
                "loss_probe_summary": True, "rank": self.guard.rank,
                "update": self.update, "microbatch": self.microbatch,
                "record_ids": self.guard.context.get("record_ids", []), "objective": name,
                "nonfinite_count": len(reports[name]["nonfinite_nodes"]),
                "nonfinite_examples": reports[name]["nonfinite_nodes"][:3],
                "largest_finite_nodes": reports[name]["largest_finite_nodes"][:3],
            })
            print(json.dumps(summary, ensure_ascii=False, allow_nan=False), flush=True)
        record = clean_json({
            "run_id": self.guard.run_id, "rank": self.guard.rank, **self.guard.context,
            "scope": "per-objective activation gradients, before DP averaging; not parameter gradients",
            "node_indices": "row, segment and step are zero-based; action/visual nodes are latent inputs",
            "global_loss_counts": counts, "loss_weights": weights,
            "skipped_objectives": [name for name in LOSS_NAMES if name not in objectives],
            "objectives": reports,
        })
        path = self.guard.directory / (
            f"loss-probe-{self.guard.run_id}-update-{self.update:08d}"
            f"-micro-{self.microbatch:03d}-rank-{self.guard.rank:05d}.json")
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        print(f"[loss-gradient-probe] rank={self.guard.rank} diagnostics: {path}", flush=True)
