"""Reuse prepared layouts and lazily read legacy or v2 teacher tensors."""
from src.sft1 import data as stage1
from src.sft2.tokens import ensure_boundary_tokens, BOUNDARY_POLICY, load_processor
from ..data import PreparedDataset

__all__ = ['Stage2Dataset', 'Stage2Collator', 'load_processor']


class Stage2Dataset(PreparedDataset):
    stage = "sft2_latent"


class Stage2Collator(stage1.WarmupCollator):
    def __init__(self, processor, model_config, manifest, teacher_cache_dir=None, teacher_manifest=None):
        super().__init__(processor, model_config, manifest)
        self.teacher_cache_dir = teacher_cache_dir
        self._teacher_reader = None
        if teacher_cache_dir is not None and teacher_manifest is not None:
            from .teacher import TeacherTargetReader
            # Carry the small header into workers instead of reparsing a large
            # legacy manifest's per-record inventory in every worker.
            self._teacher_reader = TeacherTargetReader(teacher_cache_dir, teacher_manifest)

    def __call__(self, records):
        import torch
        # The inherited collator handles deduplicated vision execution and maps
        # all occurrences back to feature spans. mRoPE only sees question grids.
        views = [{**r, "image_grid_thw": [i["grid"] for i in r["images"] if i["kind"] == "question"]}
                 for r in records]
        result = super().__call__(views)
        boundary_ids = list(ensure_boundary_tokens(self.processor))
        if any(r.get("latent_boundary_ids") != boundary_ids or r.get("boundary_policy") != BOUNDARY_POLICY
               for r in records):
            raise ValueError("Unmarked or incompatible stage-II records; rebuild the prepared cache")
        result["latent_boundary_ids"] = boundary_ids
        action_count = max((len(r["actions"]) for r in records), default=0)
        hidden_size = self.config.get("hidden_size")
        targets = None
        target_mask = torch.zeros((len(records), action_count), dtype=torch.bool)
        if self.teacher_cache_dir is not None:
            from .teacher import TeacherTargetReader
            if self._teacher_reader is None:
                self._teacher_reader = TeacherTargetReader(self.teacher_cache_dir)
            loaded = [self._teacher_reader(r["record_id"]) for r in records]
            if hidden_size is None and loaded:
                hidden_size = loaded[0].shape[-1]
            targets = torch.zeros((len(records), action_count, hidden_size), dtype=loaded[0].dtype)
            for row, (record, target) in enumerate(zip(records, loaded)):
                count = len(record["actions"])
                if tuple(target.shape) != (count, hidden_size):
                    raise ValueError("Teacher target shape does not match action count and backbone hidden size")
                targets[row, :count] = target
                if not record.get("dummy"):
                    target_mask[row, :count] = True
        elif action_count:
            raise ValueError("Action state targets require teacher_cache_dir; generate the offline teacher cache first")
        counts = {"ce": result["ce_count"], "visual": 0, "action_words": 0, "action_state": 0}
        for record in records:
            if record.get("dummy"):
                continue
            counts["visual"] += sum(len(s["visual_positions"]) for s in record["segments"])
            counts["action_words"] += sum(len(a["target_ids"]) for a in record["actions"])
            counts["action_state"] += len(record["actions"])
        result.update(actions=[r["actions"] for r in records], teacher_targets=targets,
                      teacher_action_mask=target_mask, loss_counts=counts,
                      sample_mask=torch.tensor([not r.get("dummy", False) for r in records], dtype=torch.bool),
                      dummy=[bool(r.get("dummy")) for r in records], record_ids=[r["record_id"] for r in records])
        return result
