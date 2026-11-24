"""Attention math, layer selection, mask isolation and checkpoint memory contracts."""
import copy
import sys
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from sft_v3.modules import CacheAttention
from sft_v3.history import cache_interaction
from sft_v3.sft1.config import WarmupConfig
from sft_v3.sft2.config import Stage2Config
from tests.test_sft_v3_model import make_model
from tests.test_sft1_model import example_batch
from tests.interaction_fixtures import TinyRotary
from src.interaction.execution import multimodal_rope


@pytest.fixture(autouse=True)
def small_cpu():
    torch.set_num_threads(1)
    torch.manual_seed(205)


@pytest.mark.parametrize('Config', [WarmupConfig, Stage2Config])
def test_layer_is_positive_one_based_and_defaults_to_21(Config):
    assert Config().kv_cache_layer == Config.load().kv_cache_layer == 21
    for value in [0, -1, True, 1.5, '21']:
        with pytest.raises(ValueError, match='kv_cache_layer'):
            Config(kv_cache_layer=value).validate()
    with pytest.raises(ValueError, match='exceeds'):
        make_model(1, kv_cache_layer=3)


def attention_inputs():
    module = CacheAttention(16, 6, 2, 8, [1, 1, 2])
    query = torch.randn(3, 3, 16, requires_grad=True)
    keys = torch.randn(3, 2, 11, 8, requires_grad=True)
    values = torch.randn_like(keys, requires_grad=True)
    mask = torch.tensor([[True] * 8 + [False] * 3, [True] * 11, [False] * 11])
    positions = torch.arange(11, 14)[None, None].expand(3, 3, -1).clone()
    positions[1] += 4  # Exercise distinct mRoPE axes.
    cos, sin = TinyRotary()(query, positions)
    return module, query, keys, values, mask, cos, sin


def test_cached_kv_attention_matches_explicit_gqa_with_query_rope_only():
    module, query, keys, values, mask, cos, sin = attention_inputs()
    output = module(query, keys, values, mask, cos, sin, 'sdpa')
    q = module.q(query).view(3, 3, 6, 8).transpose(1, 2)
    q, _ = multimodal_rope(q, torch.zeros_like(q), cos, sin, [1, 1, 2])
    k, v = keys.repeat_interleave(3, 1), values.repeat_interleave(3, 1)
    probabilities = (q @ k.transpose(-2, -1) / 8 ** .5).masked_fill(~mask[:, None, None], -torch.inf)
    # All-masked rows have a defined zero attention result.
    attended = probabilities[:2].softmax(-1) @ v[:2]
    expected = torch.cat((attended, torch.zeros_like(attended[:1])))
    expected = module.out(expected.transpose(1, 2).reshape(3, 3, -1))
    torch.testing.assert_close(output, expected, atol=1e-6, rtol=1e-5)
    output.square().sum().backward()
    assert keys.grad[:2].norm() > 0 and values.grad[:2].norm() > 0
    assert keys.grad[0, :, 8:].count_nonzero() == values.grad[0, :, 8:].count_nonzero() == 0
    assert keys.grad[2].count_nonzero() == values.grad[2].count_nonzero() == 0
    bad_k, bad_v = keys.detach().clone(), values.detach().clone()
    bad_k.masked_fill_(~mask[:, None, :, None], float('nan'))
    bad_v.masked_fill_(~mask[:, None, :, None], float('nan'))
    torch.testing.assert_close(module(query, bad_k, bad_v, mask, cos, sin, 'sdpa'), output)


def test_flash_varlen_layout_matches_sdpa_without_repeating_kv(monkeypatch):
    module, query, keys, values, mask, cos, sin = attention_inputs()
    calls = []
    def flash(q, k, v, cu_q, cu_k, max_q, max_k, dropout_p, causal):
        calls.append((q.shape, k.shape, causal))
        assert not causal and dropout_p == 0 and max_q == 3 and max_k == 11
        results = []
        for index in range(len(cu_q) - 1):
            qi = q[cu_q[index]:cu_q[index + 1]].transpose(0, 1)[None]
            ki = k[cu_k[index]:cu_k[index + 1]].transpose(0, 1)[None]
            vi = v[cu_k[index]:cu_k[index + 1]].transpose(0, 1)[None]
            results.append(F.scaled_dot_product_attention(qi, ki, vi, enable_gqa=True)[0].transpose(0, 1))
        return torch.cat(results)
    monkeypatch.setitem(sys.modules, 'flash_attn', SimpleNamespace(flash_attn_varlen_func=flash))
    expected = module(query, keys, values, mask, cos, sin, 'sdpa')
    actual = module(query, keys, values, mask, cos, sin, 'flash_attention_2')
    torch.testing.assert_close(actual, expected)
    tensors = [query, keys, values, *module.parameters()]
    for left, right in zip(torch.autograd.grad(actual.square().sum(), tensors, retain_graph=True),
                           torch.autograd.grad(expected.square().sum(), tensors)):
        torch.testing.assert_close(left, right, atol=2e-6, rtol=2e-5)
    assert calls == [(torch.Size([6, 6, 8]), torch.Size([19, 2, 8]), False)]


def test_only_selected_layer_is_used_and_checkpoint_retains_chunks_not_full_prefix():
    model = make_model(1, activation_checkpointing=True)
    # Distinct immutable chunks in two decoder layers, with gradients attached.
    cache = tuple((tuple(torch.randn(2, 1, length, 8, requires_grad=True) for length in (7, 5)),
                   tuple(torch.randn(2, 1, length, 8, requires_grad=True) for length in (7, 5)))
                  for _ in range(2))
    batch = {'attention_mask': torch.ones(2, 15, dtype=torch.bool),
             'position_ids': torch.arange(15)[None, None].expand(3, 2, -1)}
    slots = torch.randn(1, 16, 24, requires_grad=True)
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
        result, _ = cache_interaction(model.interaction, model.decoder, cache, batch, [1], 12,
                                      slots, model.recipe)
    assert not any(tuple(t.shape) == (1, 1, 12, 8) for t in saved)
    result.square().sum().backward()
    assert all(t.grad is None for chunks in cache[0] for t in chunks)
    for chunks in cache[1]:
        for tensor in chunks:
            assert tensor.grad[1].norm() > 0 and tensor.grad[0].count_nonzero() == 0
    with pytest.raises(ValueError, match='exactly'):
        cache_interaction(model.interaction, model.decoder, cache, batch, [1], 11, slots, model.recipe)


@pytest.mark.parametrize('stage', [1, 2])
def test_changing_selected_layer_changes_interaction_without_extra_decoder_calls(stage):
    from tests.test_sft2_model import example_batch as stage2_batch
    original = make_model(stage, kv_cache_layer=1)
    other = copy.deepcopy(original)
    other.recipe.kv_cache_layer = 2
    batch, features = (example_batch if stage == 1 else stage2_batch)()
    calls = [0, 0]
    for index, model in enumerate((original, other)):
        chunk = model.executor.chunk
        def wrapper(*args, _chunk=chunk, _index=index, **kwargs):
            calls[_index] += 1
            return _chunk(*args, **kwargs)
        model.executor.chunk = wrapper
    first, second = original.trajectory(batch, features), other.trajectory(batch, features)
    assert calls[0] == calls[1]
    key = next(iter(first.interactions))
    assert not torch.allclose(first.interactions[key], second.interactions[key])
