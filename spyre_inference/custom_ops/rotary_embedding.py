# Copyright 2026 The Spyre-Inference Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Spyre OOT replacement for RotaryEmbedding.

Applies neox RoPE on Spyre as ``x * cos + rotate_half(x) * sin`` over whole heads, with
``rotate_half`` a matmul by a constant signed permutation: a view that splits a head into
halves does not lower when a half is narrower than a stick. ``forward_oot`` gathers this
pass's cos/sin rows from a device-resident cache with ``index_select``, directly in the
enclosing compile graph (the transformer block, by default).

The cache must be materialized on-device *before* compile: building it inside the traced
forward (host chunk/stack/view then device transfer) segfaults libsenlib during warmup.
``_apply`` primes it when the module moves to Spyre, ahead of ``torch.compile``.

A neox partial rotary (``rotary_dim < head_size``: GLM-4.x, MiniMax-M3, Qwen3-Next)
rotates the first ``rotary_dim`` dims; the cache is cos 1, sin 0 past them.

Only neox-style rotary is supported; interleaved (GPT-J style) configs raise
``NotImplementedError``.
"""

import torch
import torch.nn.functional as F
from vllm.config import get_current_vllm_config_or_none
from vllm.model_executor.layers.rotary_embedding.base import (
    RotaryEmbedding,
    RotaryEmbeddingBase,
)
from vllm.model_executor.layers.rotary_embedding.gemma4_rope import (
    Gemma4RotaryEmbedding,
)
from vllm.model_executor.layers.rotary_embedding.llama3_rope import (
    Llama3RotaryEmbedding,
)
from vllm.model_executor.layers.rotary_embedding.yarn_scaling_rope import (
    YaRNScalingRotaryEmbedding,
)

from .utils import place_row_gathered


def _rotate_half_matrix(head_size: int, rotary_dim: int, dtype: torch.dtype) -> torch.Tensor:
    """``x @ R == cat(-x[half:], x[:half])`` over the first ``rotary_dim`` dims and zero
    past them: neox ``rotate_half`` as a signed permutation."""
    half = rotary_dim // 2
    idx = torch.arange(half)
    r = torch.zeros(head_size, head_size, dtype=dtype)
    r[idx + half, idx] = -1.0
    r[idx, idx + half] = 1.0
    return r


def _rotate_neox(
    x: torch.Tensor,
    cos_sin: torch.Tensor,
    rotate_half: torch.Tensor,
    head_size: int,
) -> torch.Tensor:
    """Neox RoPE as ``x * cos + rotate_half(x) * sin``, viewing only whole heads.

    ``x`` is [T, H*head_size] or [T, H, head_size]; ``cos_sin`` is [T, 2, head_size].
    """
    num_tokens = x.shape[0]
    heads = x.view(num_tokens, -1, head_size)
    cos, sin = cos_sin[:, 0].unsqueeze(1), cos_sin[:, 1].unsqueeze(1)
    rotated = (heads.reshape(-1, head_size) @ rotate_half).view(heads.shape)
    return (heads * cos + rotated * sin).view(x.shape)


class _SpyreRotaryMixin:
    """Spyre RoPE wiring shared by the OOT rotary classes.

    The rotation cache is derived lazily on CPU from the base ``cos_sin_cache``
    (inheriting all rope-scaling variants), and ``_apply`` places it and the rotate-half
    matrix on the device when the module moves there.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Only neox rotary has a Spyre kernel; gptj/interleaved rotary is rejected here
        # rather than run on CPU.
        if not self.is_neox_style:
            raise NotImplementedError(
                "SpyreRoPE supports only neox-style rotary; got is_neox_style="
                f"{self.is_neox_style}, rotary_dim={self.rotary_dim}, "
                f"head_size={self.head_size}."
            )
        # A model may request its cache at a wider dtype than it runs in.
        # For example gpt-oss models ask for fp32.
        vllm_config = get_current_vllm_config_or_none()
        model_config = vllm_config.model_config if vllm_config is not None else None
        if model_config is not None and self.cos_sin_cache.dtype != model_config.dtype:
            self.cos_sin_cache = self.cos_sin_cache.to(model_config.dtype)
        self._rotation_cache: torch.Tensor | None = None
        self._rotate_half = _rotate_half_matrix(
            self.head_size, self.rotary_dim, self.cos_sin_cache.dtype
        )

    def _apply(self, fn, recurse=True):
        # Skip super()._apply: cos_sin_cache is intentionally CPU-pinned and this module
        # holds no other movable tensor, so there is nothing to relocate. We instead prime
        # the device rotation cache here (before torch.compile traces forward_oot).
        self._rotation_cache = place_row_gathered(
            self._get_rotation_cache(), fn, "RoPE rotation cache"
        )
        self._rotate_half = fn(self._rotate_half)
        return self

    def _get_rotation_cache(self) -> torch.Tensor:
        """``[max_pos, 2 * head_size]`` rows ``[cos | cos | 1 | sin | sin | 0]``, the ones
        and zeros past ``rotary_dim``, gathered on-device by position."""
        if self._rotation_cache is None:
            cos, sin = self.cos_sin_cache.chunk(2, dim=-1)
            # A padded head (e.g. 96 -> 128) carries fix_padded_rope's narrower original
            # cache: zero-pad each half, where the head padding puts zeros in x.
            pad = self.rotary_dim // 2 - cos.shape[-1]
            if pad and self.rotary_dim != self.head_size:
                raise NotImplementedError(
                    "SpyreRoPE does not support a partial rotary with a padded head_dim: "
                    f"the injected cache holds {2 * cos.shape[-1]} rotary dims, the padded "
                    f"rope rotates {self.rotary_dim}."
                )
            rest = self.head_size - self.rotary_dim
            cos = F.pad(F.pad(cos, (0, pad)).repeat(1, 2), (0, rest), value=1.0)
            sin = F.pad(F.pad(sin, (0, pad)).repeat(1, 2), (0, rest))
            self._rotation_cache = torch.cat([cos, sin], dim=-1)
        return self._rotation_cache

    def forward_oot(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # Cache was primed in _apply before compile, so only the index_select is traced.
        cos_sin = self._get_rotation_cache().index_select(0, positions.flatten())
        cos_sin = cos_sin.view(-1, 2, self.head_size)
        out_query = _rotate_neox(query, cos_sin, self._rotate_half, self.head_size)
        out_key = (
            _rotate_neox(key, cos_sin, self._rotate_half, self.head_size)
            if key is not None
            else None
        )
        return out_query, out_key


@RotaryEmbeddingBase.register_oot(name="RotaryEmbedding")
class SpyreRotaryEmbedding(_SpyreRotaryMixin, RotaryEmbedding):
    """OOT RotaryEmbedding that applies the rotation on Spyre."""

    pass


@RotaryEmbeddingBase.register_oot(name="Llama3RotaryEmbedding")
class SpyreLlama3RotaryEmbedding(_SpyreRotaryMixin, Llama3RotaryEmbedding):
    """OOT Llama3RotaryEmbedding that applies the rotation on Spyre."""

    pass


@RotaryEmbeddingBase.register_oot(name="YaRNScalingRotaryEmbedding")
class SpyreYaRNScalingRotaryEmbedding(_SpyreRotaryMixin, YaRNScalingRotaryEmbedding):
    """OOT YaRNScalingRotaryEmbedding that applies the rotation on Spyre."""

    pass


@RotaryEmbeddingBase.register_oot(name="Gemma4RotaryEmbedding")
class SpyreGemma4RotaryEmbedding(_SpyreRotaryMixin, Gemma4RotaryEmbedding):
    """OOT Gemma4RotaryEmbedding (proportional RoPE) that applies the rotation on Spyre.

    ``partial_rotary_factor < 1`` but ``rotary_dim == head_size`` with the non-rotated
    frequencies identity-padded, so the neox full-rotary path applies unchanged.
    """

    pass
