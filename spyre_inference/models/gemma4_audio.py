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

"""Gemma 4's audio tower (a USM conformer) rebuilt as stick-aligned matmuls.

Upstream's blocked local attention (``unfold`` and a relative shift), stride-2 subsampling
convolutions and depthwise causal convolution do not lower on Spyre. The host gathers each
output's mel window, then three static-shape graphs run the subsampling, every conformer layer
(one shared graph) and the output projection.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from functools import cache, lru_cache
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from vllm.logger import init_logger

from spyre_inference.custom_ops.utils import convert
from spyre_inference.models._vision_encoder import MASK_MIN
from spyre_inference.multimodal.utils import STICK, align_up, linear_weight

logger = init_logger(__name__)

_TAPS = 9
# Two stacked 3x3 stride-2 convolutions see a 7x7 window of their input, held in one stick.
_WINDOW = 7
# Relative-position factorization period, at least twice the attention window.
_PERIOD = 32


def _ceil_half(n: int) -> int:
    return -(-n // 2)


def audio_tokens(frames: int) -> int:
    """Tokens an item of ``frames`` mel frames produces: two stride-2 convolutions."""
    return _ceil_half(_ceil_half(frames))


def _host(t: torch.Tensor) -> torch.Tensor:
    return convert(t.detach(), device="cpu").float()


def _buffer(t: torch.Tensor) -> nn.Parameter:
    return nn.Parameter(t.float().contiguous(), requires_grad=False)


class _ClippedLinear(nn.Module):
    """``Gemma4ClippableLinear``; tensor bounds, not floats, keep every layer on one graph."""

    input_min: torch.Tensor
    input_max: torch.Tensor
    output_min: torch.Tensor
    output_max: torch.Tensor

    def __init__(self, clippable: Any, rows: slice | None = None) -> None:
        super().__init__()
        weight = _host(linear_weight(clippable.linear))
        if rows is not None:
            weight = weight[rows]
        self.weight_t = _buffer(weight.t())
        self.clipped = bool(clippable.use_clipped_linears)
        if self.clipped:
            for name in ("input_min", "input_max", "output_min", "output_max"):
                self.register_buffer(name, _host(getattr(clippable, name)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.clipped:
            return torch.matmul(x, self.weight_t)
        x = torch.clamp(x, self.input_min, self.input_max)
        return torch.clamp(torch.matmul(x, self.weight_t), self.output_min, self.output_max)


def _rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    """Upstream's RMSNorm in fp32: a squared activation can pass fp16's range."""
    h = x.float()
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    if weight is not None:
        h = h * weight.float()
    return h.to(x.dtype)


class _Norm(nn.Module):
    def __init__(self, norm: Any) -> None:
        super().__init__()
        self.weight = _buffer(_host(norm.weight))
        self.eps = float(norm.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _rms_norm(x, self.weight, self.eps)


class _FeedForward(nn.Module):
    def __init__(self, ffn: Any) -> None:
        super().__init__()
        self.pre_norm = _Norm(ffn.pre_layer_norm)
        self.up = _ClippedLinear(ffn.ffw_layer_1)
        self.down = _ClippedLinear(ffn.ffw_layer_2)
        self.post_norm = _Norm(ffn.post_layer_norm)
        self.scale = float(ffn.post_layer_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Upstream clamps to gradient_clipping first, past fp16's range: a no-op here.
        h = self.down(F.silu(self.up(self.pre_norm(x))))
        return x + self.post_norm(h) * self.scale


def _relative_position_factors(attn: Any, pos_enc: Any) -> torch.Tensor:
    """``[H, D, 2P]`` factors ``[X | Y]`` that turn upstream's relative shift into matmuls.

    Upstream adds ``q_i . R[i - k]`` for ``0 <= i - k < W``. As ``sum_m cos(2 pi m n / P) / P``
    is 1 when ``P`` divides ``n`` and 0 otherwise, with ``P >= 2W`` that equals ``q_i`` rotated
    by its position, times ``X_m, Y_m = sum_d R[d] cos, sin(2 pi m d / P) / P``, dotted with each
    key's ``[cos | sin]`` (`_relative_position_tables`). Assumes no right context, as in every
    gemma-4 audio config.
    """
    num_heads, head_dim = attn.num_heads, attn.head_dim
    window = attn.max_past_horizon
    # Recomputed rather than read off the buffer, which the tower built at the model dtype.
    timescales = pos_enc.hidden_size // 2
    increment = math.log(10000.0) / max(timescales - 1, 1)
    inv_timescales = torch.exp(torch.arange(timescales, dtype=torch.float64) * -increment)
    dist = torch.arange(window, dtype=torch.float64)[:, None]
    scaled = dist * inv_timescales[None, :]
    sinusoid = torch.cat([torch.sin(scaled), torch.cos(scaled)], dim=-1)
    rel_weight = _host(linear_weight(attn.relative_k_proj)).double()
    rel = (sinusoid @ rel_weight.t()).view(window, num_heads, head_dim)  # R[d]
    m = torch.arange(_PERIOD, dtype=torch.float64)
    angle = 2 * math.pi * dist * m[None, :] / _PERIOD  # [W, P]
    x = torch.einsum("dhe,dm->hem", rel, torch.cos(angle)) / _PERIOD
    y = torch.einsum("dhe,dm->hem", rel, torch.sin(angle)) / _PERIOD
    return torch.cat([x, y], dim=-1).float()


@cache
def _relative_position_tables(bucket: int, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
    """Host ``(c1, c2, keys_t)``: each query's rotation ``xy * c1 + yx * c2`` and each key's
    ``[cos | sin]``, transposed."""
    pos = torch.arange(bucket, dtype=torch.float64)[:, None] % _PERIOD
    angle = 2 * math.pi * pos * torch.arange(_PERIOD, dtype=torch.float64)[None, :] / _PERIOD
    cos, sin = torch.cos(angle), torch.sin(angle)
    c1 = torch.cat([cos, -cos], dim=-1)
    c2 = torch.cat([sin, sin], dim=-1)
    keys_t = torch.cat([cos, sin], dim=-1).t()
    return tuple(t.to(dtype).contiguous() for t in (c1, c2, keys_t))


class _Attention(nn.Module):
    """Upstream's blocked local attention, computed densely over the bucket under a band mask."""

    def __init__(self, attn: Any, pos_enc: Any) -> None:
        super().__init__()
        self.num_heads, self.head_dim = attn.num_heads, attn.head_dim
        self.q_proj = _ClippedLinear(attn.q_proj)
        self.k_proj = _ClippedLinear(attn.k_proj)
        self.v_proj = _ClippedLinear(attn.v_proj)
        self.post = _ClippedLinear(attn.post)
        per_dim = F.softplus(_host(attn.per_dim_scale)) * attn.q_scale
        self.q_scale = _buffer(per_dim.repeat(self.num_heads))
        self.k_scale = float(attn.k_scale)
        self.softcap = float(attn.attention_logits_soft_cap)
        factors = _relative_position_factors(attn, pos_enc)
        half = factors.shape[-1] // 2
        self.rel_xy = _buffer(factors)
        self.rel_yx = _buffer(torch.cat([factors[..., half:], factors[..., :half]], dim=-1))

    def forward(
        self, h: torch.Tensor, mask: torch.Tensor, rel: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        c1, c2, keys_t = rel
        tokens = h.shape[0]
        shape = (tokens, self.num_heads, self.head_dim)
        # Head-major copies: eager cannot restickify a transposed view into a batched matmul.
        q = (self.q_proj(h) * self.q_scale).view(shape).transpose(0, 1).contiguous()
        k = (self.k_proj(h) * self.k_scale).view(shape).transpose(0, 1).contiguous()
        v = self.v_proj(h).view(shape).transpose(0, 1).contiguous()
        rel_q = torch.matmul(q, self.rel_xy) * c1 + torch.matmul(q, self.rel_yx) * c2
        scores = torch.matmul(q, k.transpose(1, 2)) + torch.matmul(rel_q, keys_t)
        scores = torch.tanh(scores / self.softcap) * self.softcap + mask
        out = torch.matmul(torch.softmax(scores, dim=-1), v)
        return self.post(out.transpose(0, 1).reshape(tokens, -1))


class _LightConv(nn.Module):
    def __init__(self, lconv: Any) -> None:
        super().__init__()
        hidden = lconv.config.hidden_size
        self.pre_norm = _Norm(lconv.pre_layer_norm)
        self.start_a = _ClippedLinear(lconv.linear_start, rows=slice(0, hidden))
        self.start_b = _ClippedLinear(lconv.linear_start, rows=slice(hidden, 2 * hidden))
        weight = _host(lconv.depthwise_conv1d.weight)  # [C, 1, K]
        self.kernel = weight.shape[-1]
        self.taps = nn.ParameterList(_buffer(weight[:, 0, s]) for s in range(self.kernel))
        self.conv_norm = _Norm(lconv.conv_norm)
        self.end = _ClippedLinear(lconv.linear_end)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pre_norm(x)
        h = self.start_a(h) * torch.sigmoid(self.start_b(h))
        tokens = h.shape[0]
        # Causal: output t reads inputs t-K+1..t, zero before the item starts.
        padded = F.pad(h, (0, 0, self.kernel - 1, 0))
        conv = padded[:tokens] * self.taps[0]
        for s in range(1, self.kernel):
            conv = conv + padded[s : s + tokens] * self.taps[s]
        return x + self.end(F.silu(self.conv_norm(conv)))


class SpyreGemma4AudioLayer(nn.Module):
    def __init__(self, layer: Any, pos_enc: Any) -> None:
        super().__init__()
        self.feed_forward1 = _FeedForward(layer.feed_forward1)
        self.norm_pre_attn = _Norm(layer.norm_pre_attn)
        self.self_attn = _Attention(layer.self_attn, pos_enc)
        self.norm_post_attn = _Norm(layer.norm_post_attn)
        self.lconv1d = _LightConv(layer.lconv1d)
        self.feed_forward2 = _FeedForward(layer.feed_forward2)
        self.norm_out = _Norm(layer.norm_out)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        rel_c1: torch.Tensor,
        rel_c2: torch.Tensor,
        rel_keys_t: torch.Tensor,
    ) -> torch.Tensor:
        x = self.feed_forward1(x)
        h = self.self_attn(self.norm_pre_attn(x), mask, (rel_c1, rel_c2, rel_keys_t))
        x = x + self.norm_post_attn(h)
        x = self.feed_forward2(self.lconv1d(x))
        return self.norm_out(x)


def _layer_norm_in(x: torch.Tensor, weight: torch.Tensor, lanes: int, eps: float) -> torch.Tensor:
    """LayerNorm (no bias) over the first ``lanes`` channels of a zero-padded last dim."""
    h = x.float()
    width = h.shape[-1]
    mean = h.sum(-1, keepdim=True) / lanes
    centred = h - mean
    if lanes != width:
        # The padding lanes hold zero, so they only shift the centred sum of squares.
        var = (centred.pow(2).sum(-1, keepdim=True) - (width - lanes) * mean.pow(2)) / lanes
    else:
        var = centred.pow(2).mean(-1, keepdim=True)
    # The padded weight is zero, so the padding lanes come out zero.
    return (centred * torch.rsqrt(var + eps) * weight.float()).to(x.dtype)


class SpyreGemma4AudioSubsample(nn.Module):
    """``Gemma4AudioSubSampleConvProjection`` on `audio_windows`' output.

    Layer 0 is a matmul with its kernel at each of layer 1's 9 tap offsets in the window, and
    layer 1 sums one matmul per tap.
    """

    def __init__(self, sub: Any) -> None:
        super().__init__()
        conv0 = _host(sub.layer0.conv.weight)  # [C0, 1, 3, 3]
        conv1 = _host(sub.layer1.conv.weight)  # [C1, C0, 3, 3]
        c0, c1 = conv0.shape[0], conv1.shape[0]
        self.channels0, self.channels1 = c0, c1
        self.lanes1 = align_up(c1)
        # Layer 1's tap (dt, df) reads the layer-0 output at window rows 2dt.., columns 2df..
        w0 = torch.zeros(_TAPS, STICK, c0)
        for tap in range(_TAPS):
            dt, df = divmod(tap, 3)
            for i in range(3):
                for j in range(3):
                    w0[tap, (2 * dt + i) * _WINDOW + 2 * df + j] = conv0[:, 0, i, j]
        self.w0 = _buffer(w0)
        self.norm0 = _buffer(_host(sub.layer0.norm.weight))
        self.eps0 = float(sub.layer0.norm.eps)
        w1 = conv1.reshape(c1, c0, _TAPS).permute(2, 1, 0)  # [9, C0, C1]
        self.w1 = _buffer(F.pad(w1, (0, self.lanes1 - c1)))
        self.norm1 = _buffer(F.pad(_host(sub.layer1.norm.weight), (0, self.lanes1 - c1)))
        self.eps1 = float(sub.layer1.norm.eps)
        proj = _host(linear_weight(sub.input_proj_linear))  # [hidden, bins * C1]
        bins = proj.shape[1] // c1
        self.bins = bins
        wp = proj.t().reshape(bins, c1, -1)  # [bins, C1, hidden]
        self.wp = _buffer(F.pad(wp, (0, 0, 0, self.lanes1 - c1)))

    def forward(self, windows: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        """``[bins * tokens, STICK]`` and ``[9, 1, tokens, 1]`` -> ``[tokens, hidden]``."""
        h0 = torch.matmul(windows, self.w0)  # [9, bins * tokens, C0]
        h0 = F.relu(_layer_norm_in(h0, self.norm0, self.channels0, self.eps0))
        h0 = (h0.view(_TAPS, self.bins, -1, self.channels0) * keep).view(h0.shape)
        h1 = torch.matmul(h0, self.w1).sum(dim=0)
        h1 = F.relu(_layer_norm_in(h1, self.norm1, self.channels1, self.eps1))
        h1 = h1.view(self.bins, -1, self.lanes1)
        return torch.matmul(h1, self.wp).sum(dim=0)


class SpyreGemma4AudioTail(nn.Module):
    """``output_proj``, then ``embed_audio``'s weightless RMSNorm and projection."""

    def __init__(self, tower: Any, embedder: Any) -> None:
        super().__init__()
        out_proj = tower.output_proj
        self.out_t = _buffer(_host(linear_weight(out_proj)).t())
        bias = getattr(out_proj, "bias", None)
        self.out_b = _buffer(_host(bias)) if bias is not None else None
        self.eps = float(embedder.eps)
        self.embed_t = _buffer(_host(linear_weight(embedder.embedding_projection)).t())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.matmul(x, self.out_t)
        if self.out_b is not None:
            x = x + self.out_b
        return torch.matmul(_rms_norm(x, None, self.eps), self.embed_t)


def audio_windows(
    mel: torch.Tensor, bucket: int, bins: int, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Host: each output's 7x7 mel window ``[bins * bucket, STICK]``, bins major, and ``keep``.

    ``keep`` ``[9, 1, bucket, 1]`` zeroes the layer-0 outputs layer 1 reads past the item: with
    an even frame count the first of them still reads the last frame, so its window is not zero.
    """
    frames, mel_bins = mel.shape
    tokens = audio_tokens(frames)
    token = torch.arange(bucket)
    offset = torch.arange(_WINDOW) - 3
    t0 = 4 * token[:, None] + offset  # [bucket, 7]
    f0 = 4 * torch.arange(bins)[:, None] + offset  # [bins, 7]
    rows = (t0 >= 0) & (t0 < frames) & (token < tokens)[:, None]
    cols = (f0 >= 0) & (f0 < mel_bins)
    inside = cols[:, None, None, :] & rows[None, :, :, None]  # [bins, bucket, 7, 7]
    flat = torch.cat([mel.float().reshape(-1), mel.new_zeros(1, dtype=torch.float32)])
    index = torch.where(inside, t0[None, :, :, None] * mel_bins + f0[:, None, None, :], -1)
    windows = flat[index].reshape(bins * bucket, _WINDOW * _WINDOW)
    t1 = 2 * token + torch.arange(3).repeat_interleave(3)[:, None] - 1  # [9, bucket]
    keep = ((t1 >= 0) & (t1 < _ceil_half(frames))).view(_TAPS, 1, bucket, 1)
    return F.pad(windows, (0, STICK - windows.shape[1])).to(dtype), keep.to(dtype)


# One full [bucket, bucket] mask per item length.
@lru_cache(maxsize=16)
def audio_attention_mask(tokens: int, bucket: int, window: int, dtype: torch.dtype) -> torch.Tensor:
    """Host additive ``[bucket, bucket]`` mask: key ``k`` within ``window`` back of query ``i``
    (``0 <= i - k < window``), and inside the item."""
    pos = torch.arange(bucket)
    dist = pos[:, None] - pos[None, :]
    keep = (dist >= 0) & (dist < window) & (pos[None, :] < tokens)
    mask = torch.zeros(bucket, bucket, dtype=dtype)
    return mask.masked_fill(~keep, MASK_MIN)


class SpyreGemma4AudioEncoder(nn.Module):
    """The tower plus ``embed_audio``, rebuilt from the loaded upstream modules on the host."""

    def __init__(self, tower: Any, embedder: Any, max_tokens: int, dtype: torch.dtype) -> None:
        super().__init__()
        config = tower.config
        self.window = config.attention_context_left - 1
        self.subsample = SpyreGemma4AudioSubsample(tower.subsample_conv_projection)
        self.layers = nn.ModuleList(
            SpyreGemma4AudioLayer(layer, tower.rel_pos_enc)
            for layer in tower.layers[: config.num_hidden_layers]
        )
        self.tail = SpyreGemma4AudioTail(tower, embedder)
        # One bucket, the largest item's: each would compile all three graphs at warmup.
        self.bucket = align_up(max_tokens)
        self._compiled: dict[str, Any] = {}
        self.to(dtype)

    @property
    def mel_bins(self) -> int:
        return self.subsample.bins * 4

    def compile_graphs(self, **kwargs: Any) -> None:
        """Compile the three graphs; the layers compile in place and share one graph."""
        if self._compiled:
            return
        from spyre_inference.v1.worker import compile_guard

        options: dict[str, Any] = dict(backend="inductor", fullgraph=True, dynamic=False) | kwargs
        self._compiled["subsample"] = torch.compile(self.subsample, **options)
        self._compiled["tail"] = torch.compile(self.tail, **options)
        for name in ("subsample", "tail"):
            compile_guard.watch(self._compiled[name], f"SpyreGemma4AudioEncoder.{name}")
        for layer in self.layers:
            layer.compile(**options)
            compile_guard.watch(layer, "SpyreGemma4AudioLayer (audio block)")

    def encode(self, mel: torch.Tensor) -> torch.Tensor:
        """One item's ``[frames, mel_bins]`` features -> host ``[tokens, text_hidden]``."""
        mel = convert(mel, device="cpu")
        tokens = audio_tokens(mel.shape[0])
        bucket = self.bucket
        device, dtype = self.subsample.w0.device, self.subsample.w0.dtype
        subsample = self._compiled.get("subsample", self.subsample)
        tail = self._compiled.get("tail", self.tail)

        def upload(t: torch.Tensor) -> torch.Tensor:
            return convert(t, device=device)

        windows, keep = audio_windows(mel, bucket, self.subsample.bins, dtype)
        x = subsample(upload(windows), upload(keep))
        mask = upload(audio_attention_mask(tokens, bucket, self.window, dtype))
        rel = tuple(upload(t) for t in _relative_position_tables(bucket, dtype))
        for layer in self.layers:
            x = layer(x, mask, *rel)
        out = convert(tail(x), device="cpu")
        return out[:tokens]

    def warm(self) -> None:
        """Encode a silent full-length item, so the graphs compile here, not mid-request."""
        t0 = time.time()
        self.encode(torch.zeros(4 * self.bucket, self.mel_bins))
        logger.info("Audio encoder bucket %d compiled in %.1fs.", self.bucket, time.time() - t0)


def audio_items(audio_input: Mapping[str, Any]) -> list[torch.Tensor]:
    """Each item's valid ``[frames, mel_bins]`` features, from upstream's ``Gemma4AudioInputs``."""
    pairs = zip(
        audio_input["input_features_padded"], audio_input["input_features_mask"], strict=True
    )
    return [convert(feat, device="cpu")[convert(mask, device="cpu").bool()] for feat, mask in pairs]
