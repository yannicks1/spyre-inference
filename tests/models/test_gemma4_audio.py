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

"""``SpyreGemma4AudioEncoder``'s rebuilt conformer against the stock tower, on CPU in fp32."""

from types import SimpleNamespace

import pytest
import torch

modeling_gemma4 = pytest.importorskip("transformers.models.gemma4.modeling_gemma4")
configuration_gemma4 = pytest.importorskip("transformers.models.gemma4.configuration_gemma4")

from spyre_inference.models import gemma4_audio  # noqa: E402

MEL_BINS = 16  # upstream ties the mel bins to the first subsampling width


def _stock():
    config = configuration_gemma4.Gemma4AudioConfig(
        hidden_size=64,
        num_attention_heads=2,
        num_hidden_layers=2,
        subsampling_conv_channels=[MEL_BINS, 8],
        output_proj_dims=48,
    )
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    tower = modeling_gemma4.Gemma4AudioModel(config).float().eval()
    embedder = modeling_gemma4.Gemma4MultimodalEmbedder(config, SimpleNamespace(hidden_size=32))
    with torch.no_grad():
        for name, p in [*tower.named_parameters(), *embedder.named_parameters()]:
            if "norm" in name:
                p.copy_(1 + 0.1 * torch.randn_like(p))
            else:
                p.copy_(0.2 * torch.randn_like(p))
        # Finite bounds, tight enough that every clamp engages.
        for name, buf in tower.named_buffers():
            if name.endswith(("input_min", "output_min")):
                buf.fill_(-2.0)
            elif name.endswith(("input_max", "output_max")):
                buf.fill_(2.0)
    return tower, embedder.float().eval()


@torch.no_grad()
def _reference(tower, embedder, mel: torch.Tensor) -> torch.Tensor:
    out = tower(mel[None], attention_mask=torch.ones(1, mel.shape[0], dtype=torch.bool))
    return embedder(out.last_hidden_state[0])[out.attention_mask[0]]


# Within one 12-token attention chunk and past it, at every frame count mod 4: 2 mod 4 is
# where layer 1 reads layer 0's padding beside the last frame.
@pytest.mark.parametrize("frames", [1, 6, 136, 138, 203])
def test_encoder_matches_stock_tower(frames):
    tower, embedder = _stock()
    encoder = gemma4_audio.SpyreGemma4AudioEncoder(tower, embedder, 64, torch.float32)
    torch.manual_seed(frames)
    mel = torch.randn(frames, MEL_BINS)

    ref = _reference(tower, embedder, mel)
    out = encoder.encode(mel)

    assert out.shape == ref.shape == (gemma4_audio.audio_tokens(frames), 32)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)


def test_audio_items_drop_the_padded_frames():
    features = torch.arange(12.0).view(2, 3, 2)
    mask = torch.tensor([[True, True, False], [True, True, True]])
    items = gemma4_audio.audio_items(
        {"input_features_padded": features, "input_features_mask": mask}
    )
    assert [t.shape[0] for t in items] == [2, 3]
    torch.testing.assert_close(items[0], features[0, :2])
