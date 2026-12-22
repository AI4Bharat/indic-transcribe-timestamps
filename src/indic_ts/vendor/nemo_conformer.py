# SPDX-FileCopyrightText: Copyright (c) 2020, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Inference-only copy of NeMo's Conformer encoder, for IndicConformer's CTC log-probs.

VENDORED from NVIDIA NeMo 3.1.0 (nemo_toolkit==3.1.0, Apache-2.0):
  - collections/asr/modules/conformer_encoder.py        ConformerEncoder (forward_internal, _create_masks)
  - collections/asr/parts/submodules/conformer_modules.py  ConformerLayer, ConformerConvolution, ConformerFeedForward
  - collections/asr/parts/submodules/multi_head_attention.py  RelPositionMultiHeadAttention, RelPositionalEncoding
  - collections/asr/parts/submodules/subsampling.py     ConvSubsampling ('dw_striding'), MaskedConvSequential (torch path)
  - collections/asr/parts/submodules/causal_convs.py    CausalConv1D (only its symmetric zero padding)

WHAT CHANGED AND WHY: NeMo is not a dependency of indic_ts (it pulls transformers 5.27, which breaks
Indic-Transcribe-Core), and the pipeline only needs the encoder's forward pass for one fixed config
(AI4Bharat's indicconformer_stt_multi_hybrid_rnnt_600m.nemo). So this keeps exactly the code paths that
config uses and removes everything else:
  - only self_attention_model='rel_pos', att_context_style='regular' with full context [-1, -1],
    subsampling='dw_striding' (non-causal), conv_norm_type='batch_norm', untie_biases=True, no out_proj,
    no reduction; other options raise in ``ConformerEncoder.__init__``.
  - inference only: no dropout, stochastic depth, streaming caches, adapters, access/interctc hooks,
    neural-type checking, export mixins, distributed max-length sync, Triton-fused subsampling (its
    torch path is kept; the two compute the same thing), or the manual-vs-SDPA switch (manual attention,
    NeMo's default use_pytorch_sdpa=False).
  - module and parameter names are unchanged, so NeMo's state dict loads with strict=True.
Numerics: checked against NeMo 3.1's ConformerEncoder on real audio (scripts/check_vendored_encoder.py).
"""

from __future__ import annotations

import math

import torch
from torch import nn

INF_VAL = 10000.0


def calc_length(lengths, all_paddings, kernel_size, stride, ceil_mode, repeat_num=1):
    """Output length of a conv / pooling layer (NeMo subsampling.calc_length)."""
    add_pad: float = all_paddings - kernel_size
    for _ in range(repeat_num):
        lengths = torch.div(lengths.to(dtype=torch.float) + add_pad, stride) + 1.0
        lengths = torch.ceil(lengths) if ceil_mode else torch.floor(lengths)
    return lengths.to(dtype=torch.int)


class MaskedConvSequential(nn.Sequential):
    """Conv stack that zeroes frames beyond each item's length before every layer (NeMo torch path)."""

    def forward(self, x, lengths):
        x = x.unsqueeze(1)  # (B, 1, T, F)
        lengths = lengths.long()
        mask = self._mask(x, lengths)
        for layer in self:
            x = x * mask.unsqueeze(1)
            x = layer(x)
            if isinstance(layer, nn.Conv2d) and layer.stride != (1, 1):
                pad = layer.padding[0]
                lengths = (lengths + 2 * pad - layer.kernel_size[0]) // layer.stride[0] + 1
                mask = self._mask(x, lengths)
        return x * mask.unsqueeze(1), lengths

    @staticmethod
    def _mask(x, lengths):
        b, _, t, f = x.shape
        m = torch.arange(t, device=x.device).expand(b, t) < lengths.unsqueeze(1)
        return m.unsqueeze(-1).expand(b, t, f).to(x.dtype)


class ConvSubsampling(nn.Module):
    """'dw_striding' subsampling: conv(3x3, /2) + ReLU, then (n-1) x [depthwise conv(/2), pointwise, ReLU]."""

    def __init__(self, subsampling_factor, feat_in, feat_out, conv_channels):
        super().__init__()
        self._sampling_num = int(math.log(subsampling_factor, 2))
        self._stride, self._kernel_size, self._pad = 2, 3, 1
        layers: list[nn.Module] = [
            nn.Conv2d(1, conv_channels, self._kernel_size, self._stride, self._pad), nn.ReLU(True)]
        for _ in range(self._sampling_num - 1):
            layers += [nn.Conv2d(conv_channels, conv_channels, self._kernel_size, self._stride, self._pad,
                                 groups=conv_channels),
                       nn.Conv2d(conv_channels, conv_channels, 1, 1, 0),
                       nn.ReLU(True)]
        self.conv = MaskedConvSequential(*layers)
        out_length = calc_length(torch.tensor(feat_in, dtype=torch.float), 2 * self._pad, self._kernel_size,
                                 self._stride, False, self._sampling_num)
        self.out = nn.Linear(conv_channels * int(out_length), feat_out)

    def forward(self, x, lengths):  # x: (B, T, F)
        x, lengths = self.conv(x, lengths)
        b, c, t, f = x.size()
        return self.out(x.transpose(1, 2).reshape(b, t, -1)), lengths


class RelPositionalEncoding(nn.Module):
    """Sinusoidal relative positions (Transformer-XL), with input scaling by sqrt(d_model)."""

    def __init__(self, d_model, max_len=5000, xscale=None):
        super().__init__()
        self.d_model, self.xscale = d_model, xscale
        self.extend_pe(max_len, torch.device("cpu"), torch.float32)

    def extend_pe(self, length, device, dtype):
        if hasattr(self, "pe") and self.pe.size(1) >= 2 * length - 1:
            return
        positions = torch.arange(length - 1, -length, -1, dtype=torch.float32, device=device).unsqueeze(1)
        pe = torch.zeros(positions.size(0), self.d_model, device=device)
        div_term = torch.exp(torch.arange(0, self.d_model, 2, dtype=torch.float32, device=device)
                             * -(math.log(INF_VAL) / self.d_model))
        pe[:, 0::2] = torch.sin(positions * div_term)
        pe[:, 1::2] = torch.cos(positions * div_term)
        pe = pe.unsqueeze(0).to(dtype)
        if hasattr(self, "pe"):
            self.pe = pe
        else:
            self.register_buffer("pe", pe, persistent=False)

    def forward(self, x):
        if self.xscale:
            x = x * self.xscale
        n = x.size(1)
        center = self.pe.size(1) // 2 + 1
        return x, self.pe[:, center - n: center + n - 1]


class RelPositionMultiHeadAttention(nn.Module):
    def __init__(self, n_head, n_feat):
        super().__init__()
        self.d_k, self.h = n_feat // n_head, n_head
        self.s_d_k = math.sqrt(self.d_k)
        self.linear_q = nn.Linear(n_feat, n_feat)
        self.linear_k = nn.Linear(n_feat, n_feat)
        self.linear_v = nn.Linear(n_feat, n_feat)
        self.linear_out = nn.Linear(n_feat, n_feat)
        self.linear_pos = nn.Linear(n_feat, n_feat, bias=False)
        self.pos_bias_u = nn.Parameter(torch.zeros(self.h, self.d_k))
        self.pos_bias_v = nn.Parameter(torch.zeros(self.h, self.d_k))

    @staticmethod
    def rel_shift(x):
        b, h, qlen, pos_len = x.size()
        x = torch.nn.functional.pad(x, pad=(1, 0))
        x = x.view(b, h, -1, qlen)
        return x[:, :, 1:].view(b, h, qlen, pos_len)

    def forward(self, x, mask, pos_emb):
        b = x.size(0)
        q = self.linear_q(x).view(b, -1, self.h, self.d_k)  # (B, T, H, d_k)
        k = self.linear_k(x).view(b, -1, self.h, self.d_k).transpose(1, 2)
        v = self.linear_v(x).view(b, -1, self.h, self.d_k).transpose(1, 2)
        p = self.linear_pos(pos_emb).view(pos_emb.size(0), -1, self.h, self.d_k).transpose(1, 2)
        q_u = (q + self.pos_bias_u).transpose(1, 2)
        q_v = (q + self.pos_bias_v).transpose(1, 2)
        matrix_ac = torch.matmul(q_u, k.transpose(-2, -1))
        matrix_bd = self.rel_shift(torch.matmul(q_v, p.transpose(-2, -1)))[:, :, :, : matrix_ac.size(-1)]
        scores = (matrix_ac + matrix_bd) / self.s_d_k
        if mask is not None:
            mask = mask.unsqueeze(1)
            scores = scores.masked_fill(mask, -INF_VAL)
            attn = torch.softmax(scores, dim=-1).masked_fill(mask, 0.0)
        else:
            attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, -1, self.h * self.d_k)
        return self.linear_out(out)


class ConformerFeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.activation = nn.SiLU()
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.linear2(self.activation(self.linear1(x)))


class ConformerConvolution(nn.Module):
    def __init__(self, d_model, kernel_size):
        super().__init__()
        self.pad = ((kernel_size - 1) // 2, kernel_size // 2)
        self.pointwise_conv1 = nn.Conv1d(d_model, 2 * d_model, 1)
        self.depthwise_conv = nn.Conv1d(d_model, d_model, kernel_size, groups=d_model)
        self.batch_norm = nn.BatchNorm1d(d_model)
        self.activation = nn.SiLU()
        self.pointwise_conv2 = nn.Conv1d(d_model, d_model, 1)

    def forward(self, x, pad_mask=None):  # x: (B, T, D)
        x = nn.functional.linear(x.contiguous(), self.pointwise_conv1.weight.squeeze(-1), self.pointwise_conv1.bias)
        x = nn.functional.glu(x, dim=-1).transpose(1, 2)
        if pad_mask is not None:
            x = x.masked_fill(pad_mask.unsqueeze(1), 0.0)
        x = self.depthwise_conv(nn.functional.pad(x, self.pad))
        x = self.activation(self.batch_norm(x).transpose(1, 2))
        return nn.functional.linear(x.contiguous(), self.pointwise_conv2.weight.squeeze(-1), self.pointwise_conv2.bias)


class ConformerLayer(nn.Module):
    def __init__(self, d_model, d_ff, n_heads, conv_kernel_size):
        super().__init__()
        self.fc_factor = 0.5
        self.norm_feed_forward1 = nn.LayerNorm(d_model)
        self.feed_forward1 = ConformerFeedForward(d_model, d_ff)
        self.norm_conv = nn.LayerNorm(d_model)
        self.conv = ConformerConvolution(d_model, conv_kernel_size)
        self.norm_self_att = nn.LayerNorm(d_model)
        self.self_attn = RelPositionMultiHeadAttention(n_heads, d_model)
        self.norm_feed_forward2 = nn.LayerNorm(d_model)
        self.feed_forward2 = ConformerFeedForward(d_model, d_ff)
        self.norm_out = nn.LayerNorm(d_model)

    def forward(self, x, att_mask, pos_emb, pad_mask):
        residual = x + self.feed_forward1(self.norm_feed_forward1(x)) * self.fc_factor
        residual = residual + self.self_attn(self.norm_self_att(residual), att_mask, pos_emb)
        residual = residual + self.conv(self.norm_conv(residual), pad_mask=pad_mask)
        residual = residual + self.feed_forward2(self.norm_feed_forward2(residual)) * self.fc_factor
        return self.norm_out(residual)


class ConformerEncoder(nn.Module):
    """Constructor takes the ``encoder:`` section of a NeMo model_config.yaml (minus ``_target_``)."""

    SUPPORTED = dict(self_attention_model="rel_pos", subsampling="dw_striding", att_context_style="regular",
                     conv_norm_type="batch_norm", untie_biases=True, causal_downsampling=False,
                     reduction=None, global_tokens=0, use_bias=True, feat_out=-1, conv_context_size=None)

    def __init__(self, feat_in, n_layers, d_model, subsampling_factor=4, subsampling_conv_channels=-1,
                 ff_expansion_factor=4, n_heads=4, att_context_size=None, xscaling=True,
                 pos_emb_max_len=5000, conv_kernel_size=31, **other):
        super().__init__()
        for k, want in self.SUPPORTED.items():
            if k in other and other[k] != want:
                raise ValueError(f"vendored ConformerEncoder supports {k}={want!r} only, got {other[k]!r}")
        if att_context_size not in (None, [-1, -1], (-1, -1)):
            raise ValueError(f"vendored ConformerEncoder supports full context only, got {att_context_size}")
        self._feat_in, self.d_model = feat_in, d_model
        self.pre_encode = ConvSubsampling(subsampling_factor, feat_in, d_model,
                                          d_model if subsampling_conv_channels == -1 else subsampling_conv_channels)
        self.pos_enc = RelPositionalEncoding(d_model, pos_emb_max_len, math.sqrt(d_model) if xscaling else None)
        self.max_audio_length = pos_emb_max_len
        self.layers = nn.ModuleList(ConformerLayer(d_model, d_model * ff_expansion_factor, n_heads, conv_kernel_size)
                                    for _ in range(n_layers))

    def forward(self, audio_signal, length):
        """audio_signal: (B, feat_in, T) features; length: (B,) valid frames.
        Returns (B, d_model, T') and (B,) valid output frames."""
        if audio_signal.size(2) > self.max_audio_length:
            self.max_audio_length = audio_signal.size(2)
            self.pos_enc.extend_pe(self.max_audio_length, audio_signal.device, self.pos_enc.pe.dtype)
        x, length = self.pre_encode(audio_signal.transpose(1, 2), length)
        length = length.to(torch.int64)
        x, pos_emb = self.pos_enc(x)
        T = x.size(1)
        valid = torch.arange(T, device=x.device).expand(length.size(0), -1) < length.unsqueeze(-1)  # (B, T)
        att_mask = ~torch.logical_and(valid.unsqueeze(1), valid.unsqueeze(2))  # (B, T, T), True = masked
        pad_mask = ~valid
        for layer in self.layers:
            x = layer(x, att_mask, pos_emb, pad_mask)
        return x.transpose(1, 2), length


def load_from_nemo(nemo_path, device="cpu", dtype=torch.float32):
    """Encoder + CTC head (Conv1d to the CTC classes) from a NeMo hybrid RNNT/CTC checkpoint (.nemo tar).
    Only ``encoder.*`` and ``ctc_decoder.*`` weights are read. Returns (encoder, ctc_head, config dict)."""
    import tarfile

    import yaml

    with tarfile.open(nemo_path) as tar:
        names = {n.lstrip("./"): n for n in tar.getnames()}
        cfg = yaml.safe_load(tar.extractfile(names["model_config.yaml"]))
        sd = torch.load(tar.extractfile(names["model_weights.ckpt"]), map_location="cpu", weights_only=True)
    ecfg = {k: v for k, v in cfg["encoder"].items() if k != "_target_"}
    enc = ConformerEncoder(**ecfg)
    enc.load_state_dict({k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}, strict=True)
    w = sd["ctc_decoder.decoder_layers.0.weight"]
    head = nn.Conv1d(w.shape[1], w.shape[0], 1)
    head.load_state_dict({"weight": w, "bias": sd["ctc_decoder.decoder_layers.0.bias"]}, strict=True)
    del sd
    enc, head = enc.to(device=device, dtype=dtype).eval(), head.to(device=device, dtype=dtype).eval()
    return enc, head, cfg
