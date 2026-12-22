"""Vendored NeMo Conformer encoder (indic_ts.vendor.nemo_conformer).

CPU tests with a small random encoder: padding is ignored (an item's output does not depend
on what else is in the batch), lengths follow NeMo's formula, unsupported configs are refused.
The opt-in model test checks that the NeMo backend (fp32) gives the same CTC output as the
ONNX backend on real clips (RUN_MODEL_TESTS=1, needs GPU and weights)."""

import os
from pathlib import Path

import numpy as np
import pytest
import torch

from indic_ts.vendor.nemo_conformer import ConformerEncoder, calc_length

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples"


def small_encoder():
    torch.manual_seed(0)
    enc = ConformerEncoder(feat_in=80, n_layers=2, d_model=64, subsampling_factor=8,
                           subsampling_conv_channels=16, n_heads=4, conv_kernel_size=9,
                           self_attention_model="rel_pos", subsampling="dw_striding",
                           att_context_size=[-1, -1], dropout=0.1)
    for m in enc.modules():  # non-trivial batch-norm statistics
        if isinstance(m, torch.nn.BatchNorm1d):
            m.running_mean.uniform_(-0.5, 0.5)
            m.running_var.uniform_(0.5, 2.0)
    return enc.eval()


def test_lengths_follow_nemo_formula():
    enc = small_encoder()
    for n in (1, 7, 8, 9, 100, 333):
        x = torch.randn(1, 80, n)
        with torch.inference_mode():
            out, length = enc(x, torch.tensor([n]))
        want = int(calc_length(torch.tensor([float(n)]), 2, 3, 2, False, 3)[0])
        assert int(length[0]) == want == out.shape[2], n


def test_padding_is_ignored():
    enc = small_encoder()
    a, b = torch.randn(1, 80, 160), torch.randn(1, 80, 97)
    batch = torch.zeros(2, 80, 160)
    batch[0], batch[1, :, :97] = a[0], b[0]
    batch[1, :, 97:] = 5.0  # garbage in the padding must not leak into item 1
    with torch.inference_mode():
        oa, la = enc(a, torch.tensor([160]))
        ob, lb = enc(b, torch.tensor([97]))
        ox, lx = enc(batch, torch.tensor([160, 97]))
    assert lx.tolist() == [int(la[0]), int(lb[0])]
    torch.testing.assert_close(ox[0, :, : la[0]], oa[0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ox[1, :, : lb[0]], ob[0], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("bad", [dict(self_attention_model="abs_pos"), dict(subsampling="striding"),
                                 dict(att_context_size=[70, 13]), dict(conv_norm_type="layer_norm")])
def test_unsupported_config_refused(bad):
    kw = dict(feat_in=80, n_layers=1, d_model=64, subsampling_factor=8, n_heads=4)
    with pytest.raises(ValueError):
        ConformerEncoder(**kw, **bad)


@pytest.mark.skipif(os.environ.get("RUN_MODEL_TESTS") != "1" or not (SAMPLES / "hi_ivr_00.wav").exists(),
                    reason="set RUN_MODEL_TESTS=1 (needs GPU, model weights and data/samples)")
def test_nemo_backend_matches_onnx():
    import soundfile as sf

    from indic_ts.ctc_model import IndicConformerCTC

    nemo = IndicConformerCTC(backend="nemo", dtype="fp32", warmup=False)
    onnx = IndicConformerCTC(backend="onnx", warmup=False)
    for stem, lang in [("hi_ivr_00", "hi"), ("ta_ivr_01", "ta"), ("ur_ivr_02", "ur"), ("ml_ivr_03", "ml")]:
        wav, _ = sf.read(SAMPLES / f"{stem}.wav", dtype="float32")
        a, b = nemo.log_probs(wav, lang), onnx.log_probs(wav, lang)
        assert a.log_probs.shape == b.log_probs.shape
        assert nemo.greedy_decode(a) == onnx.greedy_decode(b), stem
        agree = (a.log_probs.argmax(-1) == b.log_probs.argmax(-1)).mean()
        assert agree > 0.995, (stem, agree)
