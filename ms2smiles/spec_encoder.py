"""Spectrum encoder for the spectrum -> SMILES model, independent of ms-swift (shared by the training plugin
model_spec.py and the standalone inference infer_e2e.py).

Every peak becomes one image token. HF casts pixel_values to the visual dtype (bf16 in training), which is exact
only for integers <= 256, so each value is sent as bytes: m/z * 1e4 and precursor m/z * 1e4 as three bytes each,
intensity as one byte. PeakEncoder rebuilds them in fp32, turns m/z and the neutral loss (precursor - m/z) into
multi-scale Fourier features, adds intensity features and projects to the LLM hidden size with an MLP.
"""
from __future__ import annotations

import json
import math

import torch
from torch import nn
from transformers.modeling_outputs import BaseModelOutputWithPooling

ROW_WIDTH = 8          # mz bytes (3), precursor bytes (3), intensity byte (1), spare (1)
MZ_SCALE = 1e4         # 3 bytes -> m/z up to 1677.7215
MAX_PEAKS_PER_SPECTRUM = 64
# (11-13, user "按 B": DreaMS as the spectrum encoder) CASMI_ENCODER=dreams: every spectrum gets a precursor row before its peaks
# (65 rows / tokens for 64 peaks), DreamsEncoder replaces PeakEncoder. Unset: byte-identical to the old behaviour.
import os as _os
DREAMS = _os.environ.get('CASMI_ENCODER', '') == 'dreams'
DREAMS_SQUARE = _os.environ.get('CASMI_DREAMS_SQUARE', '1') == '1'   # prompt intensities are sqrt(I) (12-layer data) -> square back
DREAMS_CKPT = _os.environ.get('CASMI_DREAMS_CKPT', '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/external/dreams/ssl_model.ckpt')


def _to_bytes3(v: float) -> list[int]:
    x = max(0, min(int(round(v * MZ_SCALE)), 256 ** 3 - 1))
    return [x // 65536, (x // 256) % 256, x % 256]


def spectrum_rows(payload: str) -> torch.Tensor | None:
    """`{"p": .., "pk": [[mz, int], ...]}` -> (n_peaks, ROW_WIDTH) float tensor of byte values."""
    try:
        obj = json.loads(payload)
        prec, peaks = float(obj['p']), obj['pk'][:MAX_PEAKS_PER_SPECTRUM]
    except Exception:
        return None
    if not peaks:
        return None
    pb = _to_bytes3(prec)
    rows = [_to_bytes3(float(mz)) + pb + [max(0, min(255, int(round(float(it) * 255)))), 0] for mz, it in peaks]
    if DREAMS:   # (11-13) DreaMS encoder: one precursor row first (spare byte = 1), its output token is the spectrum summary
        rows = [pb + pb + [255, 1]] + rows
    return torch.tensor(rows, dtype=torch.float32)


class PeakEncoder(nn.Module):
    """Per-peak embedding: Fourier features of m/z and neutral loss + intensity features -> MLP -> hidden."""

    def __init__(self, hidden_size: int, n_freq: int = 32, width: int = 512):
        super().__init__()
        # fp32 explicitly: vLLM builds the model under a half-precision default dtype
        lam = torch.logspace(math.log10(0.002), math.log10(2000.0), n_freq, dtype=torch.float32, device='cpu')
        # Training cast the module, buffers included, to bf16, so the model learned these frequencies rounded to
        # bf16. Phases reach ~1e6 rad, so any other rounding (fp16 on Kaggle) scrambles the high-frequency features
        # (fold-0 truth logprob -0.86 vs -0.64 per token). A plain attribute keeps exactly the trained values
        # whatever dtype the module is cast to.
        self._freq = (2 * math.pi / lam).to(torch.bfloat16).float()
        in_dim = 4 * n_freq + 5
        self.mlp = nn.Sequential(nn.Linear(in_dim, width), nn.GELU(), nn.Linear(width, width), nn.GELU(),
                                 nn.Linear(width, hidden_size))

    def forward(self, rows: torch.Tensor) -> torch.Tensor:
        r = rows.float().round()
        mz = (r[:, 0] * 65536 + r[:, 1] * 256 + r[:, 2]) / MZ_SCALE
        prec = (r[:, 3] * 65536 + r[:, 4] * 256 + r[:, 5]) / MZ_SCALE
        it = r[:, 6] / 255.0
        nl = (prec - mz).clamp(min=0)
        freq = self._freq.to(rows.device)
        a = mz[:, None] * freq
        b = nl[:, None] * freq
        feats = torch.cat([torch.sin(a), torch.cos(a), torch.sin(b), torch.cos(b),
                           it.sqrt()[:, None], torch.log(it + 1e-3)[:, None] / 7.0, (mz / 1000.0)[:, None],
                           (nl / 1000.0)[:, None], ((prec - mz).abs() < 0.02).float()[:, None]], dim=1)
        w = self.mlp[0].weight
        return self.mlp(feats.to(w.dtype))


class DreamsEncoder(nn.Module):
    """(11-13) DreaMS backbone (Bushuiev et al. 2025, MIT/CC-BY-4.0; dreams_model.py port) + Linear(1024 -> hidden).
    rows: (total_rows, ROW_WIDTH) for consecutive spectra, each = 1 precursor row (spare byte 1) + its peak rows.
    Each spectrum -> DreaMS input [(prec m/z, 1.1), (m/z, I / max I) ...]; the n+1 output tokens map back 1:1 to the rows."""

    def __init__(self, hidden_size: int, load_ssl: bool = False):
        super().__init__()
        import dreams_model as DM
        self.backbone = DM.DreaMSBackbone(DM.BackboneCfg())
        if load_ssl:
            DM.load_ssl_state(self.backbone, DREAMS_CKPT)
        self.proj = nn.Linear(1024, hidden_size)

    def forward(self, rows: torch.Tensor) -> torch.Tensor:
        r = rows.float().round()
        mz = (r[:, 0] * 65536 + r[:, 1] * 256 + r[:, 2]) / MZ_SCALE
        it = r[:, 6] / 255.0
        is_p = r[:, 7] == 1
        starts = torch.nonzero(is_p).flatten()
        if len(starts) == 0 or int(starts[0]) != 0:
            raise ValueError('[CASMI] DreamsEncoder: rows must start with a precursor row (CASMI_ENCODER=dreams in the data pipeline?)')
        ends = torch.cat([starts[1:], torch.tensor([len(r)], device=r.device)])
        lens = (ends - starts).tolist(); B = len(lens)
        # fixed length = MAX_PEAKS_PER_SPECTRUM + 1 (as DreaMS pre-training pads every spectrum to n + 1): in the original padding semantics real
        # tokens attend to pad tokens, so a batch-dependent length would make a spectrum's tokens depend on its batch neighbours
        L = max(MAX_PEAKS_PER_SPECTRUM + 1, max(lens))
        spec = torch.zeros(B, L, 2, dtype=torch.float32, device=r.device)
        idx_b = torch.repeat_interleave(torch.arange(B, device=r.device), torch.tensor(lens, device=r.device))
        idx_t = torch.arange(len(r), device=r.device) - starts[idx_b]
        inten = it ** 2 if DREAMS_SQUARE else it
        # relative intensity per spectrum (base peak = 1) for the peaks; precursor token intensity 1.1 (DreaMS convention)
        pk = ~is_p
        mx = torch.zeros(B, device=r.device).scatter_reduce(0, idx_b[pk], inten[pk], reduce='amax', include_self=True).clamp(min=1e-12)
        val = torch.where(is_p, torch.full_like(inten, 1.1), inten / mx[idx_b])
        spec[idx_b, idx_t, 0] = mz
        spec[idx_b, idx_t, 1] = val
        x = self.backbone(spec)                                   # (B, L, 1024), float32 residual stream
        out = x[idx_b, idx_t]                                     # back to row order
        w = self.proj.weight
        return self.proj(out.to(w.dtype))


class SpectrumVisual(nn.Module):
    """Drop-in `model.visual`: pixel_values (total_peaks, ROW_WIDTH) -> one embedding per peak."""

    spatial_merge_size = 1

    def __init__(self, hidden_size: int, load_ssl: bool = False):
        super().__init__()
        self.hidden_size = hidden_size
        self.encoder = DreamsEncoder(hidden_size, load_ssl=load_ssl) if DREAMS else PeakEncoder(hidden_size)
        self.out_dtype = None   # (11-28) set by dreams_fp32: DreaMS runs in fp32 inside a half-precision model, output cast to the model dtype (as casmi_vllm)

    def dreams_fp32(self, model_dtype):
        """(11-28 user: HF log P for the DreaMS models on T4 fp16) keep the DreaMS encoder in fp32 (fp16 fails in the Fourier layer: _hi(x) @ b);
        call BEFORE load_encoder_weights so the checkpoint tensors are not rounded to half. No-op for PeakEncoder / fp32 models."""
        if DREAMS and model_dtype != torch.float32:
            self.encoder.float(); self.out_dtype = model_dtype
        return self

    @property
    def dtype(self) -> torch.dtype:
        return self.out_dtype or (self.encoder.proj if DREAMS else self.encoder.mlp[0]).weight.dtype

    @property
    def device(self) -> torch.device:
        return (self.encoder.proj if DREAMS else self.encoder.mlp[0]).weight.device

    def forward(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor, return_dict: bool = True,
                **kwargs) -> BaseModelOutputWithPooling:
        rows = pixel_values.reshape(-1, ROW_WIDTH).to(self.device)
        expected = int(grid_thw.prod(dim=-1).sum())
        if rows.shape[0] != expected:
            raise ValueError(f'[CASMI] {rows.shape[0]} peak rows but grid_thw expects {expected}')
        emb = self.encoder(rows)
        if self.out_dtype is not None: emb = emb.to(self.out_dtype)
        return BaseModelOutputWithPooling(last_hidden_state=emb, pooler_output=emb)


def load_encoder_weights(visual: SpectrumVisual, model_dir: str) -> int:
    """Load `*visual.encoder.*` tensors from the checkpoint's safetensors (HF drops them as unexpected keys)."""
    import glob
    import os
    from safetensors import safe_open
    sd = {}
    for p in sorted(glob.glob(os.path.join(model_dir, '*.safetensors'))):
        with safe_open(p, framework='pt') as f:  # read only the encoder tensors, not the whole checkpoint
            for k in f.keys():
                if 'visual.encoder.' in k:
                    sd['encoder.' + k.split('visual.encoder.')[-1]] = f.get_tensor(k)
    if sd:
        visual.load_state_dict(sd, strict=False)
    return len(sd)
