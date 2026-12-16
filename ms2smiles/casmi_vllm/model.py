"""vLLM model class: Qwen3.5 (vLLM's Qwen3_5ForConditionalGeneration) with `visual` replaced by the peak encoder.

The inherited `_process_image_input` calls `self.visual(pixel_values, grid_thw=...)` and splits the result by
`grid_thw.prod(-1) // spatial_merge_size**2`; with spatial_merge_size 1 that is one embedding per peak, as in the HF
model. The checkpoint's `model.visual.encoder.*` tensors are routed into `visual.encoder.*` by the parent's weight
mapper; the unused Qwen vision-tower tensors are dropped.
"""
from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.model_executor.models.qwen3_5 import Qwen3_5ForConditionalGeneration
from vllm.multimodal import MULTIMODAL_REGISTRY

from spec_encoder import ROW_WIDTH, PeakEncoder, DreamsEncoder, DREAMS
from .processor import SpecDummyInputsBuilder, SpecMultiModalProcessor, SpecProcessingInfo


class VLLMSpectrumVisual(nn.Module):
    """SpectrumVisual returning a plain (total_peaks, hidden) tensor, as vLLM expects."""

    spatial_merge_size = 1

    def __init__(self, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.encoder = DreamsEncoder(hidden_size) if DREAMS else PeakEncoder(hidden_size)   # (11-13) CASMI_ENCODER=dreams
        self.out_dtype = None   # DreaMS runs in fp32 inside a half-precision model; output cast to the model dtype

    def _w(self):
        return (self.encoder.proj if DREAMS else self.encoder.mlp[0]).weight

    @property
    def dtype(self) -> torch.dtype:
        return self.out_dtype or self._w().dtype

    @property
    def device(self) -> torch.device:
        return self._w().device

    def forward(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor, **kwargs) -> torch.Tensor:
        rows = pixel_values.reshape(-1, ROW_WIDTH).to(self.device)
        expected = int(grid_thw.prod(dim=-1).sum())
        if rows.shape[0] != expected:
            raise ValueError(f'[CASMI] {rows.shape[0]} peak rows but grid_thw expects {expected}')
        out = self.encoder(rows)
        return out.to(self.out_dtype) if self.out_dtype is not None else out


@MULTIMODAL_REGISTRY.register_processor(SpecMultiModalProcessor, info=SpecProcessingInfo,
                                        dummy_inputs=SpecDummyInputsBuilder)
class CasmiSpecQwen3_5(Qwen3_5ForConditionalGeneration):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = 'model'):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        hf = vllm_config.model_config.hf_config
        if getattr(hf, 'vision_config', None) is not None:
            hf.vision_config.spatial_merge_size = 1
        hidden = int(hf.text_config.hidden_size) if getattr(hf, 'text_config', None) is not None else int(hf.hidden_size)
        dev = next(self.parameters()).device
        self.visual = VLLMSpectrumVisual(hidden).to(device=dev, dtype=vllm_config.model_config.dtype)
        if DREAMS:   # keep the DreaMS encoder in fp32 (Fourier phases / Graphormer bias overflow in fp16)
            self.visual.encoder.float(); self.visual.out_dtype = vllm_config.model_config.dtype

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        weights = [(k, v) for k, v in weights if not k.startswith('fp_head.') and ('visual.' not in k or 'visual.encoder.' in k)]  # fp_head: fp_multitask.py
        # the first load is the checkpoint and must carry the encoder; later calls are GRPO weight syncs, which send
        # parameter batches (and none of the encoder when it is frozen)
        if not getattr(self, '_casmi_loaded', False):
            assert any('visual.encoder.' in k for k, _ in weights), 'checkpoint has no visual.encoder.* tensors'
            self._casmi_loaded = True
        return super().load_weights(weights)
