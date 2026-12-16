"""ms-swift plugin: Qwen3.5 with a spectrum encoder in place of the vision tower (spectrum -> SMILES).

Follows the GridVision design of arc26 (train/hybrid3/model.py): spectra ride the native Qwen multimodal path.

    <spec>{"p": precursor_mz, "pk": [[mz, intensity], ...]}</spec>
       -> template: <|vision_start|> + n_peaks * <|image_pad|> + <|vision_end|>
       -> template: peaks encoded as `pixel_values` (n_peaks, 8) + `image_grid_thw` row [1, 1, n_peaks]
       -> HF Qwen3_5Model.forward calls self.visual(pixel_values, grid_thw) and scatters one embedding per peak

HF casts pixel_values to the visual dtype (bf16), which is exact only for integers <= 256, so every value is
sent as bytes: m/z * 1e4 and precursor m/z * 1e4 as three bytes each, intensity as one byte. PeakEncoder
rebuilds them in fp32, turns m/z and the neutral loss (precursor - m/z) into multi-scale Fourier features,
adds intensity features and projects to the LLM hidden size with an MLP (trained from scratch).

Load with:
  --external_plugins ms2smiles/model_spec.py --model_type casmi/Qwen3.5-0.8B --template casmi_spec
  --model Qwen/Qwen3.5-0.8B
"""
from __future__ import annotations

import os
import re
from typing import Any

import torch
from torch import nn

from swift.model import Model, ModelGroup, ModelMeta, register_model
from swift.model.model_arch import ModelArch
from swift.model.models.qwen import Qwen3_5Loader, _patch_qwen3_5_linear_attention_sequence_parallel
from swift.model.register import ModelLoader
from swift.template import register_template
from swift.template.templates.qwen import QwenTemplateMeta, Qwen3_5Template
from swift.utils import get_logger

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spec_encoder import SpectrumVisual, spectrum_rows, load_encoder_weights  # noqa: E402

logger = get_logger()
IMAGE_TOKEN_ID = 248056   # <|image_pad|> of the full Qwen3.5 vocabulary; small-vocabulary models (small_vocab.py) differ
SPEC_BLOCK_RE = re.compile(r'<spec>(.*?)</spec>', re.DOTALL)
TEMPLATE_TYPE = 'casmi_spec'
class SpecTemplate(Qwen3_5Template):
    @property
    def image_token_id(self):   # looked up in the model's own tokenizer, so full and small vocabularies both work
        if not hasattr(self, '_image_token_id'):
            self._image_token_id = self.tokenizer.convert_tokens_to_ids('<|image_pad|>')
        return self._image_token_id

    def _swift_prepare_inputs(self, inputs) -> None:
        super()._swift_prepare_inputs(inputs)
        spectra: list[torch.Tensor] = []
        is_vllm = self.mode == 'vllm'   # GRPO rollout: one <|image_pad|> per spectrum, casmi_vllm's processor expands it

        def _replace(match):
            rows = spectrum_rows(match.group(1).strip())
            if rows is None:
                return ''
            spectra.append(rows)
            return '<|vision_start|>' + '<|image_pad|>' * (1 if is_vllm else rows.shape[0]) + '<|vision_end|>'

        for message in inputs.messages:
            c = message.get('content')
            if isinstance(c, str) and '<spec>' in c:
                message['content'] = SPEC_BLOCK_RE.sub(_replace, c)
            elif isinstance(c, list):
                message['content'] = [SPEC_BLOCK_RE.sub(_replace, x) if isinstance(x, str) and '<spec>' in x else x
                                      for x in c]
        if spectra and is_vllm:   # the request dict of casmi_vllm.spectra_request
            inputs.images.append({'pixel_values': torch.cat(spectra, dim=0),
                                  'image_grid_thw': torch.tensor([[1, 1, s.shape[0]] for s in spectra], dtype=torch.long)})
        elif spectra:
            inputs.extra_kwargs['_spectra'] = spectra

    def _encode(self, inputs) -> dict[str, Any]:
        encoded = super()._encode(inputs)
        spectra = inputs.extra_kwargs.pop('_spectra', None)
        if not spectra:
            return encoded
        encoded['pixel_values'] = torch.cat(spectra, dim=0)
        encoded['image_grid_thw'] = torch.tensor([[1, 1, s.shape[0]] for s in spectra], dtype=torch.long)
        n_img = sum(1 for t in (encoded.get('input_ids') or []) if t == self.image_token_id)
        if n_img != encoded['pixel_values'].shape[0]:
            raise ValueError(f'[CASMI] {n_img} image tokens but {encoded["pixel_values"].shape[0]} peak rows')
        return encoded

    def _post_encode(self, model, inputs: dict[str, Any]) -> dict[str, Any]:
        return inputs


register_template(QwenTemplateMeta(TEMPLATE_TYPE, template_cls=SpecTemplate, default_system=None,
                                   thinking_prefix='<think>\n', non_thinking_prefix='<think>\n\n</think>\n\n',
                                   agent_template='qwen3_5', is_thinking=True))


def _restore_encoder(model_dir: str, visual: SpectrumVisual) -> None:
    import spec_encoder as SE
    if SE.DREAMS:   # (11-13) DreaMS encoder: a checkpoint trained with it holds backbone.* + proj.*; otherwise start from the SSL weights
        import glob as _g
        from safetensors import safe_open as _so
        has = any('visual.encoder.backbone.' in k for p in _g.glob(os.path.join(model_dir, '*.safetensors')) for k in _so(p, framework='pt').keys())
        if not has:
            import dreams_model as DM
            DM.load_ssl_state(visual.encoder.backbone, SE.DREAMS_CKPT)
            logger.info('[CASMI] DreaMS encoder: SSL weights loaded, projection from scratch (old PeakEncoder tensors in the checkpoint ignored)')
            return
    n = load_encoder_weights(visual, model_dir)
    logger.info(f'[CASMI] restored {n} encoder tensors' if n else
                '[CASMI] no encoder weights in checkpoint: SpectrumVisual starts from scratch')


class Qwen3_5SpecLoader(Qwen3_5Loader):
    def get_model(self, model_dir, config, processor, model_kwargs):
        from transformers import Qwen3_5ForConditionalGeneration
        self.auto_model_cls = self.auto_model_cls or Qwen3_5ForConditionalGeneration
        _patch_qwen3_5_linear_attention_sequence_parallel()
        model = ModelLoader.get_model(self, model_dir, config, processor, model_kwargs)
        vc = getattr(model.config, 'vision_config', None)
        if vc is not None and hasattr(vc, 'spatial_merge_size'):
            vc.spatial_merge_size = 1
        ip = getattr(processor, 'image_processor', None)
        if ip is not None and hasattr(ip, 'merge_size'):
            ip.merge_size = 1
        inner = model.model if hasattr(model, 'model') and hasattr(model.model, 'visual') else model
        tc = getattr(model.config, 'text_config', model.config)
        visual = SpectrumVisual(int(tc.hidden_size)).to(device=inner.device, dtype=next(inner.parameters()).dtype)
        inner.visual = visual
        _restore_encoder(model_dir, visual)
        lam = float(os.environ.get('CASMI_FP_LAMBDA', '0'))   # multi-task fingerprint head, fp_multitask.py
        if lam > 0:
            from fp_multitask import attach
            attach(model, processor.tokenizer if hasattr(processor, 'tokenizer') else processor, model_dir, lam, inner)
        return model


if float(os.environ.get('CASMI_FP_LAMBDA', '0')) > 0:   # --optimizer casmi_fp: its own learning rate for the fingerprint head
    from fp_multitask import register_optimizer
    register_optimizer()


for size in ('0.8B', '2B', '4B'):
    register_model(ModelMeta(
        f'casmi/Qwen3.5-{size}', [ModelGroup([Model(f'casmi/Qwen3.5-{size}', f'Qwen/Qwen3.5-{size}')], TEMPLATE_TYPE)],
        Qwen3_5SpecLoader, template=TEMPLATE_TYPE, model_arch=ModelArch.qwen2_vl,
        architectures=['Qwen3_5ForConditionalGeneration'],
        requires=['transformers>=5.0.0.dev'], tags=['vision']))


try:   # GRPO (swift rlhf --use_vllm, colocate): the rollout engine needs the CASMI architecture registered in-process
    import casmi_vllm
    casmi_vllm.register()
except ImportError:
    pass
