"""vLLM support for the spectrum -> SMILES model (Qwen3.5 with SpectrumVisual as `model.visual`).

Modelled on arc26 train/hybrid3/arc_vllm. Call `register()` before constructing `LLM` in-process (with
VLLM_ENABLE_V1_MULTIPROCESSING=0 the engine runs in this process, so the registration is visible to it), and load the
checkpoint with `hf_overrides={'architectures': ['CasmiSpecQwen3_5']}`.
Requests: prompt text with one `<|vision_start|><|image_pad|><|vision_end|>` per spectrum and
`multi_modal_data={'image': {'pixel_values': (sum peaks, ROW_WIDTH), 'image_grid_thw': (n spectra, 3) = [1, 1, peaks]}}`
(see `spectra_request`).
"""
from __future__ import annotations

_REGISTERED = False


def register() -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    from vllm import ModelRegistry
    ModelRegistry.register_model('CasmiSpecQwen3_5', 'casmi_vllm.model:CasmiSpecQwen3_5')
    _REGISTERED = True


def spectra_request(text: str) -> dict:
    """build_data.py prompt text with <spec>{json}</spec> blocks -> vLLM request dict (blocks that do not parse are
    dropped, as in infer_e2e.build_inputs)."""
    import re
    import torch
    from spec_encoder import spectrum_rows

    rows = []

    def _replace(m):
        r = spectrum_rows(m.group(1).strip())
        if r is None:
            return ''
        rows.append(r)
        return '<|vision_start|><|image_pad|><|vision_end|>'

    prompt = re.sub(r'<spec>(.*?)</spec>', _replace, text, flags=re.DOTALL)
    req = {'prompt': prompt}
    if rows:
        req['multi_modal_data'] = {'image': {
            'pixel_values': torch.cat(rows),
            'image_grid_thw': torch.tensor([[1, 1, r.shape[0]] for r in rows], dtype=torch.long)}}
    return req
