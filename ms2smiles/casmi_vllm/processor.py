"""vLLM multimodal processor for spectra: the request carries `{'pixel_values', 'image_grid_thw'}` directly (passthrough
via DictEmbeddingItems, no HF image processor); each spectrum's single `<|image_pad|>` is expanded to one token per
peak (grid_thw = [1, 1, peaks], so prod = peaks = rows of pixel_values)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from transformers import BatchFeature
from vllm.model_executor.models.qwen3_5 import Qwen3_5ProcessingInfo
from vllm.model_executor.models.qwen3_vl import Qwen3VLMultiModalProcessor
from vllm.multimodal.inputs import MultiModalFieldConfig
from vllm.multimodal.parse import DictEmbeddingItems, ModalityDataItems, MultiModalDataItems, MultiModalDataParser
from vllm.multimodal.processing import BaseDummyInputsBuilder, PromptReplacement, PromptUpdate

from spec_encoder import MAX_PEAKS_PER_SPECTRUM, ROW_WIDTH, DREAMS

IMAGE_TOKEN = '<|image_pad|>'
REQUIRED = {'pixel_values', 'image_grid_thw'}


def _fields(hf_inputs: Mapping[str, torch.Tensor]):
    thw = hf_inputs.get('image_grid_thw', torch.empty((0, 3)))
    return dict(pixel_values=MultiModalFieldConfig.flat_from_sizes('image', thw.prod(-1)),
                image_grid_thw=MultiModalFieldConfig.batched('image', keep_on_cpu=True))


class SpecDataParser(MultiModalDataParser):
    def _parse_image_data(self, data: dict[str, torch.Tensor] | Any) -> ModalityDataItems[Any, Any] | None:
        if isinstance(data, dict):
            return DictEmbeddingItems(data, modality='image', required_fields=REQUIRED, fields_factory=_fields)
        return super()._parse_image_data(data)


class SpecProcessingInfo(Qwen3_5ProcessingInfo):
    def get_data_parser(self):
        return SpecDataParser()

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {'image': None}


class SpecDummyInputsBuilder(BaseDummyInputsBuilder[SpecProcessingInfo]):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        return IMAGE_TOKEN * mm_counts.get('image', 0)

    def get_dummy_mm_data(self, seq_len: int, mm_counts: Mapping[str, int], mm_options: Mapping[str, Any] | None = None):
        n = mm_counts.get('image', 0)
        if not n:
            return {}
        k = MAX_PEAKS_PER_SPECTRUM + (1 if DREAMS else 0)   # (11-13) DreaMS: + 1 precursor row per spectrum
        rows = torch.zeros((n * k, ROW_WIDTH))
        rows[:, 0], rows[:, 3], rows[:, 6] = 10, 20, 255  # m/z ~655, precursor ~1311, full intensity
        if DREAMS:
            rows[::k, 0], rows[::k, 7] = 20, 1                # first row of each spectrum = precursor row
        thw = torch.tensor([[1, 1, k]] * n, dtype=torch.long)
        return {'image': {'pixel_values': rows, 'image_grid_thw': thw}}


class SpecMultiModalProcessor(Qwen3VLMultiModalProcessor):
    def _get_mm_fields_config(self, hf_inputs: BatchFeature, hf_processor_mm_kwargs: Mapping[str, object]):
        return _fields(hf_inputs)

    def _get_prompt_updates(self, mm_items: MultiModalDataItems, hf_processor_mm_kwargs: Mapping[str, Any],
                            out_mm_kwargs) -> Sequence[PromptUpdate]:
        image_token_id = self.info.get_hf_config().image_token_id

        def replacement(i: int):
            return [image_token_id] * int(out_mm_kwargs['image'][i]['image_grid_thw'].data.prod())

        return [PromptReplacement(modality='image', target=IMAGE_TOKEN, replacement=replacement)]
