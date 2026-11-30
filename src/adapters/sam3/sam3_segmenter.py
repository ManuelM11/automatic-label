"""Segmenter adapter: SAM3 through Hugging Face transformers (text phrases -> masks)."""

from __future__ import annotations

from PIL import Image

from src.domain.detection import Detection
from src.domain.errors import AppError
from src.ports.segmenter import Segmenter


class Sam3Segmenter(Segmenter):
    def __init__(self, model_id: str, device: str, confidence: float, mask_threshold: float,
                 prompts: dict[str, list[str]]) -> None:
        self._model_id = model_id
        self._requested_device = device
        self._confidence = confidence
        self._mask_threshold = mask_threshold
        self._prompts = prompts  # dataset class -> phrases; the results of all are joined
        self._model = None
        self._processor = None
        self._device = "cpu"

    @property
    def classes(self) -> list[str]:
        return list(self._prompts)

    @property
    def passes_per_image(self) -> int:
        return sum(len(phrases) for phrases in self._prompts.values())

    def load(self) -> None:
        import torch
        from transformers import Sam3Model, Sam3Processor

        self._device = self._resolveDevice(torch.cuda.is_available())
        print(f"Loading {self._model_id} on {self._device}...")
        try:
            self._processor = Sam3Processor.from_pretrained(self._model_id)
            model = Sam3Model.from_pretrained(self._model_id)
        except OSError as error:
            raise AppError(
                f"could not load {self._model_id}: {error}\nThe model is gated: request access "
                "on its Hugging Face page and set HF_TOKEN in .env (or run "
                "`uv run hf auth login`).") from error
        self._model = model.to(self._device).eval()

    def _resolveDevice(self, cuda_available: bool) -> str:
        if self._requested_device == "auto":
            return "cuda" if cuda_available else "cpu"
        if self._requested_device == "cuda" and not cuda_available:
            raise AppError("device is `cuda` but torch sees no GPU; use `auto` or `cpu`")
        return self._requested_device

    def segment(self, image: Image.Image) -> list[Detection]:
        """Runs every phrase of every class; the image is encoded only once."""
        import torch

        if self._model is None:
            self.load()
        image_inputs = self._processor(images=image, return_tensors="pt").to(self._device)
        target_sizes = image_inputs["original_sizes"].tolist()
        detections: list[Detection] = []
        with torch.inference_mode():
            vision_embeds = self._model.get_vision_features(
                pixel_values=image_inputs["pixel_values"])
            for class_name, phrases in self._prompts.items():
                for phrase in phrases:
                    text_inputs = self._processor(text=phrase, return_tensors="pt")
                    outputs = self._model(vision_embeds=vision_embeds,
                                          **text_inputs.to(self._device))
                    result = self._processor.post_process_instance_segmentation(
                        outputs, threshold=self._confidence,
                        mask_threshold=self._mask_threshold, target_sizes=target_sizes)[0]
                    masks = result["masks"].cpu().numpy().astype(bool)
                    for mask, score in zip(masks, result["scores"].cpu().numpy()):
                        detection = Detection.fromFullMask(class_name, float(score), mask)
                        if detection is not None:
                            detections.append(detection)
        return detections
