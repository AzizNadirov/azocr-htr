"""Line recognizers. Each is a callable: list[PIL.Image] -> list[str]."""

import math

import numpy as np
from PIL import Image


class PPOCR:
    """PP-OCR CTC recognizer, run through ONNX on the CPU."""

    HEIGHT, MIN_WIDTH, MAX_WIDTH = 48, 320, 3200

    def __init__(self, repo: str, threads: int = 8):
        import onnxruntime as ort
        import yaml
        from huggingface_hub import hf_hub_download

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            hf_hub_download(repo, "inference.onnx"), opts, providers=["CPUExecutionProvider"]
        )
        with open(hf_hub_download(repo, "inference.yml"), encoding="utf-8") as f:
            chars = yaml.safe_load(f)["PostProcess"]["character_dict"]
        self.charset = ["", *map(str, chars), " "]  # index 0 is the CTC blank
        classes = self.session.get_outputs()[0].shape[-1]
        if isinstance(classes, int) and classes != len(self.charset):
            raise ValueError(f"{repo}: {classes} classes, {len(self.charset)} characters")

    def _prepare(self, image: Image.Image) -> np.ndarray:
        width = math.ceil(self.HEIGHT * image.width / image.height)
        width = max(1, min(width, self.MAX_WIDTH))
        rgb = np.asarray(image.resize((width, self.HEIGHT), Image.Resampling.BILINEAR))
        x = rgb[:, :, ::-1].astype(np.float32).transpose(2, 0, 1) / 127.5 - 1  # BGR
        out = np.zeros((3, self.HEIGHT, max(width, self.MIN_WIDTH)), np.float32)
        out[:, :, :width] = x
        return out

    def confidence(self, image: Image.Image) -> float:
        """Mean probability of the emitted characters, 0 when nothing is read."""
        name = self.session.get_inputs()[0].name
        probs = self.session.run(None, {name: self._prepare(image)[None]})[0][0]
        best = probs.max(-1)[probs.argmax(-1) != 0]
        return float(best.mean()) if best.size else 0.0

    def __call__(self, images: list[Image.Image]) -> list[str]:
        name = self.session.get_inputs()[0].name
        texts = []
        for image in images:  # one at a time, so padding never changes a result
            ids = self.session.run(None, {name: self._prepare(image)[None]})[0][0].argmax(-1)
            keep = (ids != 0) & np.insert(ids[1:] != ids[:-1], 0, True)
            texts.append("".join(self.charset[i] for i in ids[keep]))
        return texts


class PaddleOCRVL:
    def __init__(self, repo: str, batch_size: int = 8):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch, self.batch_size = torch, batch_size
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        self.model = AutoModelForImageTextToText.from_pretrained(repo, dtype=dtype)
        self.model = self.model.to(device).eval()
        self.processor = AutoProcessor.from_pretrained(repo)
        self.processor.tokenizer.padding_side = "left"

    def _batch(self, images: list[Image.Image]) -> list[str]:
        chats = [
            [
                {
                    "role": "user",
                    "content": [{"type": "image", "image": im}, {"type": "text", "text": "OCR:"}],
                }
            ]
            for im in images
        ]
        inputs = self.processor.apply_chat_template(
            chats,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={"padding": True},
        ).to(self.model.device)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=200, do_sample=False)
        return self.processor.batch_decode(
            out[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )

    def __call__(self, images: list[Image.Image]) -> list[str]:
        # Group similar shapes to limit padding, then restore the order.
        order = sorted(range(len(images)), key=lambda i: images[i].width * images[i].height)
        texts = [""] * len(images)
        for k in range(0, len(order), self.batch_size):
            idx = order[k : k + self.batch_size]
            for i, t in zip(idx, self._batch([images[i] for i in idx]), strict=True):
                texts[i] = t
        return texts


MODELS = {
    "ppocrv6-small": lambda: PPOCR("PaddlePaddle/PP-OCRv6_small_rec_onnx"),
    "ppocrv6-medium": lambda: PPOCR("PaddlePaddle/PP-OCRv6_medium_rec_onnx"),
    "paddleocr-vl-1.6": lambda: PaddleOCRVL("PaddlePaddle/PaddleOCR-VL-1.6"),
    "paddleocr-vl-1.8": lambda: PaddleOCRVL("PaddlePaddle/PaddleOCR-VL-1.8"),
}
