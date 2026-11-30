"""Locate separate instances using a YOLOE visual prompt."""

from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18
from ultralytics import YOLOE


weights = Path(__file__).with_name(".model-cache") / "yoloe-26s-seg.pt"
weights_lock = Lock()


class ShoeMatcher:
    def __init__(self, reference_frame, reference_box, threshold):
        # Each request owns its model because the visual prompt changes its state.
        with weights_lock:
            weights.parent.mkdir(exist_ok=True)
            self.model = YOLOE(str(weights))
        self.reference = reference_frame
        left, top, right, bottom = reference_box
        self.reference_crop = reference_frame[top:bottom, left:right].copy()
        # Keep neighboring shoes and background at the edges out of the prompt.
        inset_x = round((right - left) * 0.09)
        inset_top = round((bottom - top) * 0.04)
        prompt_box = (left + inset_x, top + inset_top, right - inset_x, bottom)
        self.prompt = {
            "bboxes": np.array([prompt_box], dtype=np.float32),
            "cls": np.array([0], dtype=np.int64),
        }
        self.threshold = threshold

    def find(self, frame):
        options = {"conf": self.threshold, "imgsz": 1152, "device": "cpu", "verbose": False}
        if self.reference is not None:
            options.update(refer_image=self.reference, visual_prompts=self.prompt)
        result = self.model.predict(frame, **options)[0]
        self.reference = None

        height, width = frame.shape[:2]
        matches = []
        for bounds, score in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist()):
            left = max(0, int(np.floor(bounds[0])))
            top = max(0, int(np.floor(bounds[1])))
            right = min(width, int(np.ceil(bounds[2])))
            bottom = min(height, int(np.ceil(bounds[3])))
            if right > left and bottom > top:
                matches.append(([left, top, right - left, bottom - top], score))
        return matches


def merge_matches(predictions):
    """Keep one result per instance and discard contained fragments."""
    def area(box):
        return box[2] * box[3]

    def overlap(a, b):
        w = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
        h = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
        return w * h

    kept = []
    for box, score in sorted(predictions, key=lambda item: area(item[0]), reverse=True):
        size = area(box)
        for index, (larger, best_score) in enumerate(kept):
            intersection = overlap(box, larger)
            if intersection < 0.80 * size and intersection < 0.65 * (area(larger) + size - intersection):
                continue
            if size >= 0.70 * area(larger):
                kept[index] = (larger, max(score, best_score))
            break
        else:
            kept.append((box, score))
    return sorted(kept, key=lambda item: item[1], reverse=True)


@lru_cache(maxsize=1)
def side_encoder():
    weights = ResNet18_Weights.DEFAULT
    network = resnet18(weights=weights).eval()
    return torch.nn.Sequential(*list(network.children())[:-2]), weights.transforms(crop_size=224, resize_size=224)


class SideClassifier:
    def __init__(self, references):
        with weights_lock:
            self.model, self.transform = side_encoder()
        self.sides = list(references)
        self.examples = self.features(list(references.values()))

    def features(self, crops):
        return self.extract_features(self.model, self.transform, crops)

    @staticmethod
    @torch.inference_mode()
    def extract_features(model, transform, crops):
        images = torch.stack([
            transform(Image.fromarray(crop[:, :, ::-1])) for crop in crops
        ])
        features = F.adaptive_avg_pool2d(model(images), (4, 4)).flatten(1)
        return F.normalize(features)

    def classify(self, frame, boxes):
        if not boxes:
            return []
        crops = [frame[y:y + h, x:x + w] for x, y, w, h in boxes]
        scores = (self.features(crops) @ self.examples.T).tolist()
        labels = []
        for left, right in scores:
            if abs(left - right) < 0.035:
                labels.append("unknown")
            else:
                labels.append(self.sides[0 if left > right else 1])
        return labels
