"""Local storage and training for the shoe annotation workflow."""

import csv
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from uuid import uuid4

import cv2
import torch
from fastapi import HTTPException
from torch.nn import functional as F

from matching import SideClassifier, side_encoder, weights_lock


root = Path(__file__).resolve().parent
videos = root / "videos"
crops = root / "crops"
labels_lock = Lock()
sides = ("left", "right")


def write_json(path, data):
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(data, handle, ensure_ascii=False)
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def read_json(path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def video_record(video_id):
    folder = videos / video_id.hex
    record = read_json(folder / "video.json")
    if record is None:
        raise HTTPException(404, "视频不存在。")
    return folder / record["file"], record


def scan_record(scan_id):
    folder = crops / scan_id.hex
    record = read_json(folder / "scan.json")
    if record is None:
        raise HTTPException(404, "扫描记录不存在。")
    return folder, record


def crop_file(folder, name):
    if Path(name).name != name or not name.startswith("frame_") or not name.endswith(".jpg"):
        raise HTTPException(404, "裁图不存在。")
    path = folder / name
    if not path.is_file():
        raise HTTPException(404, "裁图不存在。")
    return path


def labels_for(folder):
    return read_json(folder / "labels.json", {})


def signature(labels):
    return hashlib.sha256(json.dumps(labels, sort_keys=True).encode()).hexdigest()


def model_for(folder, labels):
    model = read_json(folder / "side-model.json")
    if model is not None and model["training_labels"] == signature(labels):
        return model
    return None


def features(paths, mirror_aware=False):
    crops = [cv2.imread(str(path)) for path in paths]
    if any(crop is None for crop in crops):
        raise HTTPException(422, "无法读取一张或多张裁图。")
    with weights_lock:
        model, transform = side_encoder()
    original = SideClassifier.extract_features(model, transform, crops)
    if not mirror_aware:
        return original.clone()
    mirrored = SideClassifier.extract_features(model, transform, [cv2.flip(crop, 1) for crop in crops])
    # Mirrored images swap feet. Symmetric appearance cancels in the feature difference.
    return F.normalize(original - mirrored)


def train(folder, labels, *, mirror_aware=True):
    counts = {side: list(labels.values()).count(side) for side in sides}
    if min(counts.values()) < 2:
        raise HTTPException(422, "训练前请至少标注两张左脚和两张右脚。")
    items = sorted(labels.items())
    paths = [crop_file(folder, name) for name, _ in items]
    vectors = torch.cat([features(paths[i:i + 16], mirror_aware) for i in range(0, len(paths), 16)])
    targets = torch.tensor([sides.index(side) for _, side in items], dtype=torch.float32)
    sample_weights = torch.tensor([1 / counts[side] for _, side in items])
    head = torch.nn.Linear(vectors.shape[1], 1, bias=not mirror_aware)
    torch.nn.init.zeros_(head.weight)
    if head.bias is not None:
        torch.nn.init.zeros_(head.bias)
    optimizer = torch.optim.LBFGS(head.parameters(), max_iter=60, line_search_fn="strong_wolfe")

    def loss():
        optimizer.zero_grad()
        errors = F.binary_cross_entropy_with_logits(head(vectors).flatten(), targets, reduction="none")
        objective = (errors * sample_weights).sum() / 2 + 0.01 * head.weight.square().sum()
        objective.backward()
        return objective

    optimizer.step(loss)
    return {"id": uuid4().hex, "training_labels": signature(labels), "counts": counts,
            "weight": head.weight.detach().flatten().tolist(),
            "bias": head.bias.item() if head.bias is not None else 0.0,
            "mirror_aware": mirror_aware}


def predict(folder, names, model, threshold):
    weight = torch.tensor(model["weight"])
    results = {}
    for offset in range(0, len(names), 16):
        batch = names[offset:offset + 16]
        vectors = features([crop_file(folder, name) for name in batch], model.get("mirror_aware", False))
        probabilities = (vectors @ weight + model["bias"]).sigmoid().tolist()
        for name, right in zip(batch, probabilities):
            confidence = max(right, 1 - right)
            side = sides[int(right >= 0.5)] if confidence >= threshold else "unknown"
            results[name] = {"side": side, "confidence": round(confidence, 4)}
    return results


def crop_page(folder, offset, limit, labels, predictions, predictions_only):
    items = []
    with (folder / "matches.csv").open(newline="") as handle:
        rows = csv.DictReader(handle)
        if predictions_only:
            rows = (row for row in rows if row["filename"] in predictions)
        for index, row in enumerate(rows):
            if index < offset:
                continue
            if len(items) == limit:
                break
            name = row["filename"]
            items.append({**row, "label": labels.get(name), "prediction": predictions.get(name)})
    return items
