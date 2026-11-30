import base64
import csv
import logging
from contextlib import contextmanager
from math import ceil
from pathlib import Path
from shutil import copyfileobj, rmtree
from tempfile import mkdtemp
from time import time
from typing import Annotated, Literal
from uuid import UUID, uuid4
from zipfile import ZipFile

import cv2
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from starlette.background import BackgroundTask
from pydantic import BaseModel, Field, ValidationError

from matching import ShoeMatcher, SideClassifier, merge_matches
import workflow


app = FastAPI(title="鞋子模型训练")
logger = logging.getLogger(__name__)
home_page = Path(__file__).with_name("index.html")


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return home_page.read_text(encoding="utf-8")


@app.get("/app.js", include_in_schema=False)
def script():
    return FileResponse(home_page.with_name("app.js"), media_type="text/javascript")


def read_frame(video, seconds, fps):
    video.set(cv2.CAP_PROP_POS_FRAMES, int(seconds * fps))
    ok, frame = video.read()
    if not ok:
        raise HTTPException(422, "无法读取该时间点的画面，请向前移动一点再试。")
    return frame


def encode_crop(frame, box):
    x, y, width, height = box
    ok, encoded = cv2.imencode(".jpg", frame[y:y + height, x:x + width])
    if not ok:
        raise HTTPException(500, "裁剪图片编码失败。")
    return encoded.tobytes()


class Reference(BaseModel):
    time: float = Field(ge=0, allow_inf_nan=False)
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    width: float = Field(gt=0, le=1)
    height: float = Field(gt=0, le=1)


def make_matcher(capture, fps, reference, threshold):
    frame = read_frame(capture, reference.time, fps)
    h, w = frame.shape[:2]
    left, top = round(reference.x * w), round(reference.y * h)
    right = min(w, round((reference.x + reference.width) * w))
    bottom = min(h, round((reference.y + reference.height) * h))
    if right - left < 16 or bottom - top < 16:
        raise HTTPException(422, "参考框太小，请框选至少 16 × 16 像素。")
    try:
        return ShoeMatcher(frame, (left, top, right, bottom), threshold)
    except (OSError, RuntimeError) as error:
        logger.exception("Could not load shoe matcher")
        raise HTTPException(503, "无法加载识别模型，请检查模型权重和本地环境。") from error


@app.post("/matches")
def matches(
    video: Annotated[UploadFile, File()],
    reference_time: Annotated[float, Form(ge=0)],
    x: Annotated[float, Form(ge=0, le=1)],
    y: Annotated[float, Form(ge=0, le=1)],
    width: Annotated[float, Form(gt=0, le=1)],
    height: Annotated[float, Form(gt=0, le=1)],
    threshold: Annotated[float, Form(ge=0.01, le=0.99)] = 0.25,
    interval: Annotated[float, Form(ge=0.1)] = 1.0,
    preview_time: Annotated[float | None, Form(ge=0)] = None,
    reference_side: Annotated[Literal["left", "right", "unknown"], Form()] = "unknown",
    other_reference: Annotated[str | None, Form()] = None,
):
    directory = Path(mkdtemp(prefix="shoe-matches-"))
    archive_ready = False
    capture = None
    try:
        source = directory / ("video" + Path(video.filename or "").suffix)
        with source.open("wb") as target:
            copyfileobj(video.file, target)
        capture = cv2.VideoCapture(str(source))
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not 0 < fps < float("inf"):
            raise HTTPException(422, "无法解码视频，请尝试 MP4（H.264）。")

        reference = Reference(time=reference_time, x=x, y=y, width=width, height=height)
        references = [("unknown", reference)]
        if other_reference is not None:
            if reference_side == "unknown":
                raise HTTPException(422, "请分别提供左脚和右脚参考框。")
            try:
                other = Reference.model_validate_json(other_reference)
            except ValidationError as error:
                raise HTTPException(422, "另一只鞋的参考框无效。") from error
            other_side = "right" if reference_side == "left" else "left"
            references = [(reference_side, reference), (other_side, other)]

        matchers = [(side, make_matcher(capture, fps, example, threshold))
                    for side, example in references]

        classifier = None
        if len(matchers) == 2:
            try:
                classifier = SideClassifier({side: matcher.reference_crop for side, matcher in matchers})
            except (OSError, RuntimeError) as error:
                logger.exception("Could not load side classifier")
                raise HTTPException(503, "无法加载左右脚特征模型，请检查本地环境和网络。") from error

        def find(frame):
            matches = merge_matches([
                match for _, matcher in matchers for match in matcher.find(frame)
            ])
            sides = (classifier.classify(frame, [box for box, _ in matches])
                     if classifier else ["unknown"] * len(matches))
            return [(box, score, side) for (box, score), side in zip(matches, sides)]

        if preview_time is not None:
            frame = read_frame(capture, preview_time, fps)
            return {"matches": [
                {"box": box, "score": round(score, 3), "side": side,
                 "image": base64.b64encode(encode_crop(frame, box)).decode("ascii")}
                for box, score, side in find(frame)
            ], "width": frame.shape[1], "height": frame.shape[0]}

        archive = directory / "crops.zip"
        step = max(1, round(interval * fps))
        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        count = 0
        frame_index = 0
        csv_path = directory / "matches.csv"
        with ZipFile(archive, "w") as output, csv_path.open("w", newline="") as metadata:
            rows = csv.writer(metadata)
            rows.writerow(["filename", "frame", "seconds", "x", "y", "width", "height", "score", "side"])
            while capture.grab():
                if frame_index % step == 0:
                    ok, frame = capture.retrieve()
                    if ok:
                        for number, (box, score, side) in enumerate(find(frame), 1):
                            name = f"frame_{frame_index:08d}_{number:03d}_{side}.jpg"
                            output.writestr(name, encode_crop(frame, box))
                            rows.writerow([name, frame_index, round(frame_index / fps, 3), *box, round(score, 4), side])
                            count += 1
                frame_index += 1
            metadata.flush()
            output.write(csv_path, "matches.csv")
        archive_ready = True
        return FileResponse(archive, filename="shoe-crops.zip", media_type="application/zip",
                            headers={"X-Match-Count": str(count)},
                            background=BackgroundTask(rmtree, directory, ignore_errors=True))
    finally:
        if capture is not None:
            capture.release()
        if not archive_ready:
            rmtree(directory, ignore_errors=True)


@contextmanager
def open_video(path):
    capture = cv2.VideoCapture(str(path))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not 0 < fps < float("inf"):
            raise HTTPException(422, "无法解码视频，请尝试 MP4（H.264）。")
        yield capture, fps
    finally:
        capture.release()


@app.get("/api/videos")
def list_videos():
    return sorted(
        [workflow.read_json(path) for path in workflow.videos.glob("*/video.json")],
        key=lambda item: item["created"], reverse=True,
    )


@app.post("/api/videos", status_code=201)
def upload_video(video: Annotated[UploadFile, File()]):
    name = Path((video.filename or "").replace("\\", "/")).name
    suffix = Path(name).suffix.lower()
    if suffix not in {".mp4", ".mov", ".m4v", ".webm", ".avi", ".mkv"}:
        raise HTTPException(422, "请选择 MP4、MOV、M4V、WebM、AVI 或 MKV 视频。")
    video_id = uuid4().hex
    folder = workflow.videos / video_id
    folder.mkdir(parents=True)
    source = folder / ("source" + suffix)
    try:
        with source.open("wb") as target:
            copyfileobj(video.file, target)
        with open_video(source) as (capture, fps):
            if not capture.grab():
                raise HTTPException(422, "视频没有可读取的画面。")
            frame_count = max(0, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        record = {"id": video_id, "name": name, "file": source.name, "created": time(),
                  "frames": frame_count, "fps": fps, "bytes": source.stat().st_size}
        workflow.write_json(folder / "video.json", record)
        return record
    except Exception:
        rmtree(folder, ignore_errors=True)
        raise


@app.get("/api/videos/{video_id}/file")
def saved_video(video_id: UUID):
    path, _ = workflow.video_record(video_id)
    return FileResponse(path)


class MatchSettings(BaseModel):
    reference: Reference
    threshold: float = Field(default=0.25, ge=0.01, le=0.99)


class ScanSettings(MatchSettings):
    interval: float = Field(default=25, ge=0.1, allow_inf_nan=False)


class PreviewSettings(MatchSettings):
    time: float = Field(ge=0, allow_inf_nan=False)


@app.post("/api/videos/{video_id}/preview")
def preview_video(video_id: UUID, settings: PreviewSettings):
    source, _ = workflow.video_record(video_id)
    with open_video(source) as (capture, fps):
        matcher = make_matcher(capture, fps, settings.reference, settings.threshold)
        frame = read_frame(capture, settings.time, fps)
        return {"width": frame.shape[1], "height": frame.shape[0], "matches": [
            {"box": box, "score": round(score, 3),
             "image": base64.b64encode(encode_crop(frame, box)).decode("ascii")}
            for box, score in merge_matches(matcher.find(frame))
        ]}


active_scans = set()


def scan_video(source, folder, record, settings):
    path = folder / "scan.json"
    try:
        with open_video(source) as (capture, fps):
            matcher = make_matcher(capture, fps, settings.reference, settings.threshold)
            screenshots = folder / "screenshots"
            screenshots.mkdir()
            stride = max(1.0, settings.interval * fps)
            with (folder / "matches.csv").open("w", newline="") as metadata:
                rows = csv.writer(metadata)
                rows.writerow(["filename", "frame", "seconds", "x", "y", "width", "height", "score"])
                while True:
                    index = int(record["processed"] * stride)
                    if index != capture.get(cv2.CAP_PROP_POS_FRAMES):
                        if not capture.set(cv2.CAP_PROP_POS_FRAMES, index):
                            break
                    ok, frame = capture.read()
                    if not ok:
                        break
                    height, width = frame.shape[:2]
                    (screenshots / f"frame_{index:08d}.jpg").write_bytes(
                        encode_crop(frame, (0, 0, width, height))
                    )
                    for number, (box, score) in enumerate(merge_matches(matcher.find(frame)), 1):
                        name = f"frame_{index:08d}_{number:03d}.jpg"
                        (folder / name).write_bytes(encode_crop(frame, box))
                        rows.writerow([name, index, round(index / fps, 3), *box, round(score, 4)])
                        record["count"] += 1
                    record["processed"] += 1
                    workflow.write_json(path, record)
                if record["processed"] == 0:
                    raise HTTPException(422, "扫描时没有读到视频帧。")
        record["status"] = "complete"
    except Exception as error:
        logger.exception("Video scan %s failed", record["id"])
        record.update(status="failed", error=error.detail if isinstance(error, HTTPException)
                      else "扫描失败，请检查视频、模型或磁盘空间。")
    finally:
        try:
            workflow.write_json(path, record)
        finally:
            active_scans.discard(record["id"])


@app.get("/api/videos/{video_id}/scans")
def list_scans(video_id: UUID):
    workflow.video_record(video_id)
    records = []
    for path in workflow.crops.glob("*/scan.json"):
        record = workflow.read_json(path)
        if record["video_id"] == video_id.hex:
            records.append(scan_status(record))
    return sorted(records, key=lambda record: record["created"], reverse=True)


def scan_status(record):
    if record["status"] == "running" and record["id"] not in active_scans:
        return {**record, "status": "failed", "error": "上次扫描已中断，可以重新扫描。"}
    return record


@app.post("/api/videos/{video_id}/scans", status_code=202)
def start_scan(video_id: UUID, settings: ScanSettings, background: BackgroundTasks):
    source, video = workflow.video_record(video_id)
    scan_id = uuid4().hex
    folder = workflow.crops / scan_id
    folder.mkdir(parents=True)
    record = {"id": scan_id, "video_id": video_id.hex, "created": time(),
              "status": "running", "total": ceil(video["frames"] / max(1.0, settings.interval * video["fps"])),
              "processed": 0, "count": 0,
              "settings": settings.model_dump()}
    active_scans.add(scan_id)
    try:
        workflow.write_json(folder / "scan.json", record)
    except Exception:
        active_scans.discard(scan_id)
        rmtree(folder, ignore_errors=True)
        raise
    background.add_task(scan_video, source, folder, record, settings)
    return record


@app.get("/api/scans/{scan_id}")
def get_scan(scan_id: UUID):
    _, record = workflow.scan_record(scan_id)
    return scan_status(record)


def finished_scan(scan_id):
    folder, record = workflow.scan_record(scan_id)
    if record["status"] != "complete":
        raise HTTPException(409, "扫描完成后才能查看裁图。")
    return folder, record


def current_predictions(folder, model):
    if model is None:
        return {}
    saved = workflow.read_json(folder / "predictions.json", {})
    return saved.get("items", {}) if saved.get("model_id") == model["id"] else {}


@app.get("/api/scans/{scan_id}/crops")
def list_crops(scan_id: UUID, offset: Annotated[int, Query(ge=0)] = 0,
               limit: Annotated[int, Query(ge=1, le=100)] = 24,
               view: Literal["training", "prediction"] = "training"):
    folder, record = finished_scan(scan_id)
    labels = workflow.labels_for(folder)
    model = workflow.model_for(folder, labels)
    predictions = current_predictions(folder, model)
    predictions_only = view == "prediction"
    return {"items": workflow.crop_page(folder, offset, limit, labels, predictions, predictions_only),
            "total": len(predictions) if predictions_only else record["count"],
            "trained": model is not None, "has_unlabeled": len(labels) < record["count"],
            "counts": {side: list(labels.values()).count(side) for side in workflow.sides}}


@app.get("/api/scans/{scan_id}/crops/{name}")
def get_crop(scan_id: UUID, name: str):
    folder, _ = finished_scan(scan_id)
    return FileResponse(workflow.crop_file(folder, name), media_type="image/jpeg")


class CropLabel(BaseModel):
    side: Literal["left", "right"] | None


@app.put("/api/scans/{scan_id}/crops/{name}/label")
def save_label(scan_id: UUID, name: str, label: CropLabel):
    folder, _ = finished_scan(scan_id)
    workflow.crop_file(folder, name)
    with workflow.labels_lock:
        labels = workflow.labels_for(folder)
        if label.side is None:
            labels.pop(name, None)
        else:
            labels[name] = label.side
        workflow.write_json(folder / "labels.json", labels)
    return {"side": label.side}


@app.post("/api/scans/{scan_id}/train")
def train_sides(scan_id: UUID):
    folder, _ = finished_scan(scan_id)
    labels = workflow.labels_for(folder)
    model = workflow.train(folder, labels)
    with workflow.labels_lock:
        if labels != workflow.labels_for(folder):
            raise HTTPException(409, "训练期间标签发生了变化，请重新训练。")
        workflow.write_json(folder / "side-model.json", model)
    return {"counts": model["counts"]}


class PredictionSettings(BaseModel):
    threshold: float = Field(default=0.60, ge=0.5, le=0.99)


@app.post("/api/scans/{scan_id}/predict")
def predict_sides(scan_id: UUID, settings: PredictionSettings):
    folder, _ = finished_scan(scan_id)
    labels = workflow.labels_for(folder)
    model = workflow.model_for(folder, labels)
    if model is None:
        raise HTTPException(409, "请先用当前人工标签训练模型。")
    with (folder / "matches.csv").open(newline="") as handle:
        names = [row["filename"] for row in csv.DictReader(handle) if row["filename"] not in labels]
    predictions = workflow.predict(folder, names, model, settings.threshold)
    with workflow.labels_lock:
        current = workflow.model_for(folder, workflow.labels_for(folder))
        if current is None or current["id"] != model["id"]:
            raise HTTPException(409, "模型或人工标签已变化，请重新预测。")
        workflow.write_json(folder / "predictions.json", {"model_id": model["id"], "items": predictions,
                                                        "threshold": settings.threshold})
    return {"count": len(predictions),
            "unknown": sum(item["side"] == "unknown" for item in predictions.values())}
