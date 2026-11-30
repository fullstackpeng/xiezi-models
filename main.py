import base64
import csv
import logging
from pathlib import Path
from shutil import copyfileobj, rmtree
from tempfile import mkdtemp
from typing import Annotated, Literal
from zipfile import ZipFile

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from starlette.background import BackgroundTask
from pydantic import BaseModel, Field, ValidationError

from matching import ShoeMatcher, SideClassifier, merge_matches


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
