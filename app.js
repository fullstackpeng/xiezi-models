const byId = (id) => document.getElementById(id);
const file = byId("file");
const video = byId("video");
const overlay = byId("overlay");
const context = overlay.getContext("2d");
const results = byId("results");
const status = byId("status");
const select = byId("select");
const referenceSide = byId("reference-side");
const sideLabels = {left: "左脚", right: "右脚", unknown: "未确定"};
const preview = byId("preview");
const exportButton = byId("export");

let videoUrl;
let references = {};
let selectingSide;
let start;
let busy = false;

function updateButtons() {
    select.disabled = busy || !video.videoWidth;
    const ready = referenceSide.value === "unknown" ? references.unknown : references.left && references.right;
    referenceSide.disabled = busy || overlay.classList.contains("selecting");
    preview.disabled = exportButton.disabled = busy || !ready ||
        overlay.classList.contains("selecting");
    file.disabled = busy;
}

function drawBoxes(boxes = [], sides = []) {
    context.clearRect(0, 0, overlay.width, overlay.height);
    context.strokeStyle = "#8affad";
    context.lineWidth = Math.max(2, overlay.width / 350);
    const fontSize = Math.max(16, Math.round(overlay.width / 54));
    context.font = `bold ${fontSize}px system-ui`;
    for (const [index, [x, y, width, height]] of boxes.entries()) {
        context.strokeRect(x * overlay.width, y * overlay.height,
            width * overlay.width, height * overlay.height);
        const label = sideLabels[sides[index]];
        if (label) {
            const labelX = x * overlay.width;
            const labelY = Math.max(0, y * overlay.height - fontSize - 6);
            context.fillStyle = "#19352c";
            context.fillRect(labelX, labelY, context.measureText(label).width + 12, fontSize + 6);
            context.fillStyle = "#ffffff";
            context.fillText(label, labelX + 6, labelY + fontSize);
        }
    }
}

file.addEventListener("change", () => {
    if (!file.files.length) return;
    if (videoUrl) URL.revokeObjectURL(videoUrl);
    videoUrl = URL.createObjectURL(file.files[0]);
    references = {};
    start = undefined;
    overlay.classList.remove("selecting");
    byId("reference").textContent = "";
    results.replaceChildren();
    status.textContent = "";
    drawBoxes();
    byId("stage").hidden = false;
    video.src = videoUrl;
    updateButtons();
});

video.addEventListener("loadedmetadata", () => {
    overlay.width = video.videoWidth;
    overlay.height = video.videoHeight;
    updateButtons();
});
video.addEventListener("error", () => {
    status.textContent = "浏览器无法播放此视频，请尝试 MP4（H.264）。";
    updateButtons();
});
video.addEventListener("seeking", () => drawBoxes());
video.addEventListener("play", () => drawBoxes());

referenceSide.addEventListener("change", () => {
    updateButtons();
    if (referenceSide.value !== "unknown" && !(references.left && references.right)) {
        status.textContent = "请分别框选一只左脚鞋和一只右脚鞋。";
    }
});

select.addEventListener("click", () => {
    selectingSide = referenceSide.value;
    video.pause();
    drawBoxes();
    overlay.classList.add("selecting");
    status.textContent = "在画面上拖动，只框住一只鞋。";
    updateButtons();
});

function point(event) {
    const rect = overlay.getBoundingClientRect();
    const clamp = (value) => Math.max(0, Math.min(1, value));
    return [clamp((event.clientX - rect.left) / rect.width),
        clamp((event.clientY - rect.top) / rect.height)];
}

function selection(end) {
    return [Math.min(start[0], end[0]), Math.min(start[1], end[1]),
        Math.abs(start[0] - end[0]), Math.abs(start[1] - end[1])];
}

overlay.addEventListener("pointerdown", (event) => {
    if (!event.isPrimary || event.button !== 0) return;
    start = point(event);
    overlay.setPointerCapture(event.pointerId);
});
overlay.addEventListener("pointermove", (event) => {
    if (start && event.isPrimary) drawBoxes([selection(point(event))]);
});
overlay.addEventListener("pointercancel", () => {
    start = undefined;
    drawBoxes();
});
overlay.addEventListener("pointerup", (event) => {
    if (!start || !event.isPrimary) return;
    const box = selection(point(event));
    start = undefined;
    if (box[2] * overlay.width < 16 || box[3] * overlay.height < 16) {
        status.textContent = "参考框太小，请重新框选。";
        drawBoxes();
        return;
    }
    references[selectingSide] = {box, time: video.currentTime};
    overlay.classList.remove("selecting");
    results.replaceChildren();
    byId("reference").textContent = Object.entries(references).map(([side, reference]) =>
        `${side === "unknown" ? "普通参考" : sideLabels[side]} ${reference.time.toFixed(2)} 秒`).join(" · ");
    drawBoxes([box], selectingSide === "unknown" ? [] : [selectingSide]);
    const missingSide = selectingSide === "left" ? "right" : "left";
    if (selectingSide !== "unknown" && !references[missingSide]) {
        referenceSide.value = missingSide;
        status.textContent = `已选${sideLabels[selectingSide]}，请再框选一只${sideLabels[missingSide]}鞋。`;
    } else {
        status.textContent = "参考鞋已选定。可移动到其他时间点查看匹配。";
    }
    updateButtons();
});

function renderPreview(data, time) {
    if (video.paused && Math.abs(video.currentTime - time) < 0.01) {
        drawBoxes(data.matches.map(({box: [x, y, w, h]}) =>
            [x / data.width, y / data.height, w / data.width, h / data.height]),
            referenceSide.value === "unknown" ? [] : data.matches.map(({side}) => side));
    }
    for (const [index, match] of data.matches.entries()) {
        const figure = document.createElement("figure");
        const image = document.createElement("img");
        image.alt = `匹配 ${index + 1}`;
        image.src = `data:image/jpeg;base64,${match.image}`;
        const caption = document.createElement("figcaption");
        const side = referenceSide.value === "unknown" ? "" : `${sideLabels[match.side]} · `;
        caption.textContent = `${side}模型置信度 ${(match.score * 100).toFixed(1)}%`;
        figure.append(image, caption);
        results.append(figure);
    }
    status.textContent = `${time.toFixed(2)} 秒处找到 ${data.matches.length} 个匹配。`;
}

async function run(isPreview) {
    const threshold = byId("threshold");
    const interval = byId("interval");
    if (!threshold.reportValidity() || (!isPreview && !interval.reportValidity())) return;
    video.pause();
    const time = video.currentTime;
    const form = new FormData();
    form.set("video", file.files[0]);
    const side = referenceSide.value;
    const reference = references[side];
    const [x, y, width, height] = reference.box;
    for (const [key, value] of Object.entries({reference_time: reference.time, x, y, width, height})) {
        form.set(key, value);
    }
    if (side !== "unknown") {
        const other = references[side === "left" ? "right" : "left"];
        const [x, y, width, height] = other.box;
        form.set("reference_side", side);
        form.set("other_reference", JSON.stringify({time: other.time, x, y, width, height}));
    }
    form.set("threshold", threshold.value);
    if (isPreview) form.set("preview_time", time);
    else form.set("interval", interval.value);

    busy = true;
    updateButtons();
    drawBoxes();
    results.replaceChildren();
    status.textContent = isPreview ? "正在匹配当前帧…" : "正在扫描视频，请保持页面打开…";
    try {
        const response = await fetch("/matches", {method: "POST", body: form});
        if (!response.ok) {
            const error = await response.json().catch(() => ({}));
            throw new Error(typeof error.detail === "string" ? error.detail : "处理失败，请检查视频和参数。");
        }
        if (isPreview) {
            renderPreview(await response.json(), time);
        } else {
            const url = URL.createObjectURL(await response.blob());
            const link = document.createElement("a");
            link.href = url;
            link.download = "shoe-crops.zip";
            document.body.append(link);
            link.click();
            link.remove();
            setTimeout(() => URL.revokeObjectURL(url), 1000);
            status.textContent = `扫描完成，已导出 ${response.headers.get("X-Match-Count")} 张裁图。`;
        }
    } catch (error) {
        status.textContent = error.message;
    } finally {
        busy = false;
        updateButtons();
    }
}

preview.addEventListener("click", () => run(true));
exportButton.addEventListener("click", () => run(false));
