const byId = (id) => document.getElementById(id);
const video = byId("video");
const overlay = byId("overlay");
const context = overlay.getContext("2d");
const status = byId("status");
const videoList = byId("video-list");
const scanList = byId("scan-list");
const sides = {left: "左脚", right: "右脚", unknown: "未确定"};
const pageSize = 24;

let reference;
let pointerStart;
let selectedScan;
let cropState;
let busy = false;
let scanTimer;
const pages = {training: 0, prediction: 0};
const requests = {training: 0, prediction: 0};

async function api(path, options) {
    const response = await fetch(path, options);
    if (!response.ok) {
        const error = await response.json().catch(() => ({}));
        throw new Error(typeof error.detail === "string" ? error.detail : "处理失败，请检查参数后重试。");
    }
    return response.json();
}

function send(method, body) {
    return {method, headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)};
}

function updateButtons() {
    const selecting = overlay.classList.contains("selecting");
    byId("select").disabled = busy || !video.videoWidth || !videoList.value;
    byId("preview").disabled = busy || selecting || !reference;
    byId("scan-start").disabled = busy || selecting || !reference || selectedScan?.status === "running";
    byId("train").disabled = busy || !cropState || Math.min(cropState.counts.left, cropState.counts.right) < 2;
    byId("predict").disabled = busy || !cropState?.trained || !cropState.has_unlabeled;
    byId("upload").disabled = busy;
    videoList.disabled = busy;
    scanList.disabled = busy || !scanList.options.length;
}

async function action(element, message, callback) {
    busy = true;
    updateButtons();
    element.textContent = message;
    try {
        await callback();
    } catch (error) {
        element.textContent = error.message;
    } finally {
        busy = false;
        updateButtons();
    }
}

function drawBoxes(boxes = []) {
    context.clearRect(0, 0, overlay.width, overlay.height);
    context.strokeStyle = "#8affad";
    context.lineWidth = Math.max(2, overlay.width / 350);
    for (const [x, y, w, h] of boxes) {
        context.strokeRect(x * overlay.width, y * overlay.height, w * overlay.width, h * overlay.height);
    }
}

async function loadVideos(selected = "") {
    const items = await api("/api/videos");
    videoList.replaceChildren(new Option("请选择视频", ""));
    for (const item of items) videoList.add(new Option(item.name, item.id));
    videoList.value = selected;
    if (selected) await selectVideo();
    else updateButtons();
}

byId("upload-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const info = byId("video-status");
    action(info, "正在保存视频…", async () => {
        const input = byId("file");
        const form = new FormData();
        form.set("video", input.files[0]);
        const saved = await api("/api/videos", {method: "POST", body: form});
        input.value = "";
        await loadVideos(saved.id);
        info.textContent = `已保存 ${saved.name}`;
    });
});

async function selectVideo() {
    clearTimeout(scanTimer);
    const id = videoList.value;
    reference = pointerStart = undefined;
    overlay.classList.remove("selecting");
    drawBoxes();
    byId("reference").textContent = "";
    byId("results").replaceChildren();
    status.textContent = "";
    byId("stage").hidden = !id;
    video.pause();
    video.removeAttribute("src");
    video.load();
    if (id) video.src = `/api/videos/${id}/file`;
    scanList.replaceChildren();
    clearScan();
    updateButtons();
    if (id) {
        const records = await api(`/api/videos/${id}/scans`);
        if (videoList.value !== id) return;
        for (const record of records) {
            scanList.add(new Option(new Date(record.created * 1000).toLocaleString(), record.id));
        }
        if (records.length) await showScan(records[0]);
    }
}

videoList.addEventListener("change", () => {
    byId("video-status").textContent = "";
    selectVideo().catch((error) => { byId("scan-status").textContent = error.message; });
});

video.addEventListener("loadedmetadata", () => {
    overlay.width = video.videoWidth;
    overlay.height = video.videoHeight;
    updateButtons();
});
video.addEventListener("error", () => {
    if (videoList.value) status.textContent = "浏览器无法播放此视频，请尝试 MP4（H.264）。";
    updateButtons();
});
video.addEventListener("seeking", () => drawBoxes());
video.addEventListener("play", () => drawBoxes());

byId("select").addEventListener("click", () => {
    video.pause();
    pointerStart = undefined;
    overlay.classList.toggle("selecting");
    drawBoxes();
    status.textContent = overlay.classList.contains("selecting") ? "拖动鼠标，框住一只完整的鞋。" : "";
    updateButtons();
});

function point(event) {
    const rect = overlay.getBoundingClientRect();
    const clamp = (value) => Math.max(0, Math.min(1, value));
    return [clamp((event.clientX - rect.left) / rect.width), clamp((event.clientY - rect.top) / rect.height)];
}

function rectangle(end) {
    return [Math.min(pointerStart[0], end[0]), Math.min(pointerStart[1], end[1]),
        Math.abs(pointerStart[0] - end[0]), Math.abs(pointerStart[1] - end[1])];
}

overlay.addEventListener("pointerdown", (event) => {
    if (!event.isPrimary || event.button !== 0) return;
    pointerStart = point(event);
    overlay.setPointerCapture(event.pointerId);
});
overlay.addEventListener("pointermove", (event) => {
    if (pointerStart && event.isPrimary) drawBoxes([rectangle(point(event))]);
});
overlay.addEventListener("pointercancel", () => {
    pointerStart = undefined;
    drawBoxes();
});
overlay.addEventListener("pointerup", (event) => {
    if (!pointerStart || !event.isPrimary) return;
    const box = rectangle(point(event));
    pointerStart = undefined;
    const [x, y, width, height] = box;
    if (width * overlay.width < 16 || height * overlay.height < 16) {
        status.textContent = "参考框太小，请重新框选。";
        drawBoxes();
        return;
    }
    reference = {time: video.currentTime, x, y, width, height};
    overlay.classList.remove("selecting");
    byId("reference").textContent = `参考帧 ${reference.time.toFixed(2)} 秒`;
    byId("results").replaceChildren();
    status.textContent = "已框选参考鞋。";
    drawBoxes([box]);
    updateButtons();
});

function card(src, alt) {
    const figure = document.createElement("figure");
    const image = document.createElement("img");
    image.src = src;
    image.alt = alt;
    image.loading = "lazy";
    const caption = document.createElement("figcaption");
    figure.append(image, caption);
    return {figure, caption};
}

byId("preview").addEventListener("click", () => {
    const threshold = byId("threshold");
    if (!threshold.reportValidity()) return;
    video.pause();
    const time = video.currentTime;
    drawBoxes();
    const results = byId("results");
    results.replaceChildren();
    action(status, "正在匹配当前帧…", async () => {
        const data = await api(`/api/videos/${videoList.value}/preview`,
            send("POST", {reference, threshold: Number(threshold.value), time}));
        if (video.paused && Math.abs(video.currentTime - time) < 0.01) {
            drawBoxes(data.matches.map(({box: [x, y, w, h]}) =>
                [x / data.width, y / data.height, w / data.width, h / data.height]));
        }
        for (const [index, match] of data.matches.entries()) {
            const {figure, caption} = card(`data:image/jpeg;base64,${match.image}`, `匹配 ${index + 1}`);
            caption.textContent = `检测置信度 ${(match.score * 100).toFixed(1)}%`;
            results.append(figure);
        }
        status.textContent = `${time.toFixed(2)} 秒处找到 ${data.matches.length} 个匹配。`;
    });
});

function clearScan() {
    selectedScan = cropState = undefined;
    for (const key of ["scan-status", "train-status", "predict-status", "label-count"]) byId(key).textContent = "";
    byId("scan-progress").hidden = true;
    for (const key of Object.keys(pages)) {
        pages[key] = 0;
        requests[key]++;
        byId(`${key}-gallery`).replaceChildren();
        byId(`${key}-pages`).hidden = true;
    }
}

async function showScan(record) {
    clearTimeout(scanTimer);
    if (selectedScan?.id !== record.id) clearScan();
    selectedScan = record;
    scanList.value = record.id;
    const progress = byId("scan-progress");
    progress.hidden = record.status !== "running";
    if (record.status === "running") {
        if (record.total > 0) {
            progress.max = record.total;
            progress.value = record.processed;
        } else {
            progress.removeAttribute("value");
        }
        byId("scan-status").textContent = `已保存 ${record.processed}${record.total ? ` / ${record.total}` : ""} 张整帧截图，另有 ${record.count} 张鞋子裁图。`;
        scanTimer = setTimeout(async () => {
            try {
                const latest = await api(`/api/scans/${record.id}`);
                if (scanList.value === record.id) await showScan(latest);
            } catch (error) {
                if (scanList.value === record.id) byId("scan-status").textContent = error.message;
            }
        }, 1800);
    } else if (record.status === "complete") {
        byId("scan-status").textContent = `扫描完成。已保存 ${record.processed} 张整帧截图和 ${record.count} 张鞋子裁图。`;
        await reloadGalleries();
    } else {
        byId("scan-status").textContent = record.error;
    }
    updateButtons();
}

byId("scan-start").addEventListener("click", () => {
    const threshold = byId("threshold");
    const interval = byId("scan-interval");
    if (!threshold.reportValidity() || !interval.reportValidity()) return;
    action(byId("scan-status"), "正在启动采样扫描…", async () => {
        const record = await api(`/api/videos/${videoList.value}/scans`,
            send("POST", {reference, threshold: Number(threshold.value), interval: Number(interval.value)}));
        scanList.add(new Option(new Date(record.created * 1000).toLocaleString(), record.id), 0);
        await showScan(record);
    });
});

scanList.addEventListener("change", async () => {
    const id = scanList.value;
    clearTimeout(scanTimer);
    try {
        const record = await api(`/api/scans/${id}`);
        if (scanList.value === id) await showScan(record);
    } catch (error) {
        byId("scan-status").textContent = error.message;
    }
});

async function reloadGalleries() {
    await Promise.all([loadGallery("training"), loadGallery("prediction")]);
}

function paginate(key, total) {
    const controls = byId(`${key}-pages`);
    controls.replaceChildren();
    controls.hidden = total <= pageSize;
    const index = pages[key];
    const page = document.createElement("span");
    page.textContent = `第 ${index + 1} / ${Math.ceil(total / pageSize)} 页`;
    for (const [label, step] of [["上一页", -1], ["下一页", 1]]) {
        const button = document.createElement("button");
        button.className = "secondary";
        button.textContent = label;
        button.disabled = step < 0 ? index === 0 : (index + 1) * pageSize >= total;
        button.addEventListener("click", () => {
            if (busy) return;
            pages[key] += step;
            loadGallery(key).catch((error) => { byId("train-status").textContent = error.message; });
        });
        controls.append(button);
    }
    controls.insertBefore(page, controls.lastChild);
}

async function loadGallery(key) {
    const id = selectedScan.id;
    const request = ++requests[key];
    const data = await api(`/api/scans/${id}/crops?view=${key}&offset=${pages[key] * pageSize}&limit=${pageSize}`);
    if (selectedScan?.id !== id || requests[key] !== request) return;
    if (!data.items.length && pages[key] > 0) {
        pages[key] = Math.max(0, Math.ceil(data.total / pageSize) - 1);
        return loadGallery(key);
    }
    cropState = data;
    byId("label-count").textContent = `左脚 ${data.counts.left} 张 · 右脚 ${data.counts.right} 张${data.trained ? " · 模型已训练" : ""}`;
    const gallery = byId(`${key}-gallery`);
    gallery.replaceChildren();
    for (const item of data.items) {
        const url = `/api/scans/${id}/crops/${encodeURIComponent(item.filename)}`;
        const {figure, caption} = card(url, `第 ${item.frame} 帧的裁图`);
        const time = document.createElement("div");
        time.textContent = `${Number(item.seconds).toFixed(2)} 秒`;
        caption.append(time);
        if (key === "training") {
            const label = document.createElement("select");
            label.setAttribute("aria-label", `${item.filename} 的人工标签`);
            label.add(new Option("未标注", ""));
            label.add(new Option("左脚", "left"));
            label.add(new Option("右脚", "right"));
            label.value = item.label || "";
            label.addEventListener("change", () => {
                if (busy) {
                    label.value = item.label || "";
                    return;
                }
                action(byId("train-status"), "正在保存标签…", async () => {
                    try {
                        await api(`${url}/label`, send("PUT", {side: label.value || null}));
                    } catch (error) {
                        label.value = item.label || "";
                        throw error;
                    }
                    await reloadGalleries();
                    byId("train-status").textContent = "人工标签已保存。";
                    byId("predict-status").textContent = "";
                });
            });
            caption.append(label);
        } else {
            caption.append(`${sides[item.prediction.side]} · ${(item.prediction.confidence * 100).toFixed(1)}%`);
        }
        gallery.append(figure);
    }
    if (key === "prediction" && data.total && !byId("predict-status").textContent) {
        byId("predict-status").textContent = `已保存 ${data.total} 张预测结果。`;
    }
    paginate(key, data.total);
    updateButtons();
}

byId("train").addEventListener("click", () => {
    action(byId("train-status"), "正在用人工标签训练模型…", async () => {
        await api(`/api/scans/${selectedScan.id}/train`, {method: "POST"});
        byId("predict-status").textContent = "";
        await reloadGalleries();
        byId("train-status").textContent = "模型已保存，可以批量分析未标注裁图。";
    });
});

byId("predict").addEventListener("click", () => {
    const threshold = byId("side-threshold");
    if (!threshold.reportValidity()) return;
    action(byId("predict-status"), "正在批量分析裁图…", async () => {
        const result = await api(`/api/scans/${selectedScan.id}/predict`,
            send("POST", {threshold: Number(threshold.value)}));
        pages.prediction = 0;
        await loadGallery("prediction");
        byId("predict-status").textContent = `已保存 ${result.count} 张预测结果，其中 ${result.unknown} 张脚别未确定。`;
    });
});

loadVideos().catch((error) => { byId("video-status").textContent = error.message; });
