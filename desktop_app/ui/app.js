/* PMR Studio Frontend Controller */

const state = {
  media: null,
  presets: {},
  frameIdx: 0,
  config: {
    preset: "screen_hd",
    scale: 0.75,
    tone_anchor: 0.55,
    temporal_ema: 0.25,
    chroma_clean: 0.80,
    finish_enabled: true,
    dehaze: 0.65,
    sharpness: 0.70,
    micro_contrast: 0.16,
    vibrance: 0.20,
    crf: 18,
    export_compare: true,
    rectify_corners: null,
  },
  splitPct: 50,
  rectifyMode: false,
  draftCorners: [[0.04, 0.04], [0.96, 0.04], [0.96, 0.96], [0.04, 0.96]],
  renderSeq: 0,
  renderTimer: null,
  exportPollTimer: null,
  lastOutputPath: null,
  lastComparePath: null,
};

const $ = (id) => document.getElementById(id);

function showToast(msg, durationMs = 2800) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(el._t);
  el._t = setTimeout(() => el.classList.add("hidden"), durationMs);
}

function fmtTime(sec) {
  const s = Math.max(0, Number(sec) || 0);
  const m = Math.floor(s / 60);
  const rem = (s % 60).toFixed(1).padStart(4, "0");
  return `${String(m).padStart(2, "0")}:${rem}`;
}

function api() {
  return window.pywebview && window.pywebview.api ? window.pywebview.api : null;
}

// ---- Hardware status bootstrap ----
async function pollInitState() {
  const a = api();
  if (!a) return;
  try {
    const info = await a.get_init_state();
    state.presets = info.presets || {};
    if (info.error) {
      $("hwDot").className = "dot error";
      $("hwText").textContent = "引擎初始化失败";
      showToast(info.error, 6000);
      return;
    }
    if (info.ready && info.device) {
      $("hwDot").className = "dot";
      $("hwText").textContent = `${info.device.backend} · ${info.device.precision} · ${info.device.encoder}`;
      return;
    }
    setTimeout(pollInitState, 400);
  } catch (e) {
    setTimeout(pollInitState, 600);
  }
}

// ---- Sync config <-> UI controls ----
function syncControlsFromConfig() {
  const c = state.config;
  document.querySelectorAll("#presetList .preset-card").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.preset === c.preset);
  });

  document.querySelectorAll("#scaleSeg .seg-btn").forEach((btn) => {
    btn.classList.toggle("active", Math.abs(parseFloat(btn.dataset.scale) - c.scale) < 0.02);
  });
  const scaleLabel = c.scale >= 0.95 ? "1.0× 细节" : c.scale >= 0.7 ? "0.75× 均衡" : "0.65× 宽纹";
  $("valScale").textContent = scaleLabel;

  $("slChroma").value = Math.round(c.chroma_clean * 100);
  $("valChroma").textContent = `${Math.round(c.chroma_clean * 100)}%`;

  $("slTone").value = Math.round(c.tone_anchor * 100);
  $("valTone").textContent = `${Math.round(c.tone_anchor * 100)}%`;

  $("slTemporal").value = Math.round(c.temporal_ema * 100);
  $("valTemporal").textContent = `${Math.round(c.temporal_ema * 100)}%`;

  $("chkFinish").checked = !!c.finish_enabled;
  $("finishControls").classList.toggle("disabled", !c.finish_enabled);

  $("slDehaze").value = Math.round(c.dehaze * 100);
  $("valDehaze").textContent = `${Math.round(c.dehaze * 100)}%`;

  $("slSharp").value = Math.round(c.sharpness * 100);
  $("valSharp").textContent = `${Math.round(c.sharpness * 100)}%`;

  $("slClarity").value = Math.round(c.micro_contrast * 100);
  $("valClarity").textContent = `${Math.round(c.micro_contrast * 100)}%`;

  $("slVibrance").value = Math.round(c.vibrance * 100);
  $("valVibrance").textContent = `${Math.round(c.vibrance * 100)}%`;

  $("chkCompare").checked = !!c.export_compare;
  document.querySelectorAll("#crfSeg .seg-btn").forEach((btn) => {
    btn.classList.toggle("active", parseInt(btn.dataset.crf, 10) === c.crf);
  });

  const hasRectify = Array.isArray(c.rectify_corners) && c.rectify_corners.length === 4;
  $("btnRectifyToggle").classList.toggle("active", state.rectifyMode || hasRectify);
  $("rectifyBtnText").textContent = hasRectify ? "调整拉平区域" : "框选屏幕拉平";
  $("btnRectifyClear").classList.toggle("hidden", !hasRectify);

  const presetTitle =
    c.preset === "pure_research" ? "科研纯净去纹" :
    c.preset === "wide_moire" ? "宽纹强力清理" :
    c.preset === "screen_hd" ? "录屏高清质感" : "自定义修复";
  $("previewTagText").textContent = presetTitle;
}

function applyPreset(key) {
  const p = state.presets[key];
  if (!p) return;
  state.config = {
    ...state.config,
    preset: key,
    scale: p.scale,
    tone_anchor: p.tone_anchor,
    temporal_ema: p.temporal_ema,
    chroma_clean: p.chroma_clean,
    finish_enabled: p.finish_enabled,
    dehaze: p.dehaze,
    sharpness: p.sharpness,
    micro_contrast: p.micro_contrast,
    vibrance: p.vibrance,
  };
  syncControlsFromConfig();
  schedulePreview(40);
}

// ---- Media Loading & Live Preview ----
async function openMediaDialog() {
  const a = api();
  if (!a) return;
  const res = await a.open_file_dialog();
  if (!res || res.cancelled) return;
  if (!res.ok) {
    showToast(res.error || "导入失败");
    return;
  }
  onMediaLoaded(res.media);
}

window.__pmrHandleNativeDrop = async (fullPath) => {
  const a = api();
  if (!a || !fullPath) return;
  const res = await a.load_media(fullPath);
  if (!res || !res.ok) {
    showToast((res && res.error) || "不支持的文件格式");
    return;
  }
  onMediaLoaded(res.media);
};

function onMediaLoaded(media) {
  state.media = media;
  state.frameIdx = media.kind === "video" ? Math.min(Math.floor(media.frames * 0.2), Math.max(0, media.frames - 1)) : 0;
  state.config.rectify_corners = null;
  state.rectifyMode = false;
  $("rectifyFrame").classList.add("hidden");
  $("compareFrame").classList.remove("hidden");

  $("dropzone").classList.add("hidden");
  $("viewer").classList.remove("hidden");
  $("doneCard").classList.add("hidden");

  $("mediaPill").classList.remove("hidden");
  $("mediaName").textContent = media.name;
  if (media.kind === "video") {
    $("mediaMeta").textContent = `${media.width}×${media.height} · ${Math.round(media.fps)} fps · ${media.duration.toFixed(1)}s`;
    $("scrubberWrap").classList.remove("hidden");
    $("frameScrubber").max = Math.max(0, media.frames - 1);
    $("frameScrubber").value = state.frameIdx;
    $("timeTotal").textContent = fmtTime(media.duration);
    $("timeCur").textContent = fmtTime(state.frameIdx / Math.max(media.fps, 1));
    $("rowTemporal").classList.remove("hidden");
    $("btnExportText").textContent = "导出高清视频";
  } else {
    $("mediaMeta").textContent = `${media.width}×${media.height} · ${media.size_mb} MB`;
    $("scrubberWrap").classList.add("hidden");
    $("rowTemporal").classList.add("hidden");
    $("btnExportText").textContent = "导出修复图片";
  }

  $("btnExport").disabled = false;
  syncControlsFromConfig();
  schedulePreview(10);
}

function schedulePreview(delayMs = 120) {
  if (!state.media || state.rectifyMode) return;
  clearTimeout(state.renderTimer);
  state.renderTimer = setTimeout(runPreviewNow, delayMs);
}

async function runPreviewNow() {
  const a = api();
  if (!a || !state.media) return;
  const seq = ++state.renderSeq;
  $("renderPill").classList.remove("hidden");
  try {
    const res = await a.render_preview(state.frameIdx, state.config);
    if (seq !== state.renderSeq) return;
    if (!res || !res.ok) {
      showToast((res && res.error) || "预览渲染失败");
      return;
    }
    $("imgBefore").src = res.before_b64;
    $("imgAfter").src = res.after_b64;
    $("previewMs").textContent = `${Math.round(res.ms)} ms`;
    if (res.device) {
      $("hwDot").className = "dot";
      $("hwText").textContent = `${res.device.backend} · ${res.device.precision} · ${res.device.encoder}`;
    }
  } finally {
    if (seq === state.renderSeq) {
      $("renderPill").classList.add("hidden");
    }
  }
}

// ---- Split Compare Dragging ----
function setSplit(pct) {
  state.splitPct = Math.max(2, Math.min(98, pct));
  $("compareFrame").style.setProperty("--split", `${state.splitPct}%`);
}

function initSplitSlider() {
  const frame = $("compareFrame");
  let dragging = false;

  const updateFromClientX = (clientX) => {
    const rect = frame.getBoundingClientRect();
    if (rect.width <= 0) return;
    setSplit(((clientX - rect.left) / rect.width) * 100);
  };

  frame.addEventListener("pointerdown", (e) => {
    dragging = true;
    frame.setPointerCapture(e.pointerId);
    updateFromClientX(e.clientX);
  });
  frame.addEventListener("pointermove", (e) => {
    if (dragging) updateFromClientX(e.clientX);
  });
  frame.addEventListener("pointerup", () => { dragging = false; });
  frame.addEventListener("pointercancel", () => { dragging = false; });
}

// ---- 4-Corner Perspective Rectification UI ----
function updateRectifyOverlay() {
  const pts = state.draftCorners;
  const polyStr = pts.map(([x, y]) => `${(x * 1000).toFixed(1)},${(y * 1000).toFixed(1)}`).join(" ");
  $("rectifyPoly").setAttribute("points", polyStr);
  document.querySelectorAll(".corner-handle").forEach((el) => {
    const i = parseInt(el.dataset.idx, 10);
    el.style.left = `${(pts[i][0] * 100).toFixed(2)}%`;
    el.style.top = `${(pts[i][1] * 100).toFixed(2)}%`;
  });
}

async function enterRectifyMode() {
  const a = api();
  if (!a || !state.media) return;
  const res = await a.get_raw_frame_preview(state.frameIdx);
  if (!res || !res.ok) {
    showToast("无法加载原始画面");
    return;
  }
  state.rectifyMode = true;
  state.draftCorners = state.config.rectify_corners
    ? state.config.rectify_corners.map((p) => [...p])
    : [[0.03, 0.04], [0.97, 0.04], [0.97, 0.95], [0.03, 0.95]];
  $("imgRectifyRaw").src = res.raw_b64;
  $("compareFrame").classList.add("hidden");
  $("rectifyFrame").classList.remove("hidden");
  updateRectifyOverlay();
  syncControlsFromConfig();
}

function exitRectifyMode(apply) {
  state.rectifyMode = false;
  if (apply) {
    state.config.rectify_corners = state.draftCorners.map((p) => [...p]);
  }
  $("rectifyFrame").classList.add("hidden");
  $("compareFrame").classList.remove("hidden");
  syncControlsFromConfig();
  if (apply) schedulePreview(20);
}

function initCornerHandles() {
  const frame = $("rectifyFrame");
  let activeIdx = -1;

  document.querySelectorAll(".corner-handle").forEach((handle) => {
    handle.addEventListener("pointerdown", (e) => {
      e.stopPropagation();
      activeIdx = parseInt(handle.dataset.idx, 10);
      handle.classList.add("active");
      handle.setPointerCapture(e.pointerId);
    });
    handle.addEventListener("pointermove", (e) => {
      if (activeIdx < 0) return;
      const rect = $("imgRectifyRaw").getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      const nx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      const ny = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
      state.draftCorners[activeIdx] = [nx, ny];
      updateRectifyOverlay();
    });
    const endDrag = () => {
      activeIdx = -1;
      handle.classList.remove("active");
    };
    handle.addEventListener("pointerup", endDrag);
    handle.addEventListener("pointercancel", endDrag);
  });
}

// ---- Export Flow ----
async function startExport() {
  const a = api();
  if (!a || !state.media) return;
  $("doneCard").classList.add("hidden");
  const res = await a.start_export(state.config);
  if (!res || !res.ok) {
    showToast((res && res.error) || "启动导出失败");
    return;
  }
  $("btnExport").classList.add("hidden");
  $("progressBox").classList.remove("hidden");
  $("progFill").style.width = "0%";
  $("progPct").textContent = "0%";
  $("progMeta").textContent = "正在推理与编码…";
  pollExportStatus();
}

async function pollExportStatus() {
  const a = api();
  if (!a) return;
  const st = await a.get_export_status();
  if (st.running) {
    $("progFill").style.width = `${st.percent}%`;
    $("progPct").textContent = `${st.percent.toFixed(1)}%`;
    $("progLabel").textContent = `帧 ${st.current} / ${st.total}`;
    const eta = st.eta_s > 0 ? ` · 剩余 ${Math.ceil(st.eta_s)}s` : "";
    $("progMeta").textContent = `${st.fps.toFixed(1)} fps${eta}`;
    state.exportPollTimer = setTimeout(pollExportStatus, 260);
    return;
  }

  $("progressBox").classList.add("hidden");
  $("btnExport").classList.remove("hidden");

  if (st.error) {
    showToast(`导出失败：${st.error}`, 5500);
    return;
  }
  if (st.cancelled) {
    showToast("已取消导出");
    return;
  }
  if (st.done && st.result) {
    state.lastOutputPath = st.result.output_path;
    state.lastComparePath = st.result.compare_path || st.result.output_path;
    $("doneMeta").textContent = `${st.result.size_mb} MB · ${st.result.wall_s}s (${st.result.fps} fps)`;
    $("doneCard").classList.remove("hidden");
    showToast("导出成功，已保存至 PMR_Output 目录");
  }
}

// ---- Wire Up All UI Events ----
function bindEvents() {
  $("btnOpenTop").addEventListener("click", openMediaDialog);
  $("btnOpenHero").addEventListener("click", openMediaDialog);

  // Drag visual highlight
  const stage = $("stage");
  let dragDepth = 0;
  window.addEventListener("dragenter", (e) => {
    e.preventDefault();
    dragDepth++;
    stage.classList.add("drag-over");
  });
  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("dragleave", () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) stage.classList.remove("drag-over");
  });
  window.addEventListener("drop", (e) => {
    e.preventDefault();
    dragDepth = 0;
    stage.classList.remove("drag-over");
  });

  // Presets
  document.querySelectorAll("#presetList .preset-card").forEach((btn) => {
    btn.addEventListener("click", () => applyPreset(btn.dataset.preset));
  });

  // Scale segmented buttons
  document.querySelectorAll("#scaleSeg .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.config.scale = parseFloat(btn.dataset.scale);
      state.config.preset = "custom";
      syncControlsFromConfig();
      schedulePreview(60);
    });
  });

  // Sliders helper
  const bindSlider = (id, key, scaleDiv = 100) => {
    $(id).addEventListener("input", (e) => {
      state.config[key] = parseFloat(e.target.value) / scaleDiv;
      state.config.preset = "custom";
      syncControlsFromConfig();
      schedulePreview(110);
    });
  };
  bindSlider("slChroma", "chroma_clean");
  bindSlider("slTone", "tone_anchor");
  bindSlider("slTemporal", "temporal_ema");
  bindSlider("slDehaze", "dehaze");
  bindSlider("slSharp", "sharpness");
  bindSlider("slClarity", "micro_contrast");
  bindSlider("slVibrance", "vibrance");

  $("chkFinish").addEventListener("change", (e) => {
    state.config.finish_enabled = e.target.checked;
    state.config.preset = "custom";
    syncControlsFromConfig();
    schedulePreview(40);
  });

  $("chkCompare").addEventListener("change", (e) => {
    state.config.export_compare = e.target.checked;
  });

  document.querySelectorAll("#crfSeg .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.config.crf = parseInt(btn.dataset.crf, 10);
      syncControlsFromConfig();
    });
  });

  // Video timeline scrubber
  $("frameScrubber").addEventListener("input", (e) => {
    state.frameIdx = parseInt(e.target.value, 10);
    if (state.media) {
      $("timeCur").textContent = fmtTime(state.frameIdx / Math.max(state.media.fps, 1));
    }
    schedulePreview(140);
  });

  // Zoom toggles
  $("btnZoomFit").addEventListener("click", () => {
    $("canvasViewport").classList.remove("zoom-100");
    $("btnZoomFit").classList.add("active");
    $("btnZoom100").classList.remove("active");
  });
  $("btnZoom100").addEventListener("click", () => {
    $("canvasViewport").classList.add("zoom-100");
    $("btnZoom100").classList.add("active");
    $("btnZoomFit").classList.remove("active");
  });

  // Perspective rectify
  $("btnRectifyToggle").addEventListener("click", () => {
    if (state.rectifyMode) exitRectifyMode(false);
    else enterRectifyMode();
  });
  $("btnRectifyReset").addEventListener("click", () => {
    state.draftCorners = [[0.03, 0.04], [0.97, 0.04], [0.97, 0.95], [0.03, 0.95]];
    updateRectifyOverlay();
  });
  $("btnRectifyCancel").addEventListener("click", () => exitRectifyMode(false));
  $("btnRectifyApply").addEventListener("click", () => exitRectifyMode(true));
  $("btnRectifyClear").addEventListener("click", () => {
    state.config.rectify_corners = null;
    syncControlsFromConfig();
    schedulePreview(20);
  });

  // Export & Done buttons
  $("btnExport").addEventListener("click", startExport);
  $("btnCancel").addEventListener("click", () => api() && api().cancel_export());
  $("btnReveal").addEventListener("click", () => {
    if (state.lastOutputPath && api()) api().reveal_in_explorer(state.lastOutputPath);
  });
  $("btnPlay").addEventListener("click", () => {
    const target = state.lastComparePath || state.lastOutputPath;
    if (target && api()) api().open_with_default_player(target);
  });

  initSplitSlider();
  initCornerHandles();
  syncControlsFromConfig();
}

window.addEventListener("DOMContentLoaded", bindEvents);
window.addEventListener("pywebviewready", pollInitState);
