/* PMR Studio v0.3 Frontend Controller */

const THEME_LABELS = {
  vinyl: "暮夜流光",
  porcelain: "雾灰素雅",
  fjord: "暮海蓝调",
  acrylic: "冰透毛玻璃",
};

const MODEL_LABELS = {
  v82_softknee: "v8.2 防爆",
  v82_orig: "v8.2 原版(备)",
  v4_faithful: "原色 v4",
};

const state = {
  theme: "fjord",
  media: null,
  presets: {},
  frameIdx: 0,
  zoom100: false,
  config: {
    preset: "screen_hd",
    model_mode: "v82_softknee",
    scale: 1.0,
    tone_anchor: 0.20,
    temporal_ema: 0.22,
    chroma_clean: 0.25,
    finish_enabled: true,
    look_filter: "none",
    exposure: 0.0,
    contrast: 0.0,
    warmth: 0.0,
    dehaze: 0.45,
    sharpness: 0.45,
    micro_contrast: 0.12,
    vibrance: 0.15,
    crf: 18,
    export_compare: true,
    rectify_corners: null,
  },
  splitPct: 50,
  rectifyMode: false,
  draftCorners: [[0.03, 0.04], [0.97, 0.04], [0.97, 0.95], [0.03, 0.95]],
  renderSeq: 0,
  renderTimer: null,
  lastOutputPath: null,
  lastComparePath: null,
};

const $ = (id) => document.getElementById(id);

function api() {
  return window.pywebview && window.pywebview.api ? window.pywebview.api : null;
}

function showToast(msg, durationMs = 2600) {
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

// ---- Theme System ----
function applyTheme(themeId, persist = true) {
  if (!THEME_LABELS[themeId]) themeId = "fjord";
  state.theme = themeId;
  document.documentElement.setAttribute("data-theme", themeId);
  $("themeNameMini").textContent = THEME_LABELS[themeId];
  document.querySelectorAll(".theme-option").forEach((el) => {
    el.classList.toggle("active", el.dataset.theme === themeId);
  });
  if (persist) {
    try { localStorage.setItem("pmr_studio_theme", themeId); } catch (_) {}
  }
  const a = api();
  if (a && a.set_window_theme) {
    a.set_window_theme(themeId);
  }
}

window.__pmrSetTheme = (themeId) => applyTheme(themeId, false);
window.__pmrOpenTuning = () => {
  $("tuningPopover").classList.remove("hidden");
  $("btnTuningToggle").classList.add("active");
};

// ---- Engine Bootstrap ----
async function pollInitState() {
  const a = api();
  if (!a) return;
  try {
    const info = await a.get_init_state();
    state.presets = info.presets || {};
    if (info.error) {
      $("hwDot").className = "status-dot error";
      $("hwText").textContent = "推理引擎初始化失败";
      showToast(info.error, 6000);
      return;
    }
    if (info.ready && info.device) {
      const txt = `${info.device.backend} · ${info.device.precision} · ${info.device.encoder}`;
      $("hwDot").className = "status-dot";
      $("hwText").textContent = `本地引擎已就绪 · ${txt}`;
      $("tuningHwFoot").textContent = txt;
      return;
    }
    setTimeout(pollInitState, 400);
  } catch (_) {
    setTimeout(pollInitState, 600);
  }
}

// ---- Sync Config <-> Controls ----
function syncControlsFromConfig() {
  const c = state.config;
  document.querySelectorAll("#modeCapsule .capsule-item").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.preset === c.preset);
  });

  document.querySelectorAll("#modelSeg .seg-mini-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.model === c.model_mode);
  });
  $("valModel").textContent = MODEL_LABELS[c.model_mode] || "v8.2 防爆";

  document.querySelectorAll("#scaleSeg .seg-mini-btn").forEach((btn) => {
    btn.classList.toggle("active", Math.abs(parseFloat(btn.dataset.scale) - c.scale) < 0.02);
  });
  $("valScale").textContent = c.scale >= 0.95 ? "1.0× 原图" : c.scale >= 0.7 ? "0.75× 压缩" : "0.65× 宽纹";

  $("slChroma").value = Math.round(c.chroma_clean * 100);
  $("valChroma").textContent = `${Math.round(c.chroma_clean * 100)}%`;

  $("slTone").value = Math.round(c.tone_anchor * 100);
  $("valTone").textContent = `${Math.round(c.tone_anchor * 100)}%`;

  $("slTemporal").value = Math.round(c.temporal_ema * 100);
  $("valTemporal").textContent = `${Math.round(c.temporal_ema * 100)}%`;

  $("chkFinish").checked = !!c.finish_enabled;
  $("finishControls").classList.toggle("disabled", !c.finish_enabled);

  document.querySelectorAll("#lookSeg .seg-mini-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.look === c.look_filter);
  });

  $("slExposure").value = Math.round(c.exposure * 100);
  $("valExposure").textContent = `${c.exposure >= 0 ? "+" : ""}${c.exposure.toFixed(2)}`;

  $("slContrast").value = Math.round(c.contrast * 100);
  $("valContrast").textContent = `${c.contrast >= 0 ? "+" : ""}${Math.round(c.contrast * 100)}%`;

  $("slWarmth").value = Math.round(c.warmth * 100);
  $("valWarmth").textContent = `${c.warmth >= 0 ? "+" : ""}${Math.round(c.warmth * 100)}`;

  $("slDehaze").value = Math.round(c.dehaze * 100);
  $("valDehaze").textContent = `${Math.round(c.dehaze * 100)}%`;

  $("slSharp").value = Math.round(c.sharpness * 100);
  $("valSharp").textContent = `${Math.round(c.sharpness * 100)}%`;

  $("slClarity").value = Math.round(c.micro_contrast * 100);
  $("valClarity").textContent = `${Math.round(c.micro_contrast * 100)}%`;

  $("slVibrance").value = Math.round(c.vibrance * 100);
  $("valVibrance").textContent = `${c.vibrance >= 0 ? "+" : ""}${Math.round(c.vibrance * 100)}%`;

  $("btnCompareToggle").classList.toggle("active", !!c.export_compare);
  document.querySelectorAll("#crfSeg .seg-mini-btn").forEach((btn) => {
    btn.classList.toggle("active", parseInt(btn.dataset.crf, 10) === c.crf);
  });

  const hasRectify = Array.isArray(c.rectify_corners) && c.rectify_corners.length === 4;
  $("btnRectifyToggle").classList.toggle("active", state.rectifyMode || hasRectify);
  $("rectifyBtnText").textContent = hasRectify ? "已拉平" : "框选拉平";
  $("btnRectifyClear").classList.toggle("hidden", !hasRectify);

  const modelLabel = MODEL_LABELS[c.model_mode] || "v8.2 防爆";
  const label =
    c.preset === "pure_research" ? `原色纯去纹 · ${modelLabel}` :
    c.preset === "wide_moire" ? "宽纹清理" :
    c.preset === "screen_hd" ? "录屏高清" : `自定义 · ${modelLabel}`;
  $("previewTagText").textContent = label;
}

const LOOK_FILTERS = {
  none:     { exposure: 0.0,  contrast: 0.0,  warmth: 0.0,  dehaze: 0.45, sharpness: 0.45, micro_contrast: 0.12, vibrance: 0.15 },
  esports:  { exposure: 0.04, contrast: 0.12, warmth: -0.02, dehaze: 0.65, sharpness: 0.62, micro_contrast: 0.18, vibrance: 0.24 },
  document: { exposure: 0.34, contrast: 0.22, warmth: 0.0,  dehaze: 0.72, sharpness: 0.35, micro_contrast: 0.08, vibrance: -0.25 },
  cinema:   { exposure: -0.04, contrast: 0.08, warmth: 0.08, dehaze: 0.30, sharpness: 0.25, micro_contrast: 0.06, vibrance: 0.05 },
};

function applyPreset(key) {
  const p = state.presets[key];
  if (!p) {
    const fallback = {
      screen_hd: { model_mode: "v82_softknee", scale: 1.0, tone_anchor: 0.20, temporal_ema: 0.22, chroma_clean: 0.25, finish_enabled: true, look_filter: "none", exposure: 0.0, contrast: 0.0, warmth: 0.0, dehaze: 0.45, sharpness: 0.45, micro_contrast: 0.12, vibrance: 0.15 },
      wide_moire: { model_mode: "v82_softknee", scale: 0.65, tone_anchor: 0.20, temporal_ema: 0.25, chroma_clean: 0.55, finish_enabled: true, look_filter: "none", exposure: 0.0, contrast: 0.0, warmth: 0.0, dehaze: 0.50, sharpness: 0.55, micro_contrast: 0.14, vibrance: 0.18 },
      pure_research: { model_mode: "v82_softknee", scale: 1.0, tone_anchor: 0.0, temporal_ema: 0.0, chroma_clean: 0.0, finish_enabled: false, look_filter: "none", exposure: 0.0, contrast: 0.0, warmth: 0.0, dehaze: 0.0, sharpness: 0.0, micro_contrast: 0.0, vibrance: 0.0 },
    }[key];
    if (!fallback) return;
    state.config = { ...state.config, preset: key, ...fallback };
  } else {
    state.config = {
      ...state.config,
      preset: key,
      model_mode: p.model_mode || "v82_softknee",
      scale: p.scale,
      tone_anchor: p.tone_anchor,
      temporal_ema: p.temporal_ema,
      chroma_clean: p.chroma_clean,
      finish_enabled: p.finish_enabled,
      look_filter: p.look_filter || "none",
      exposure: p.exposure ?? 0.0,
      contrast: p.contrast ?? 0.0,
      warmth: p.warmth ?? 0.0,
      dehaze: p.dehaze,
      sharpness: p.sharpness,
      micro_contrast: p.micro_contrast,
      vibrance: p.vibrance,
    };
  }
  syncControlsFromConfig();
  schedulePreview(40);
}

// ---- Media Loading & Preview ----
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

function returnToHome() {
  state.media = null;
  state.rectifyMode = false;
  $("cinemaStage").classList.add("hidden");
  $("bottomDock").classList.add("hidden");
  $("btnBackHome").classList.add("hidden");
  $("tuningPopover").classList.add("hidden");
  $("btnTuningToggle").classList.remove("active");
  $("ambientMedia").classList.remove("visible");
  $("heroStage").classList.remove("hidden");
}

function onMediaLoaded(media) {
  state.media = media;
  state.frameIdx = media.kind === "video" ? Math.min(Math.floor(media.frames * 0.2), Math.max(0, media.frames - 1)) : 0;
  state.config.rectify_corners = null;
  state.rectifyMode = false;
  state.zoom100 = false;
  $("canvasViewport").classList.remove("zoom-100");
  $("btnZoomToggle").classList.remove("active");

  $("rectifyFrame").classList.add("hidden");
  $("compareFrame").classList.remove("hidden");
  $("heroStage").classList.add("hidden");
  $("cinemaStage").classList.remove("hidden");
  $("bottomDock").classList.remove("hidden");
  $("btnBackHome").classList.remove("hidden");
  $("doneCard").classList.add("hidden");
  $("progressBox").classList.add("hidden");
  $("btnExport").classList.remove("hidden");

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

  syncControlsFromConfig();
  schedulePreview(15);
}

function schedulePreview(delayMs = 110) {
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
    if (res.ambient_b64) {
      $("ambientMedia").src = res.ambient_b64;
      $("ambientMedia").classList.add("visible");
    }
    if (res.device) {
      const txt = `${res.device.backend} · ${res.device.precision} · ${res.device.encoder}`;
      $("hwDot").className = "status-dot";
      $("hwText").textContent = `本地引擎已就绪 · ${txt}`;
      $("tuningHwFoot").textContent = txt;
    }
  } finally {
    if (seq === state.renderSeq) {
      $("renderPill").classList.add("hidden");
    }
  }
}

// ---- Split Curtain ----
function setSplit(pct) {
  state.splitPct = Math.max(2, Math.min(98, pct));
  $("compareFrame").style.setProperty("--split", `${state.splitPct}%`);
}

function initSplitSlider() {
  const frame = $("compareFrame");
  let dragging = false;
  const update = (x) => {
    const r = frame.getBoundingClientRect();
    if (r.width > 0) setSplit(((x - r.left) / r.width) * 100);
  };
  frame.addEventListener("pointerdown", (e) => {
    dragging = true;
    frame.setPointerCapture(e.pointerId);
    update(e.clientX);
  });
  frame.addEventListener("pointermove", (e) => { if (dragging) update(e.clientX); });
  frame.addEventListener("pointerup", () => { dragging = false; });
  frame.addEventListener("pointercancel", () => { dragging = false; });
}

// ---- 4-Corner Perspective Rectify ----
function updateRectifyOverlay() {
  const pts = state.draftCorners;
  $("rectifyPoly").setAttribute("points", pts.map(([x, y]) => `${(x * 1000).toFixed(1)},${(y * 1000).toFixed(1)}`).join(" "));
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
  if (!res || !res.ok) return showToast("无法加载原始画面");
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
  if (apply) state.config.rectify_corners = state.draftCorners.map((p) => [...p]);
  $("rectifyFrame").classList.add("hidden");
  $("compareFrame").classList.remove("hidden");
  syncControlsFromConfig();
  if (apply) schedulePreview(20);
}

function initCornerHandles() {
  let activeIdx = -1;
  document.querySelectorAll(".corner-handle").forEach((handle) => {
    handle.addEventListener("pointerdown", (e) => {
      e.stopPropagation();
      activeIdx = parseInt(handle.dataset.idx, 10);
      handle.setPointerCapture(e.pointerId);
    });
    handle.addEventListener("pointermove", (e) => {
      if (activeIdx < 0) return;
      const r = $("imgRectifyRaw").getBoundingClientRect();
      if (r.width <= 0 || r.height <= 0) return;
      state.draftCorners[activeIdx] = [
        Math.max(0, Math.min(1, (e.clientX - r.left) / r.width)),
        Math.max(0, Math.min(1, (e.clientY - r.top) / r.height)),
      ];
      updateRectifyOverlay();
    });
    const done = () => { activeIdx = -1; };
    handle.addEventListener("pointerup", done);
    handle.addEventListener("pointercancel", done);
  });
}

// ---- Export Flow ----
async function startExport() {
  const a = api();
  if (!a || !state.media) return;
  $("doneCard").classList.add("hidden");
  $("tuningPopover").classList.add("hidden");
  $("btnTuningToggle").classList.remove("active");
  const res = await a.start_export(state.config);
  if (!res || !res.ok) return showToast((res && res.error) || "启动导出失败");

  $("btnExport").classList.add("hidden");
  $("progressBox").classList.remove("hidden");
  $("progFill").style.width = "0%";
  $("progPct").textContent = "0%";
  $("progMeta").textContent = "编码中…";
  pollExportStatus();
}

async function pollExportStatus() {
  const a = api();
  if (!a) return;
  const st = await a.get_export_status();
  if (st.running) {
    $("progFill").style.width = `${st.percent}%`;
    $("progPct").textContent = `${st.percent.toFixed(0)}%`;
    const eta = st.eta_s > 0 ? ` · ${Math.ceil(st.eta_s)}s` : "";
    $("progMeta").textContent = `${st.fps.toFixed(1)} fps${eta}`;
    setTimeout(pollExportStatus, 260);
    return;
  }

  $("progressBox").classList.add("hidden");
  if (st.error) {
    $("btnExport").classList.remove("hidden");
    return showToast(`导出失败：${st.error}`, 5500);
  }
  if (st.cancelled) {
    $("btnExport").classList.remove("hidden");
    return showToast("已取消导出");
  }
  if (st.done && st.result) {
    state.lastOutputPath = st.result.output_path;
    state.lastComparePath = st.result.compare_path || st.result.output_path;
    $("doneCard").classList.remove("hidden");
    showToast(`导出完成 · ${st.result.size_mb} MB（${st.result.wall_s}s）`);
  }
}

// ---- Wire Events ----
function bindEvents() {
  // Restore persisted theme
  try {
    const saved = localStorage.getItem("pmr_studio_theme");
    if (saved && THEME_LABELS[saved]) applyTheme(saved, false);
  } catch (_) {}

  // Frameless window controls
  $("btnWinMin").addEventListener("click", () => api() && api().win_minimize());
  $("btnWinMax").addEventListener("click", async () => {
    if (!api()) return;
    const res = await api().win_toggle_maximize();
    $("windowFrame").classList.toggle("maximized", !!(res && res.maximized));
  });
  $("btnWinClose").addEventListener("click", () => api() && api().win_close());

  // Native smooth Win32 HTCAPTION drag + Aero Snap on empty topbar area
  $("topbar").addEventListener("mousedown", (e) => {
    if (e.button !== 0 || e.detail > 1) return;
    if (e.target.closest("button, input, .mode-capsule")) return;
    if (api() && api().win_start_move) api().win_start_move();
  });

  // Double-click empty topbar toggles maximize
  $("topbar").addEventListener("dblclick", async (e) => {
    if (e.target.closest("button, .mode-capsule")) return;
    if (!api()) return;
    const res = await api().win_toggle_maximize();
    $("windowFrame").classList.toggle("maximized", !!(res && res.maximized));
  });

  // 8-way native frameless edge resize
  document.querySelectorAll(".resize-edge").forEach((el) => {
    el.addEventListener("mousedown", (e) => {
      if (e.button === 0 && api()) api().win_start_resize(el.dataset.edge);
    });
  });

  // Theme Popover
  $("btnThemeToggle").addEventListener("click", (e) => {
    e.stopPropagation();
    $("tuningPopover").classList.add("hidden");
    $("btnTuningToggle").classList.remove("active");
    $("themePopover").classList.toggle("hidden");
  });
  document.querySelectorAll(".theme-option").forEach((btn) => {
    btn.addEventListener("click", () => {
      applyTheme(btn.dataset.theme, true);
      $("themePopover").classList.add("hidden");
    });
  });

  // Tuning Popover
  $("btnTuningToggle").addEventListener("click", (e) => {
    e.stopPropagation();
    $("themePopover").classList.add("hidden");
    const willOpen = $("tuningPopover").classList.contains("hidden");
    $("tuningPopover").classList.toggle("hidden", !willOpen);
    $("btnTuningToggle").classList.toggle("active", willOpen);
  });

  // Dismiss popovers on outside click
  document.addEventListener("click", (e) => {
    if (!e.target.closest("#themePopover, #btnThemeToggle")) {
      $("themePopover").classList.add("hidden");
    }
    if (!e.target.closest("#tuningPopover, #btnTuningToggle")) {
      $("tuningPopover").classList.add("hidden");
      $("btnTuningToggle").classList.remove("active");
    }
  });

  // Media Open / Return Home
  $("btnOpenHero").addEventListener("click", openMediaDialog);
  $("heroVisual").addEventListener("click", openMediaDialog);
  $("btnOpenAgain").addEventListener("click", openMediaDialog);
  $("btnBackHome").addEventListener("click", returnToHome);

  // Drag overlay highlight
  const frame = $("windowFrame");
  let dragDepth = 0;
  window.addEventListener("dragenter", (e) => { e.preventDefault(); dragDepth++; frame.classList.add("drag-over"); });
  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("dragleave", () => { dragDepth = Math.max(0, dragDepth - 1); if (dragDepth === 0) frame.classList.remove("drag-over"); });
  window.addEventListener("drop", (e) => { e.preventDefault(); dragDepth = 0; frame.classList.remove("drag-over"); });

  // Mode capsule
  document.querySelectorAll("#modeCapsule .capsule-item").forEach((btn) => {
    btn.addEventListener("click", () => applyPreset(btn.dataset.preset));
  });

  // Tuning controls
  document.querySelectorAll("#modelSeg .seg-mini-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.config.model_mode = btn.dataset.model;
      state.config.preset = "custom";
      syncControlsFromConfig();
      schedulePreview(50);
    });
  });

  document.querySelectorAll("#scaleSeg .seg-mini-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.config.scale = parseFloat(btn.dataset.scale);
      state.config.preset = "custom";
      syncControlsFromConfig();
      schedulePreview(60);
    });
  });

  document.querySelectorAll("#lookSeg .seg-mini-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const k = btn.dataset.look;
      const f = LOOK_FILTERS[k];
      if (!f) return;
      state.config = { ...state.config, ...f, look_filter: k, finish_enabled: true, preset: "custom" };
      // Document scan look pairs best with v4_faithful to guarantee zero local white halo!
      if (k === "document") state.config.model_mode = "v4_faithful";
      syncControlsFromConfig();
      schedulePreview(50);
    });
  });

  const bindSlider = (id, key) => {
    $(id).addEventListener("input", (e) => {
      state.config[key] = parseFloat(e.target.value) / 100.0;
      state.config.preset = "custom";
      if (["exposure", "contrast", "warmth", "dehaze", "sharpness", "micro_contrast", "vibrance"].includes(key)) {
        state.config.look_filter = "none";
      }
      syncControlsFromConfig();
      schedulePreview(110);
    });
  };
  bindSlider("slChroma", "chroma_clean");
  bindSlider("slTone", "tone_anchor");
  bindSlider("slTemporal", "temporal_ema");
  bindSlider("slExposure", "exposure");
  bindSlider("slContrast", "contrast");
  bindSlider("slWarmth", "warmth");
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

  document.querySelectorAll("#crfSeg .seg-mini-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.config.crf = parseInt(btn.dataset.crf, 10);
      syncControlsFromConfig();
    });
  });

  // Bottom dock tools
  $("btnZoomToggle").addEventListener("click", () => {
    state.zoom100 = !state.zoom100;
    $("canvasViewport").classList.toggle("zoom-100", state.zoom100);
    $("btnZoomToggle").classList.toggle("active", state.zoom100);
  });

  $("btnCompareToggle").addEventListener("click", () => {
    state.config.export_compare = !state.config.export_compare;
    syncControlsFromConfig();
  });

  $("frameScrubber").addEventListener("input", (e) => {
    state.frameIdx = parseInt(e.target.value, 10);
    if (state.media) $("timeCur").textContent = fmtTime(state.frameIdx / Math.max(state.media.fps, 1));
    schedulePreview(140);
  });

  // Rectify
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

  // Export
  $("btnExport").addEventListener("click", startExport);
  $("btnCancel").addEventListener("click", () => api() && api().cancel_export());
  $("btnReveal").addEventListener("click", () => state.lastOutputPath && api() && api().reveal_in_explorer(state.lastOutputPath));
  $("btnPlay").addEventListener("click", () => {
    const target = state.lastComparePath || state.lastOutputPath;
    if (target && api()) api().open_with_default_player(target);
  });
  $("btnReExport").addEventListener("click", () => {
    $("doneCard").classList.add("hidden");
    $("btnExport").classList.remove("hidden");
  });

  initSplitSlider();
  initCornerHandles();
  syncControlsFromConfig();
}

window.addEventListener("DOMContentLoaded", bindEvents);
window.addEventListener("pywebviewready", () => {
  applyTheme(state.theme, false);
  pollInitState();
});
