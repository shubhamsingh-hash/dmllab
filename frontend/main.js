const API_BASE = "http://localhost:5000";

const $ = (sel) => document.querySelector(sel);

const modelWarningEl = $("#model-warning");
const dropZoneEl = $("#drop-zone");
const fileInputEl = $("#file-input");
const waveformEl = $("#waveform");
const fileInfoEl = $("#file-info");
const fileNameEl = $("#file-name");
const fileSizeEl = $("#file-size");

const uploadErrorEl = $("#upload-error");
const loadDemoBtn = $("#load-demo");
const analyzeBtn = $("#analyze-btn");

const sectionAnalysisEl = $("#section-analysis");
const arousalScoreEl = $("#arousal-score");
const valenceScoreEl = $("#valence-score");
const arousalFillEl = $("#arousal-fill");
const valenceFillEl = $("#valence-fill");
const transformPreviewEl = $("#transform-preview");

const compassDotEl = $("#compass-dot");

const emotionLabelEl = $("#emotion-label");
const emotionArousalEl = $("#emotion-arousal");
const emotionValenceEl = $("#emotion-valence");
const emotionDescriptorEl = $("#emotion-descriptor");

const sectionAudioEl = $("#section-audio");
const transformErrorEl = $("#transform-error");

const sectionRecommendEl = $("#section-recommendations");
const recommendErrorEl = $("#recommend-error");
const recommendListEl = $("#recommend-list");

const togglePlotsBtn = $("#toggle-plots");
const plotsAreaEl = $("#plots-area");
const plotsGridEl = $("#plots-grid");

let selectedFile = null;
let plotsLoaded = false;

const emotionColorMap = {
  "Sad/Depressed": "#5b9bd5",
  "Content/Calm": "#00c9a7",
  "Angry/Frustrated": "#e05c5c",
  "Excited/Happy": "#f4a535",
};

const emotionDescriptorMap = {
  "Sad/Depressed": "Low energy, negative affect",
  "Content/Calm": "Low energy, positive affect",
  "Angry/Frustrated": "High energy, negative affect",
  "Excited/Happy": "High energy, positive affect",
};

function clamp01(x) {
  return Math.max(0, Math.min(1, x));
}

function formatMB(bytes) {
  const mb = bytes / (1024 * 1024);
  return `${mb.toFixed(2)} MB`;
}

function formatTime(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) return "0:00";
  const m = Math.floor(seconds / 60);
  const s = Math.floor(seconds % 60);
  return `${m}:${String(s).padStart(2, "0")}`;
}

function formatPitch(pitch) {
  const sign = pitch >= 0 ? "+" : "−";
  const abs = Math.abs(pitch);
  return `${sign}${abs.toFixed(2)}st`;
}

function formatTempo(tempo) {
  return `×${Number(tempo).toFixed(2)}`;
}

function setError(el, msg) {
  if (!msg) {
    el.classList.add("hidden");
    el.textContent = "";
    return;
  }
  el.textContent = msg;
  el.classList.remove("hidden");
}

function hideAllResults() {
  sectionAnalysisEl.classList.add("hidden");
  sectionAudioEl.classList.add("hidden");
  sectionRecommendEl.classList.add("hidden");
  setError(transformErrorEl, "");
  setError(uploadErrorEl, "");
  setError(recommendErrorEl, "");
}

function setAnalyzeLoading(isLoading) {
  if (!isLoading) {
    analyzeBtn.disabled = !selectedFile;
    analyzeBtn.textContent = "Analyze Emotion";
    return;
  }
  analyzeBtn.disabled = true;
  analyzeBtn.innerHTML = `<span class="spinner" aria-hidden="true"></span>Analyzing…`;
}

function getEmotionBaseName(emotionLabel) {
  // Example: "Sad/Depressed 😢" => "Sad/Depressed"
  if (!emotionLabel) return "";
  return String(emotionLabel).split(" ")[0];
}

function renderSection3(analysis) {
  const arousal = clamp01(analysis.arousal);
  const valence = clamp01(analysis.valence);

  arousalScoreEl.textContent = arousal.toFixed(2);
  valenceScoreEl.textContent = valence.toFixed(2);

  // Animate fills from 0 -> target.
  arousalFillEl.style.width = "0%";
  valenceFillEl.style.width = "0%";
  requestAnimationFrame(() => {
    arousalFillEl.style.width = `${arousal * 100}%`;
    valenceFillEl.style.width = `${valence * 100}%`;
  });

  const ampPitch = analysis.amplified_params.pitch;
  const ampTempo = analysis.amplified_params.tempo;
  const invPitch = analysis.inverted_params.pitch;
  const invTempo = analysis.inverted_params.tempo;

  transformPreviewEl.textContent =
    `Amplified  →  Pitch ${formatPitch(ampPitch)} · Tempo ${formatTempo(ampTempo)}\n` +
    `Inverted   →  Pitch ${formatPitch(invPitch)} · Tempo ${formatTempo(invTempo)}`;

  const emotionBase = getEmotionBaseName(analysis.emotion_label);
  const dotColor = emotionColorMap[emotionBase] || "#00c9a7";

  // Compass placement.
  const cx = valence * 260 + 10;
  const cy = (1 - arousal) * 260 + 10;
  compassDotEl.setAttribute("cx", String(cx));
  compassDotEl.setAttribute("cy", String(cy));
  compassDotEl.setAttribute("fill", dotColor);

  compassDotEl.classList.remove("animate");
  // Force reflow to restart animation reliably.
  // eslint-disable-next-line no-unused-expressions
  compassDotEl.offsetHeight;
  compassDotEl.classList.add("animate");

  emotionLabelEl.textContent = analysis.emotion_label;
  emotionLabelEl.style.color = dotColor;

  emotionArousalEl.textContent = arousal.toFixed(2);
  emotionValenceEl.textContent = valence.toFixed(2);
  emotionDescriptorEl.textContent = emotionDescriptorMap[emotionBase] || "—";

  sectionAnalysisEl.classList.remove("hidden");
  sectionAnalysisEl.classList.add("reveal");
}

function setCardsLoading(isLoading) {
  const cardIds = ["card-original", "card-amplified", "card-inverted"];
  for (const id of cardIds) {
    const card = document.getElementById(id);
    if (!card) continue;
    if (isLoading) card.classList.add("loading");
    else card.classList.remove("loading");
  }

  const playButtons = document.querySelectorAll(".play-btn");
  const seekInputs = document.querySelectorAll("input.seek");
  for (const btn of playButtons) btn.disabled = isLoading;
  for (const seek of seekInputs) seek.disabled = isLoading;
}

function setButtonState(playBtn, isPlaying) {
  const icons = playBtn.querySelectorAll("svg.icon");
  if (!icons || icons.length < 2) return;
  const playIcon = icons[0];
  const pauseIcon = icons[1];
  if (isPlaying) {
    playIcon.classList.add("hidden");
    pauseIcon.classList.remove("hidden");
  } else {
    playIcon.classList.remove("hidden");
    pauseIcon.classList.add("hidden");
  }
}

function setupAudioPlayer(playerKey) {
  const audioEl = document.getElementById(`audio-${playerKey}`);
  const playBtn = document.querySelector(`button.play-btn[data-play="${playerKey}"]`);
  const seekEl = document.querySelector(`.player[data-player="${playerKey}"] input.seek`);
  const timeEl = document.querySelector(`.time[data-time="${playerKey}"]`);

  if (!audioEl || !playBtn || !seekEl || !timeEl) return;

  playBtn.disabled = true;
  seekEl.disabled = true;

  function syncTime() {
    const duration = audioEl.duration;
    const current = audioEl.currentTime;
    if (!Number.isFinite(duration) || duration <= 0) return;

    timeEl.textContent = `${formatTime(current)} / ${formatTime(duration)}`;
    seekEl.value = String(clamp01(current / duration));
  }

  audioEl.addEventListener("timeupdate", syncTime);
  audioEl.addEventListener("loadedmetadata", syncTime);

  seekEl.addEventListener("input", () => {
    const duration = audioEl.duration;
    if (!Number.isFinite(duration) || duration <= 0) return;
    const ratio = Number(seekEl.value);
    audioEl.currentTime = ratio * duration;
  });

  audioEl.addEventListener("play", () => setButtonState(playBtn, true));
  audioEl.addEventListener("pause", () => setButtonState(playBtn, false));
  audioEl.addEventListener("ended", () => setButtonState(playBtn, false));

  playBtn.addEventListener("click", async () => {
    try {
      if (audioEl.paused) {
        await audioEl.play();
      } else {
        audioEl.pause();
      }
    } catch (e) {
      // Show a visible error somewhere relevant.
      setError(transformErrorEl, "Audio playback failed. Try re-uploading.");
    }
  });
}

function renderPills(containerId, pills) {
  const el = document.getElementById(containerId);
  if (!el) return;
  el.innerHTML = "";
  for (const text of pills) {
    const pill = document.createElement("div");
    pill.className = "pill";
    pill.textContent = text;
    el.appendChild(pill);
  }
}

function enablePlayer(playerKey) {
  const audioEl = document.getElementById(`audio-${playerKey}`);
  const playBtn = document.querySelector(`button.play-btn[data-play="${playerKey}"]`);
  const seekEl = document.querySelector(`.player[data-player="${playerKey}"] input.seek`);
  if (!audioEl || !playBtn || !seekEl) return;
  playBtn.disabled = false;
  seekEl.disabled = false;
}

function renderSection4(transform) {
  sectionAudioEl.classList.remove("hidden");
  sectionAudioEl.classList.add("reveal");
  transformErrorEl.classList.add("hidden");

  const originalUrl = `${API_BASE}${transform.original_url}`;
  const ampUrl = `${API_BASE}${transform.amplified_url}`;
  const invUrl = `${API_BASE}${transform.inverted_url}`;

  const ampPitch = transform.amplified_params.pitch;
  const ampTempo = transform.amplified_params.tempo;
  const invPitch = transform.inverted_params.pitch;
  const invTempo = transform.inverted_params.tempo;

  const audioOriginal = $("#audio-original");
  const audioAmplified = $("#audio-amplified");
  const audioInverted = $("#audio-inverted");

  audioOriginal.src = originalUrl;
  audioAmplified.src = ampUrl;
  audioInverted.src = invUrl;

  renderPills("pills-original", ["No transformation"]);
  renderPills("pills-amplified", [`Pitch ${formatPitch(ampPitch)}`, `Tempo ${formatTempo(ampTempo)}`]);
  renderPills("pills-inverted", [`Pitch ${formatPitch(invPitch)}`, `Tempo ${formatTempo(invTempo)}`]);

  // Enable controls after setting src.
  enablePlayer("original");
  enablePlayer("amplified");
  enablePlayer("inverted");

  setCardsLoading(false);
}

function renderRecommendations(response) {
  sectionRecommendEl.classList.remove("hidden");
  recommendListEl.innerHTML = "";

  const recommendations = response.recommendations || [];
  const fillsToAnimate = [];

  recommendations.forEach((row, idx) => {
    const rank = row.rank ?? idx + 1;
    const title = row.title ?? "";
    const ar = Number(row.arousal).toFixed(2);
    const va = Number(row.valence).toFixed(2);
    const simPct = Number(row.similarity_pct);

    let color = "#6b7280";
    if (simPct >= 90) color = "#00c9a7";
    else if (simPct >= 70) color = "#f4a535";

    const recRow = document.createElement("div");
    recRow.className = "rec-row";
    recRow.style.setProperty("--i", String(idx));

    const rankEl = document.createElement("div");
    rankEl.className = "rec-rank";
    rankEl.textContent = `#${rank}`;

    const mainEl = document.createElement("div");
    mainEl.className = "rec-main";

    const titleEl = document.createElement("div");
    titleEl.className = "rec-title-2";
    titleEl.textContent = title;

    const metricsEl = document.createElement("div");
    metricsEl.className = "rec-metrics";

    const avEl = document.createElement("div");
    avEl.className = "rec-a-v";
    avEl.textContent = `A: ${ar}  V: ${va}`;

    const simLabelEl = document.createElement("div");
    simLabelEl.className = "rec-simlabel";
    simLabelEl.textContent = `${simPct.toFixed(1)}%`;

    metricsEl.appendChild(avEl);
    metricsEl.appendChild(simLabelEl);

    const simBarEl = document.createElement("div");
    simBarEl.className = "sim-bar";

    const fillEl = document.createElement("div");
    fillEl.className = "sim-fill";
    fillEl.style.background = color;
    fillEl.style.width = "0%";

    simBarEl.appendChild(fillEl);

    mainEl.appendChild(titleEl);
    mainEl.appendChild(metricsEl);
    mainEl.appendChild(simBarEl);

    recRow.appendChild(rankEl);
    recRow.appendChild(mainEl);

    recommendListEl.appendChild(recRow);
    fillsToAnimate.push({ fillEl, pct: simPct });
  });

  requestAnimationFrame(() => {
    for (const item of fillsToAnimate) {
      item.fillEl.style.width = `${item.pct}%`;
    }
  });
}

async function apiStatus() {
  const res = await fetch(`${API_BASE}/api/status`);
  if (!res.ok) return { model_loaded: true };
  return await res.json();
}

async function runAnalysisChain(file) {
  hideAllResults();
  setAnalyzeLoading(true);

  loadDemoBtn.disabled = true;
  analyzeBtn.disabled = true;

  let stage = "analyze"; // analyze | transform | recommend

  try {
    const formData = new FormData();
    formData.append("audio", file);

    const analyzeRes = await fetch(`${API_BASE}/api/analyze`, {
      method: "POST",
      body: formData,
    });

    const analyzeJson = await analyzeRes.json().catch(() => ({}));
    if (!analyzeRes.ok) {
      throw new Error(analyzeJson.error || "Analyze failed.");
    }

    renderSection3(analyzeJson);

    // Transform
    stage = "transform";
    setCardsLoading(true);
    sectionAudioEl.classList.remove("hidden");
    sectionAudioEl.classList.add("reveal");
    setError(transformErrorEl, "");

    const transformPayload = {
      session_id: analyzeJson.session_id,
      arousal: analyzeJson.arousal,
      valence: analyzeJson.valence,
    };

    const transformRes = await fetch(`${API_BASE}/api/transform`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(transformPayload),
    });

    const transformJson = await transformRes.json().catch(() => ({}));
    if (!transformRes.ok) {
      throw new Error(transformJson.error || "Transform failed.");
    }

    renderSection4(transformJson);

    // Recommend
    stage = "recommend";
    setError(recommendErrorEl, "");
    const recommendRes = await fetch(`${API_BASE}/api/recommend`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        arousal: analyzeJson.arousal,
        valence: analyzeJson.valence,
      }),
    });

    const recommendJson = await recommendRes.json().catch(() => ({}));
    if (!recommendRes.ok) {
      throw new Error(recommendJson.error || "Recommend failed.");
    }

    renderRecommendations(recommendJson);
    recommendErrorEl.classList.add("hidden");
  } catch (err) {
    if (stage === "analyze") {
      setError(uploadErrorEl, String(err && err.message ? err.message : err) || "Analyze failed.");
    } else if (stage === "transform") {
      setCardsLoading(false);
      setError(transformErrorEl, "Audio transformation failed. Try re-uploading.");
    } else if (stage === "recommend") {
      setCardsLoading(false);
      setError(recommendErrorEl, "Recommendations unavailable — dataset CSV missing.");
      sectionRecommendEl.classList.remove("hidden");
    } else {
      setError(uploadErrorEl, String(err && err.message ? err.message : err) || "Something went wrong.");
    }
  } finally {
    setAnalyzeLoading(false);
    loadDemoBtn.disabled = false;
    analyzeBtn.disabled = !selectedFile;
  }
}

async function loadDemo() {
  setError(uploadErrorEl, "");
  setAnalyzeLoading(true);

  loadDemoBtn.disabled = true;
  analyzeBtn.disabled = true;

  try {
    const res = await fetch(`${API_BASE}/outputs/test_sample.wav`);
    if (!res.ok) throw new Error("Could not load demo file.");
    const blob = await res.blob();

    const file = new File([blob], "test_sample.wav", { type: blob.type || "audio/wav" });
    await runAnalysisChain(file);
  } catch (err) {
    setError(uploadErrorEl, "Could not load demo file.");
  } finally {
    setAnalyzeLoading(false);
    loadDemoBtn.disabled = false;
    analyzeBtn.disabled = !selectedFile;
  }
}

function setSelectedFile(file) {
  selectedFile = file;
  uploadErrorEl.classList.add("hidden");

  const ext = file.name.split(".").pop().toLowerCase();
  const allowed = new Set(["mp3", "wav", "m4a", "flac"]);
  if (!allowed.has(ext)) {
    selectedFile = null;
    setError(uploadErrorEl, "Unsupported format. Use MP3, WAV, M4A, or FLAC.");
    analyzeBtn.disabled = true;
    waveformEl.classList.remove("hidden");
    fileInfoEl.classList.add("hidden");
    return;
  }

  fileNameEl.textContent = file.name;
  fileSizeEl.textContent = formatMB(file.size || 0);
  waveformEl.classList.add("hidden");
  fileInfoEl.classList.remove("hidden");
  analyzeBtn.disabled = false;
}

function wireUploadHandlers() {
  dropZoneEl.addEventListener("click", () => fileInputEl.click());

  dropZoneEl.addEventListener("dragenter", () => dropZoneEl.classList.add("dragover"));
  dropZoneEl.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZoneEl.classList.add("dragover");
  });
  dropZoneEl.addEventListener("dragleave", () => dropZoneEl.classList.remove("dragover"));
  dropZoneEl.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZoneEl.classList.remove("dragover");
    const file = e.dataTransfer && e.dataTransfer.files ? e.dataTransfer.files[0] : null;
    if (file) setSelectedFile(file);
  });

  fileInputEl.addEventListener("change", () => {
    const file = fileInputEl.files && fileInputEl.files[0] ? fileInputEl.files[0] : null;
    if (file) setSelectedFile(file);
  });
}

function wirePlotsHandlers() {
  togglePlotsBtn.addEventListener("click", async () => {
    const opening = plotsAreaEl.classList.contains("hidden");
    if (opening) {
      plotsAreaEl.classList.remove("hidden");
      togglePlotsBtn.classList.add("open");

      if (!plotsLoaded) {
        plotsLoaded = true;
        try {
          const res = await fetch(`${API_BASE}/api/plots`);
          const json = await res.json();
          const plots = json.plots || [];
          plotsGridEl.innerHTML = "";
          for (const p of plots) {
            const plotEl = document.createElement("div");
            plotEl.className = "plot";

            const img = document.createElement("img");
            img.src = `${API_BASE}${p.url}`;
            img.alt = p.name;

            const label = document.createElement("div");
            label.className = "plot-label";
            label.textContent = p.name;

            plotEl.appendChild(img);
            plotEl.appendChild(label);
            plotsGridEl.appendChild(plotEl);
          }
        } catch (e) {
          plotsGridEl.innerHTML = "";
          const errEl = document.createElement("div");
          errEl.className = "error";
          errEl.textContent = "Could not load plots.";
          plotsGridEl.appendChild(errEl);
        }
      }
    } else {
      plotsAreaEl.classList.add("hidden");
      togglePlotsBtn.classList.remove("open");
    }
  });
}

async function init() {
  wireUploadHandlers();
  wirePlotsHandlers();

  setupAudioPlayer("original");
  setupAudioPlayer("amplified");
  setupAudioPlayer("inverted");

  loadDemoBtn.addEventListener("click", () => loadDemo());
  analyzeBtn.addEventListener("click", async () => {
    if (!selectedFile) return;
    await runAnalysisChain(selectedFile);
  });

  try {
    const status = await apiStatus();
    if (!status.model_loaded) modelWarningEl.classList.remove("hidden");
  } catch {
    // Keep UI usable even if status fails.
    modelWarningEl.classList.remove("hidden");
  }
}

document.addEventListener("DOMContentLoaded", init);

