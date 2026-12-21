const languageSelect = document.getElementById("language");
const textArea = document.getElementById("text");
const languageHelper = document.getElementById("textHelper");
const generateBtn = document.getElementById("generate");
const statusEl = document.getElementById("status");
const player = document.getElementById("player");
const downloadLink = document.getElementById("download");
const charCountEl = document.getElementById("charCount");
const clearTextBtn = document.getElementById("clearText");
const playPauseBtn = document.getElementById("playPause");
const seekInput = document.getElementById("seek");
const currentTimeEl = document.getElementById("currentTime");
const durationEl = document.getElementById("duration");
const volumeInput = document.getElementById("volume");
const muteBtn = document.getElementById("muteBtn");
const waveformCanvas = document.getElementById("waveform");
const waveformEmpty = document.getElementById("waveformEmpty");
const runtimeDot = document.getElementById("runtimeDot");
const runtimeText = document.getElementById("runtimeText");
const langCards = Array.from(document.querySelectorAll(".lang-card[data-lang]"));

const TELUGU_RE = /\p{Script=Telugu}/u;
const DEVANAGARI_RE = /\p{Script=Devanagari}/u;
const LATIN_RE = /\p{Script=Latin}/u;
const LETTER_RE = /\p{L}/u;
const DIGIT_RE = /\p{Nd}/u;
const SPACE_RE = /\s/u;
const ALLOWED_PUNCTUATION = new Set([".", ",", "?", "!"]);
// Standard Hindi sentence punctuation accepted by the UI and normalized by the
// backend to the official Vachik pipeline token.
const HINDI_ALLOWED_PUNCTUATION = new Set([".", ",", "?", "!", "\u0964", "\u0965"]);

const MAX_TEXT_CHARS = 500;
const LANGUAGE_HELPERS = {
  telugu: "Use Telugu script. Write numbers, dates and amounts as Telugu words.",
  hindi: "Use Devanagari script. Write numbers, dates and amounts as Hindi words.",
  english: "Use English text. Numbers, abbreviations and common symbols are spoken automatically.",
};
const LANGUAGE_PLACEHOLDERS = {
  telugu: "తెలుగులో వచనాన్ని ఇక్కడ నమోదు చేయండి...",
  hindi: "नमस्ते, कस्टमर केयर में आपका स्वागत है।",
  english: "Hello, how are you today?",
};
const LANGUAGE_DOWNLOAD_NAMES = {
  telugu: "vaaniflow-telugu.wav",
  hindi: "vaaniflow-hindi.wav",
  english: "vaaniflow-english.wav",
};

let currentAudioUrl = null;
let waveformPeaks = null;
let isSeeking = false;

function setStatus(message, type) {
  statusEl.textContent = message;
  statusEl.className = "status " + (type || "");
}

function updateCharCount() {
  const count = textArea.value.length;
  charCountEl.textContent = count + " / " + MAX_TEXT_CHARS + " chars";
  charCountEl.classList.toggle("is-near-limit", count > MAX_TEXT_CHARS - 40 && count <= MAX_TEXT_CHARS);
  charCountEl.classList.toggle("is-over-limit", count > MAX_TEXT_CHARS);
}

function formatTime(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) return "0:00";
  const whole = Math.floor(seconds);
  const m = Math.floor(whole / 60);
  const s = whole % 60;
  return m + ":" + String(s).padStart(2, "0");
}

function setRangeFill(input) {
  if (!input) return;
  const min = Number(input.min || 0);
  const max = Number(input.max || 100);
  const val = Number(input.value || 0);
  const pct = max > min ? ((val - min) / (max - min)) * 100 : 0;
  input.style.setProperty("--fill", pct + "%");
}

function validateTeluguText(text) {
  if (!text || !text.trim()) {
    return "Please enter some Telugu text to synthesize.";
  }

  for (const ch of text) {
    if (DIGIT_RE.test(ch)) {
      return "Numbers are not supported. Please write numbers, dates and amounts as Telugu words.";
    }
  }

  for (const ch of text) {
    if (LATIN_RE.test(ch)) {
      return "English/Latin letters are not supported. Please use Telugu script.";
    }
  }

  let hasTelugu = false;
  for (const ch of text) {
    if (TELUGU_RE.test(ch)) {
      hasTelugu = true;
      continue;
    }
    if (SPACE_RE.test(ch) || ALLOWED_PUNCTUATION.has(ch)) {
      continue;
    }
    if (LETTER_RE.test(ch)) {
      return "Only Telugu script is supported in this version. Please use Telugu characters.";
    }
    return "Some symbols are not supported. Please use Telugu script and ordinary punctuation (.,?!).";
  }

  if (!hasTelugu) {
    return "Please enter at least one Telugu character.";
  }

  return null;
}

function validateHindiText(text) {
  if (!text || !text.trim()) {
    return "Please enter some Hindi text to synthesize.";
  }

  for (const ch of text) {
    if (DIGIT_RE.test(ch)) {
      return "Numbers are not supported. Please write numbers, dates and amounts as Hindi words.";
    }
  }

  for (const ch of text) {
    if (LATIN_RE.test(ch)) {
      return "English/Latin letters are not supported. Please use Hindi script.";
    }
  }

  let hasHindi = false;
  for (const ch of text) {
    if (DEVANAGARI_RE.test(ch)) {
      // Danda/double danda are Devanagari punctuation, not Hindi letters.
      if (HINDI_ALLOWED_PUNCTUATION.has(ch)) {
        continue;
      }
      hasHindi = true;
      continue;
    }
    if (SPACE_RE.test(ch) || HINDI_ALLOWED_PUNCTUATION.has(ch)) {
      continue;
    }
    if (LETTER_RE.test(ch)) {
      return "Only Devanagari script is supported in this version. Please use Hindi characters.";
    }
    return "Some symbols are not supported. Please use Hindi script and ordinary punctuation (.,?!).";
  }

  if (!hasHindi) {
    return "Please enter at least one Hindi character.";
  }

  return null;
}

const ENGLISH_ALLOWED_SYMBOLS = new Set("&%@+$#=/:;°\"'()-");

function validateEnglishText(text) {
  if (!text || !text.trim()) {
    return "Please enter some English text to synthesize.";
  }
  if (text.length > MAX_TEXT_CHARS) {
    return "Text is too long. Maximum " + MAX_TEXT_CHARS + " characters allowed.";
  }

  for (const ch of text) {
    if (LATIN_RE.test(ch) || DIGIT_RE.test(ch) || SPACE_RE.test(ch) || ALLOWED_PUNCTUATION.has(ch) || ENGLISH_ALLOWED_SYMBOLS.has(ch)) {
      continue;
    }
    return "Some symbols are not supported. Please use English text, numbers and common punctuation.";
  }

  return null;
}

function validateText(text, language) {
  if (text && text.length > MAX_TEXT_CHARS) {
    return "Text is too long. Maximum " + MAX_TEXT_CHARS + " characters allowed.";
  }
  if (language === "hindi") {
    return validateHindiText(text);
  }
  if (language === "english") {
    return validateEnglishText(text);
  }
  return validateTeluguText(text);
}
function updateComposerForLanguage() {
  const language = languageSelect.value;
  if (languageHelper) {
    languageHelper.textContent = LANGUAGE_HELPERS[language] || LANGUAGE_HELPERS.telugu;
  }
  textArea.placeholder = LANGUAGE_PLACEHOLDERS[language] || LANGUAGE_PLACEHOLDERS.telugu;
  syncLanguageCards(language);
  if (downloadLink && !downloadLink.classList.contains("disabled")) {
    downloadLink.download = LANGUAGE_DOWNLOAD_NAMES[language] || LANGUAGE_DOWNLOAD_NAMES.telugu;
  }
}

function syncLanguageCards(language) {
  langCards.forEach((card) => {
    const selected = card.dataset.lang === language;
    card.classList.toggle("is-selected", selected);
    card.setAttribute("aria-checked", String(selected));
    card.tabIndex = selected ? 0 : -1;
  });
}

function setLanguage(language) {
  if (!language) return;
  languageSelect.value = language;
  updateComposerForLanguage();
}

function updateRuntimeStatus(state, message) {
  if (!runtimeDot || !runtimeText) return;
  runtimeDot.classList.remove("is-ready", "is-error");
  if (state === "ready") runtimeDot.classList.add("is-ready");
  if (state === "error") runtimeDot.classList.add("is-error");
  runtimeText.textContent = message;
}

async function loadRuntimeStatus() {
  try {
    const res = await fetch("/api/health");
    if (!res.ok) throw new Error("health check failed");
    const data = await res.json();
    if (data.tts_ready) {
      updateRuntimeStatus("ready", "Local engine ready");
    } else {
      const detail = data.pending ? "Local engine: " + data.pending : "Local engine unavailable";
      updateRuntimeStatus("error", detail);
    }
  } catch (_) {
    updateRuntimeStatus("error", "Local engine status unavailable");
  }
}

function updatePlayButton() {
  if (!playPauseBtn) return;
  const playing = !player.paused && !player.ended && player.currentTime > 0;
  playPauseBtn.classList.toggle("is-playing", playing);
  playPauseBtn.setAttribute("aria-label", playing ? "Pause audio" : "Play audio");
}

function updateSeekUI() {
  const duration = Number.isFinite(player.duration) ? player.duration : 0;
  const current = Number.isFinite(player.currentTime) ? player.currentTime : 0;
  if (seekInput) {
    const max = seekInput.max ? Number(seekInput.max) : 1000;
    seekInput.value = duration > 0 ? String(Math.round((current / duration) * max)) : "0";
    setRangeFill(seekInput);
  }
  if (currentTimeEl) currentTimeEl.textContent = formatTime(current);
  if (durationEl) durationEl.textContent = formatTime(duration);
  drawWaveform(current, duration);
}

function setPlayerEnabled(enabled) {
  if (playPauseBtn) playPauseBtn.disabled = !enabled;
  if (seekInput) seekInput.disabled = !enabled;
  if (muteBtn) muteBtn.disabled = !enabled;
  if (downloadLink) {
    downloadLink.classList.toggle("disabled", !enabled);
    downloadLink.setAttribute("aria-disabled", String(!enabled));
    if (!enabled) {
      downloadLink.removeAttribute("href");
      downloadLink.hidden = false;
    } else {
      downloadLink.hidden = false;
    }
  }
}

function resetPlayerUI() {
  if (seekInput) {
    seekInput.value = "0";
    setRangeFill(seekInput);
  }
  if (currentTimeEl) currentTimeEl.textContent = "0:00";
  if (durationEl) durationEl.textContent = "0:00";
  updatePlayButton();
  setPlayerEnabled(false);
  waveformPeaks = null;
  drawWaveform(0, 0);
  if (waveformEmpty) waveformEmpty.classList.remove("is-hidden");
}

function setLoading(isLoading) {
  generateBtn.disabled = isLoading;
  generateBtn.classList.toggle("is-loading", isLoading);
  const label = generateBtn.querySelector(".btn-label");
  if (label) label.textContent = isLoading ? "Generating..." : "Generate Speech";
}
function ensureCanvasSize(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const width = Math.max(300, Math.floor(rect.width * dpr));
  const height = Math.max(120, Math.floor(rect.height * dpr));
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  return { width, height, dpr };
}

function computePeaks(audioBuffer, barCount) {
  const data = audioBuffer.getChannelData(0);
  const total = data.length;
  const peaks = new Float32Array(barCount);
  const block = Math.max(1, Math.floor(total / barCount));
  for (let i = 0; i < barCount; i++) {
    const start = i * block;
    const end = Math.min(total, start + block);
    let sum = 0;
    let max = 0;
    let n = 0;
    for (let j = start; j < end; j += 4) { // stride for speed
      const v = Math.abs(data[j]);
      if (v > max) max = v;
      sum += v;
      n++;
    }
    // Mix RMS-ish and peak for a nice shape.
    const avg = n ? sum / n : 0;
    peaks[i] = Math.max(0.02, Math.min(1, avg * 1.8 + max * 0.6));
  }
  return peaks;
}

function drawIdleWaveform() {
  if (!waveformCanvas) return;
  const { width, height } = ensureCanvasSize(waveformCanvas);
  const ctx = waveformCanvas.getContext("2d");
  if (!ctx) return;
  ctx.clearRect(0, 0, width, height);

  const bars = 72;
  const gap = width * 0.004;
  const barW = (width - gap * (bars - 1)) / bars;
  const mid = height / 2;
  for (let i = 0; i < bars; i++) {
    const t = i / bars;
    const amp = 0.08 + 0.12 * (0.5 + 0.5 * Math.sin(t * Math.PI * 4)) + 0.04 * Math.sin(t * Math.PI * 13);
    const h = Math.max(3, amp * height * 0.35);
    const x = i * (barW + gap);
    ctx.fillStyle = "rgba(100, 116, 139, 0.35)";
    roundRect(ctx, x, mid - h, barW, h * 2, Math.min(3, barW / 2));
    ctx.fill();
  }
}

function drawWaveform(currentTime, duration) {
  if (!waveformCanvas) return;
  const { width, height } = ensureCanvasSize(waveformCanvas);
  const ctx = waveformCanvas.getContext("2d");
  if (!ctx) return;
  ctx.clearRect(0, 0, width, height);

  if (!waveformPeaks || !waveformPeaks.length) {
    drawIdleWaveform();
    return;
  }

  const bars = waveformPeaks.length;
  const gap = Math.max(1, width * 0.0025);
  const barW = Math.max(2, (width - gap * (bars - 1)) / bars);
  const mid = height / 2;
  const progress = duration > 0 ? Math.max(0, Math.min(1, currentTime / duration)) : 0;
  const playedBars = Math.floor(progress * bars);

  for (let i = 0; i < bars; i++) {
    const peak = waveformPeaks[i];
    const h = Math.max(3, peak * (height * 0.78));
    const x = i * (barW + gap);
    const y = mid - h / 2;

    if (i < playedBars) {
      const grad = ctx.createLinearGradient(0, y, 0, y + h);
      grad.addColorStop(0, "#a78bfa");
      grad.addColorStop(1, "#6366f1");
      ctx.fillStyle = grad;
    } else if (i === playedBars) {
      ctx.fillStyle = "#c4b5fd";
    } else {
      ctx.fillStyle = "rgba(129, 140, 248, 0.28)";
    }

    roundRect(ctx, x, y, barW, h, Math.min(4, barW / 2));
    ctx.fill();
  }

  // Playhead
  if (duration > 0) {
    const x = Math.min(width - 1, Math.max(0, progress * width));
    ctx.fillStyle = "rgba(224, 231, 255, 0.9)";
    ctx.fillRect(x - 1, 8, 2, height - 16);
  }
}

function roundRect(ctx, x, y, w, h, r) {
  const radius = Math.max(0, Math.min(r, w / 2, h / 2));
  ctx.beginPath();
  ctx.moveTo(x + radius, y);
  ctx.arcTo(x + w, y, x + w, y + h, radius);
  ctx.arcTo(x + w, y + h, x, y + h, radius);
  ctx.arcTo(x, y + h, x, y, radius);
  ctx.arcTo(x, y, x + w, y, radius);
  ctx.closePath();
}

async function buildWaveformFromBlob(blob) {
  waveformPeaks = null;
  if (waveformEmpty) waveformEmpty.classList.remove("is-hidden");
  drawWaveform(0, 0);

  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx) return;
  try {
    const arrayBuffer = await blob.arrayBuffer();
    const audioCtx = new AudioCtx();
    const audioBuffer = await audioCtx.decodeAudioData(arrayBuffer.slice(0));
    waveformPeaks = computePeaks(audioBuffer, 120);
    if (waveformEmpty) waveformEmpty.classList.add("is-hidden");
    drawWaveform(player.currentTime || 0, player.duration || audioBuffer.duration || 0);
    // Close to release resources; we only needed decoded data.
    audioCtx.close().catch(() => {});
  } catch (_) {
    // Keep player functional even if waveform decode fails.
    waveformPeaks = null;
    if (waveformEmpty) waveformEmpty.classList.remove("is-hidden");
    drawIdleWaveform();
  }
}
function clearAudio() {
  player.pause();
  player.removeAttribute("src");
  player.load();
  if (downloadLink) {
    downloadLink.removeAttribute("href");
    downloadLink.classList.add("disabled");
    downloadLink.setAttribute("aria-disabled", "true");
    downloadLink.hidden = false;
  }
  if (currentAudioUrl) {
    URL.revokeObjectURL(currentAudioUrl);
    currentAudioUrl = null;
  }
  resetPlayerUI();
}

function setAudioReady(blob, language) {
  currentAudioUrl = URL.createObjectURL(blob);
  player.src = currentAudioUrl;
  player.load();
  downloadLink.href = currentAudioUrl;
  downloadLink.download = LANGUAGE_DOWNLOAD_NAMES[language] || LANGUAGE_DOWNLOAD_NAMES.telugu;
  downloadLink.classList.remove("disabled");
  downloadLink.setAttribute("aria-disabled", "false");
  downloadLink.hidden = false;
  setPlayerEnabled(true);
  updateSeekUI();
  buildWaveformFromBlob(blob);
}

async function generateSpeech() {
  const text = textArea.value.trim();
  const language = languageSelect.value;

  if (!language) {
    setStatus("Please select a language.", "error");
    return;
  }

  const validationError = validateText(text, language);
  if (validationError) {
    setStatus(validationError, "error");
    return;
  }

  setLoading(true);
  setStatus("Generating speech...", "loading");
  clearAudio();

  try {
    const res = await fetch("/api/tts", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, language }),
    });

    if (!res.ok) {
      let detail = "Speech generation failed.";
      try {
        const data = await res.json();
        if (data && data.detail) detail = data.detail;
      } catch (_) {}
      if (res.status === 429) {
        detail = detail || "Too many requests. Please wait a moment and try again.";
      } else if (res.status === 503) {
        detail = detail || "The server is busy. Please try again in a moment.";
      }
      clearAudio();
      setStatus(detail, "error");
      return;
    }

    const blob = await res.blob();
    setAudioReady(blob, language);
    setStatus("Speech generated successfully.", "success");
    // The click gesture usually permits playback; ignore autoplay refusals.
    player.play().catch(() => {});
  } catch (err) {
    clearAudio();
    setStatus("Network error: " + err.message, "error");
  } finally {
    setLoading(false);
  }
}
async function loadLanguages() {
  try {
    const res = await fetch("/api/languages");
    if (!res.ok) return;
    const langs = await res.json();
    languageSelect.innerHTML = "";
    langs.forEach((l) => {
      const opt = document.createElement("option");
      opt.value = l.code;
      opt.textContent = l.enabled ? l.label : l.label + " (Coming soon)";
      opt.disabled = !l.enabled;
      languageSelect.appendChild(opt);
    });
    if (langs.some((l) => l.code === "telugu" && l.enabled)) {
      languageSelect.value = "telugu";
    }
  } catch (_) {
    // keep the static defaults
  }
  // Sync cards with whatever languages are available.
  const available = new Set(Array.from(languageSelect.options).map((o) => o.value));
  langCards.forEach((card) => {
    const lang = card.dataset.lang;
    const option = Array.from(languageSelect.options).find((o) => o.value === lang);
    const enabled = option ? !option.disabled : available.has(lang);
    card.disabled = !enabled;
    if (!enabled) {
      card.setAttribute("aria-disabled", "true");
      card.title = "Coming soon";
    } else {
      card.removeAttribute("aria-disabled");
      card.title = "";
    }
  });
  // If selected language became disabled, pick first enabled.
  const selectedOpt = languageSelect.options[languageSelect.selectedIndex];
  if (selectedOpt && selectedOpt.disabled) {
    const first = Array.from(languageSelect.options).find((o) => !o.disabled);
    if (first) languageSelect.value = first.value;
  }
  updateComposerForLanguage();
}

function bindEvents() {
  generateBtn.addEventListener("click", generateSpeech);

  textArea.addEventListener("input", () => {
    updateCharCount();
    if (statusEl.classList.contains("error")) {
      setStatus("", "");
    }
  });

  if (clearTextBtn) {
    clearTextBtn.addEventListener("click", () => {
      textArea.value = "";
      updateCharCount();
      textArea.focus();
      if (statusEl.classList.contains("error")) {
        setStatus("", "");
      }
    });
  }

  languageSelect.addEventListener("change", () => {
    updateComposerForLanguage();
  });

  langCards.forEach((card) => {
    card.addEventListener("click", () => {
      if (card.disabled) return;
      setLanguage(card.dataset.lang);
    });
    card.addEventListener("keydown", (e) => {
      if (e.key === " " || e.key === "Enter") {
        e.preventDefault();
        if (!card.disabled) setLanguage(card.dataset.lang);
      }
      // Arrow key navigation between cards
      if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        e.preventDefault();
        const enabledCards = langCards.filter((c) => !c.disabled);
        const idx = enabledCards.indexOf(card);
        if (idx === -1) return;
        const next = e.key === "ArrowRight"
          ? enabledCards[(idx + 1) % enabledCards.length]
          : enabledCards[(idx - 1 + enabledCards.length) % enabledCards.length];
        next.focus();
        setLanguage(next.dataset.lang);
      }
    });
  });

  if (playPauseBtn) {
    playPauseBtn.addEventListener("click", async () => {
      if (!player.src) return;
      if (player.paused || player.ended) {
        try { await player.play(); } catch (_) {}
      } else {
        player.pause();
      }
      updatePlayButton();
    });
  }

  player.addEventListener("play", updatePlayButton);
  player.addEventListener("pause", updatePlayButton);
  player.addEventListener("ended", () => {
    updatePlayButton();
    updateSeekUI();
  });
  player.addEventListener("loadedmetadata", updateSeekUI);
  player.addEventListener("durationchange", updateSeekUI);
  player.addEventListener("timeupdate", () => {
    if (!isSeeking) updateSeekUI();
  });

  if (seekInput) {
    seekInput.addEventListener("input", () => {
      isSeeking = true;
      const duration = Number.isFinite(player.duration) ? player.duration : 0;
      const max = Number(seekInput.max || 1000);
      const target = duration * (Number(seekInput.value) / max);
      if (currentTimeEl) currentTimeEl.textContent = formatTime(target);
      setRangeFill(seekInput);
      drawWaveform(target, duration);
    });
    seekInput.addEventListener("change", () => {
      const duration = Number.isFinite(player.duration) ? player.duration : 0;
      const max = Number(seekInput.max || 1000);
      player.currentTime = duration * (Number(seekInput.value) / max);
      isSeeking = false;
      updateSeekUI();
    });
  }

  if (volumeInput) {
    const applyVolume = () => {
      const v = Math.max(0, Math.min(100, Number(volumeInput.value))) / 100;
      player.volume = v;
      player.muted = v === 0;
      if (muteBtn) muteBtn.classList.toggle("is-muted", player.muted || v === 0);
      setRangeFill(volumeInput);
    };
    volumeInput.addEventListener("input", applyVolume);
    applyVolume();
  }

  if (muteBtn) {
    muteBtn.addEventListener("click", () => {
      if (!volumeInput) return;
      if (player.muted || Number(volumeInput.value) === 0) {
        player.muted = false;
        volumeInput.value = volumeInput.dataset.prevVolume || "90";
      } else {
        volumeInput.dataset.prevVolume = volumeInput.value;
        player.muted = true;
        volumeInput.value = "0";
      }
      const v = Math.max(0, Math.min(100, Number(volumeInput.value))) / 100;
      player.volume = v;
      muteBtn.classList.toggle("is-muted", player.muted || v === 0);
      setRangeFill(volumeInput);
    });
  }

  window.addEventListener("resize", () => {
    drawWaveform(player.currentTime || 0, player.duration || 0);
  });
}

async function init() {
  bindEvents();
  updateCharCount();
  resetPlayerUI();
  updateComposerForLanguage();
  await loadLanguages();
  loadRuntimeStatus();
}

init();
