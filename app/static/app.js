const languageSelect = document.getElementById("language");
const textArea = document.getElementById("text");
const languageHelper = document.getElementById("textHelper");
const generateBtn = document.getElementById("generate");
const statusEl = document.getElementById("status");
const player = document.getElementById("player");
const downloadLink = document.getElementById("download");

const TELUGU_RE = /\p{Script=Telugu}/u;
const DEVANAGARI_RE = /\p{Script=Devanagari}/u;
const LATIN_RE = /\p{Script=Latin}/u;
const LETTER_RE = /\p{L}/u;
const DIGIT_RE = /\p{Nd}/u;
const SPACE_RE = /\s/u;
const ALLOWED_PUNCTUATION = new Set([".", ",", "?", "!"]);

const LANGUAGE_HELPERS = {
  telugu: "Use Telugu script. Write numbers, dates and amounts as Telugu words.",
  hindi: "Use Devanagari script. Write numbers, dates and amounts as Hindi words.",
};
const LANGUAGE_PLACEHOLDERS = {
  telugu: "తెలుగులో వచనాన్ని ఇక్కడ నమోదు చేయండి...",
  hindi: "नमस्ते, कस्टमर केयर में आपका स्वागत है?",
};
const LANGUAGE_DOWNLOAD_NAMES = {
  telugu: "vaaniflow-telugu.wav",
  hindi: "vaaniflow-hindi.wav",
};

function setStatus(message, type) {
  statusEl.textContent = message;
  statusEl.className = "status " + (type || "");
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
      hasHindi = true;
      continue;
    }
    if (SPACE_RE.test(ch) || ALLOWED_PUNCTUATION.has(ch)) {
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

function validateText(text, language) {
  if (language === "hindi") {
    return validateHindiText(text);
  }
  return validateTeluguText(text);
}

function updateComposerForLanguage() {
  const language = languageSelect.value;
  if (languageHelper) {
    languageHelper.textContent = LANGUAGE_HELPERS[language] || LANGUAGE_HELPERS.telugu;
  }
  textArea.placeholder = LANGUAGE_PLACEHOLDERS[language] || LANGUAGE_PLACEHOLDERS.telugu;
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
  } catch (e) {
    // keep the static defaults
  }
}

textArea.addEventListener("input", () => {
  if (statusEl.classList.contains("error")) {
    setStatus("", "");
  }
});

let currentAudioUrl = null;

function clearAudio() {
  player.pause();
  player.removeAttribute("src");
  player.load();
  downloadLink.removeAttribute("href");
  downloadLink.hidden = true;
  if (currentAudioUrl) {
    URL.revokeObjectURL(currentAudioUrl);
    currentAudioUrl = null;
  }
}

generateBtn.addEventListener("click", async () => {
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

  generateBtn.disabled = true;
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
      setStatus(detail, "error");
      return;
    }

    const blob = await res.blob();
    currentAudioUrl = URL.createObjectURL(blob);
    player.src = currentAudioUrl;
    player.load();
    downloadLink.href = currentAudioUrl;
    downloadLink.download = LANGUAGE_DOWNLOAD_NAMES[language] || LANGUAGE_DOWNLOAD_NAMES.telugu;
    downloadLink.hidden = false;
    setStatus("Speech generated successfully.", "success");
    // The click gesture usually permits playback; ignore autoplay refusals.
    player.play().catch(() => {});
  } catch (err) {
    setStatus("Network error: " + err.message, "error");
  } finally {
    generateBtn.disabled = false;
  }
});

loadLanguages();
languageSelect.addEventListener("change", () => {
  updateComposerForLanguage();
});
