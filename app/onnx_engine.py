"""Direct ONNX inference for the Vachik Spanda Telugu call-centre 5M model.

The official model repository publishes four ONNX graphs, ``config.json`` and
``tokenizer.json``.  The official ``vachik`` Python package is not available in
this environment, so this module runs the graphs directly with ``onnxruntime``
and NumPy.

The runtime follows the publicly documented PiVo reference architecture
(Apache-2.0), which the model card names as the source of the runtime design:

    text tokens -> encoder -> duration expansion
                -> causal feature decoder with a key/value cache
                -> FARGAN conditioning network -> FARGAN vocoder step
                -> de-emphasis -> 16 kHz PCM

This module is deliberately standalone.  It is not imported by the FastAPI app
and does not change the existing ``TTSService.generate`` behaviour.
"""

from __future__ import annotations

import io
import math
import os
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from app.telugu_g2p import (
    PhoneTable,
    TELUGU_MODEL_ID,
    TeluguG2PError,
    load_phone_table,
    text_to_token_ids,
)

MODEL_FILES: Tuple[str, ...] = (
    "encoder.onnx",
    "decoder.onnx",
    "conditioning.onnx",
    "vocoder_step.onnx",
    "config.json",
    "tokenizer.json",
)

# The PiVo reference runtime uses 16-frame decoder chunks.  Chunking is only a
# speed/cache-size choice: the decoder is causal and keeps its key/value cache,
# so the produced features do not depend on the chunk size.
DEFAULT_DECODER_CHUNK_FRAMES = 16

# The PiVo reference runtime de-emphasises with this fixed coefficient.  The
# official Vachik config.json does not carry it.
DEEMPHASIS_COEFFICIENT = 0.85

# Frame rate is 100 frames per second for every Spanda model in the series.
FRAMES_PER_SECOND = 100

# Vachik tokenizer special IDs.  ``skip_ids`` are validated against the
# official tokenizer when the phone table is loaded.
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
SPACE_ID = 3
PUNCTUATION_IDS = frozenset({4, 5, 6, 7})

# Natural English phrasing: a comma is a short breath, a full stop is longer,
# and a question or exclamation gets a little more separation.  Values are in
# 10 ms decoder frames, relative to the model's config ``pause_floor``.
PUNCTUATION_PAUSE_EXTRA = {4: 0, 5: 3, 6: 4, 7: 4}

# ``feat_sharpen`` records per-feature cepstral sharpening amounts, but the
# official runtime is not published.  The public PiVo reference feeds decoder
# features to the vocoder unchanged, and the official Telugu samples' loudness
# and peak levels match that path; scaling by ``1 + amount`` raises RMS by about
# 40 %, which contradicts the samples.  The default is therefore ``none``, and
# the experimental ``one_plus`` mode is kept only for later listening tests.
FEAT_SHARPEN_NONE = "none"
FEAT_SHARPEN_ONE_PLUS = "one_plus"
FEAT_SHARPEN_VAANIX_BLEND = "vaanix_blend"
# The official Viswam ``vachik`` runtime applies a per-band sharpening with a
# five-frame mean window to the first 18 decoder features.
FEAT_SHARPEN_OFFICIAL = "official"

# Sentinel used by public synthesis helpers: resolve the mode from the model's
# processing policy.  Telugu/Hindi resolve to ``none``; English resolves to
# ``vaanix_blend``.  Callers can still pass an explicit mode.
FEAT_SHARPEN_AUTO = "auto"

ENGLISH_MODEL_ID = "viswamaicoe/vachik-spanda-english-5M"
ENGLISH_PHONE_COUNT = 90
ENGLISH_SPOKEN_IDS = tuple(range(8, 88))
ENGLISH_SKIP_IDS = tuple(range(1, 8))
ENGLISH_STRESS_IDS = (88, 89)

DURATION_VAANIFLOW = "vaaniflow"
DURATION_VAANIX = "vaanix"

PHASE_VAANIFLOW = "vaaniflow_phase"
PHASE_VAANIX_ZEROS = "vaanix_zeros"

PERIOD_VAANIFLOW = "vaaniflow_period"
PERIOD_VAANIX = "vaanix_period"

VOCODER_VAANIFLOW_CONTEXT = "vaaniflow_frame_context"
VOCODER_VAANIX_FULL = "vaanix_full_conditioning"


class OnnxEngineError(RuntimeError):
    """Raised when the model cannot be loaded or inference cannot proceed."""


@dataclass(frozen=True)
class EnglishPhoneTable:
    """The official 90-phone English Vachik Spanda tokenizer inventory."""

    phones: Tuple[str, ...]
    phone_to_id: Mapping[str, int]
    spoken_ids: Tuple[int, ...]
    skip_ids: Tuple[int, ...]
    stress_ids: Tuple[int, ...]

    def id_for(self, phone: str) -> int:
        try:
            return self.phone_to_id[phone]
        except KeyError as exc:
            raise OnnxEngineError(
                f"Phone {phone!r} is not present in the official English tokenizer."
            ) from exc


@dataclass(frozen=True)
class ProcessingPolicy:
    """Language-specific host-side DSP rules around the shared ONNX graphs."""

    duration_mode: str
    feat_sharpen_mode: str
    apply_deemphasis: bool
    peak_normalize: bool
    enforce_pause_floor: bool
    phase_mode: str
    period_mode: str
    vocoder_mode: str
    # English-only intelligibility polish.  False for Telugu/Hindi so their
    # waveform path stays byte-for-byte identical to the pre-English runtime.
    english_polish: bool = False
    # Conservative English-only artifact repair (localized de-click).  Disabled
    # for Telugu/Hindi to keep their waveform path unchanged.
    english_declick: bool = False


# All three Spanda voices use the same official inference pipeline.  Values
# such as pause_floor, edge_token_frames and feat_sharpen come from each
# model's own config.json, so model-specific settings are preserved without
# forcing incompatible host-side policies.
VAANIFLOW_POLICY = ProcessingPolicy(
    duration_mode=DURATION_VAANIFLOW,
    feat_sharpen_mode=FEAT_SHARPEN_OFFICIAL,
    apply_deemphasis=True,
    peak_normalize=False,
    enforce_pause_floor=True,
    phase_mode=PHASE_VAANIFLOW,
    period_mode=PERIOD_VAANIFLOW,
    vocoder_mode=VOCODER_VAANIFLOW_CONTEXT,
    english_polish=False,
    english_declick=False,
)

# English uses the same official inference pipeline plus a conservative,
# localized post-vocoder de-click repair for vocoder crackle artifacts.
VAANIX_ENGLISH_POLICY = ProcessingPolicy(
    duration_mode=DURATION_VAANIFLOW,
    feat_sharpen_mode=FEAT_SHARPEN_OFFICIAL,
    apply_deemphasis=True,
    peak_normalize=False,
    enforce_pause_floor=True,
    phase_mode=PHASE_VAANIFLOW,
    period_mode=PERIOD_VAANIFLOW,
    vocoder_mode=VOCODER_VAANIFLOW_CONTEXT,
    english_polish=False,
    english_declick=True,
)


@dataclass(frozen=True)
class ModelConfig:
    """Validated subset of the official ``config.json``."""

    name: str
    model_type: str
    language: str
    sample_rate: int
    width: int
    heads: int
    kv_heads: int
    feature_dim: int
    decoder_layers: int
    vocab_size: int
    n_voices: int
    max_token_frames: int
    max_utterance_frames: int
    edge_token_frames: bool
    pause_floor: int
    voices: Tuple[str, ...]
    feat_sharpen: np.ndarray

    @property
    def head_dim(self) -> int:
        return self.width // self.heads

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "ModelConfig":
        if data.get("model_type") != "vachik-spanda":
            raise OnnxEngineError(
                "Unsupported model_type; expected 'vachik-spanda'."
            )

        architecture = data.get("architecture")
        if not isinstance(architecture, dict):
            raise OnnxEngineError("config.json is missing its architecture block.")

        def integer(key: str, *, minimum: int = 1) -> int:
            value = architecture.get(key)
            if not isinstance(value, int) or isinstance(value, bool):
                raise OnnxEngineError(f"architecture.{key} must be an integer.")
            if value < minimum:
                raise OnnxEngineError(
                    f"architecture.{key} must be at least {minimum}."
                )
            return value

        sample_rate = data.get("sample_rate")
        if sample_rate != 16000:
            raise OnnxEngineError(
                f"Unsupported sample_rate {sample_rate!r}; expected 16000."
            )

        width = integer("width")
        heads = integer("heads")
        kv_heads = integer("kv_heads")
        if width % heads:
            raise OnnxEngineError("architecture.width must be divisible by heads.")
        if heads % kv_heads:
            raise OnnxEngineError(
                "architecture.heads must be divisible by kv_heads."
            )

        voices = data.get("voices")
        if not isinstance(voices, list) or not voices or not all(
            isinstance(voice, str) for voice in voices
        ):
            raise OnnxEngineError("config.json has an invalid 'voices' list.")

        raw_sharpen = data.get("feat_sharpen")
        feature_dim = integer("feature_dim")
        if (
            not isinstance(raw_sharpen, list)
            or len(raw_sharpen) != feature_dim
            or not all(
                isinstance(value, (int, float)) and not isinstance(value, bool)
                for value in raw_sharpen
            )
        ):
            raise OnnxEngineError(
                "config.json 'feat_sharpen' must contain one number per feature."
            )

        pause_floor = data.get("pause_floor")
        if not isinstance(pause_floor, int) or isinstance(pause_floor, bool) or pause_floor < 0:
            raise OnnxEngineError("config.json 'pause_floor' must be a nonnegative integer.")

        edge_token_frames = architecture.get("edge_token_frames")
        if not isinstance(edge_token_frames, bool):
            raise OnnxEngineError(
                "architecture.edge_token_frames must be a boolean."
            )

        return cls(
            name=str(data.get("name", "")),
            model_type=str(data["model_type"]),
            language=str(data.get("language", "te")),
            sample_rate=int(sample_rate),
            width=width,
            heads=heads,
            kv_heads=kv_heads,
            feature_dim=feature_dim,
            decoder_layers=integer("decoder_layers"),
            vocab_size=integer("vocab_size"),
            n_voices=integer("n_voices"),
            max_token_frames=integer("max_token_frames"),
            max_utterance_frames=integer("max_utterance_frames"),
            edge_token_frames=edge_token_frames,
            pause_floor=pause_floor,
            voices=tuple(voices),
            feat_sharpen=np.asarray(raw_sharpen, dtype=np.float32),
        )


@dataclass(frozen=True)
class PreparedUtterance:
    """Everything produced before the streaming decoder starts."""

    text: str
    token_ids: Tuple[int, ...]
    tokens: np.ndarray
    encoded: np.ndarray
    log_durations: np.ndarray
    durations: np.ndarray
    expanded: np.ndarray

    @property
    def total_frames(self) -> int:
        return int(self.expanded.shape[1])


def _telugu_token_ids(
    text: str, table: PhoneTable | EnglishPhoneTable
) -> List[int]:
    """Default Telugu text-to-token adapter used by the engine."""

    return text_to_token_ids(text, table)


def load_english_phone_table(path: str | Path) -> EnglishPhoneTable:
    """Load and validate the official 90-phone English tokenizer inventory."""

    import json

    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise OnnxEngineError(f"Could not read the English tokenizer at {path}.") from exc
    if not isinstance(data, dict):
        raise OnnxEngineError("English tokenizer.json must contain a JSON object.")
    if data.get("type") != "vachik-phones":
        raise OnnxEngineError(
            "Unsupported English tokenizer type; expected 'vachik-phones'."
        )

    raw_phones = data.get("phones")
    if not isinstance(raw_phones, list) or not all(
        isinstance(phone, str) for phone in raw_phones
    ):
        raise OnnxEngineError("English tokenizer.json has an invalid 'phones' list.")

    phones = tuple(raw_phones)
    if len(phones) != ENGLISH_PHONE_COUNT:
        raise OnnxEngineError(
            f"Expected {ENGLISH_PHONE_COUNT} English phones, found {len(phones)}."
        )
    if len(set(phones)) != len(phones):
        raise OnnxEngineError("English tokenizer.json contains duplicate phone names.")

    expected = {
        PAD_ID: "<pad>",
        BOS_ID: "<bos>",
        EOS_ID: "<eos>",
        SPACE_ID: "_",
        4: ",",
        5: ".",
        6: "?",
        7: "!",
        88: "en_ˈ",
        89: "en_ˌ",
    }
    for expected_id, phone in expected.items():
        if phones[expected_id] != phone:
            raise OnnxEngineError(
                f"English phone {phone!r} has ID {phones[expected_id]!r}; "
                f"expected {expected_id}."
            )

    spoken_ids = tuple(int(i) for i in data.get("spoken_ids", ()))
    skip_ids = tuple(int(i) for i in data.get("skip_ids", ()))
    if spoken_ids != ENGLISH_SPOKEN_IDS:
        raise OnnxEngineError(
            "Unexpected 'spoken_ids' in the official English tokenizer."
        )
    if skip_ids != ENGLISH_SKIP_IDS:
        raise OnnxEngineError(
            "Unexpected 'skip_ids' in the official English tokenizer."
        )

    # Cross-check the local G2P inventory against the downloaded official table.
    from app.english_g2p import ENGLISH_PHONES as G2P_ENGLISH_PHONES

    if tuple(G2P_ENGLISH_PHONES) != phones:
        raise OnnxEngineError(
            "English G2P phone inventory does not match the official tokenizer."
        )

    return EnglishPhoneTable(
        phones=phones,
        phone_to_id={phone: index for index, phone in enumerate(phones)},
        spoken_ids=spoken_ids,
        skip_ids=skip_ids,
        stress_ids=ENGLISH_STRESS_IDS,
    )


def _load_phone_table_for_language(
    path: str | Path, language: str
) -> PhoneTable | EnglishPhoneTable:
    """Load the correct validated tokenizer table for the model language."""

    if language == "en":
        return load_english_phone_table(path)
    return load_phone_table(path)


def _processing_policy(language: str) -> ProcessingPolicy:
    """Return the host-side processing policy for ``language``."""

    if language == "en":
        return VAANIX_ENGLISH_POLICY
    return VAANIFLOW_POLICY


def _resolve_model_directory(
    directory: Optional[str | Path] = None,
    repo_id: str = TELUGU_MODEL_ID,
    revision: Optional[str] = None,
) -> Path:
    """Locate the official model files in the Hugging Face cache.

    ``VAANIFLOW_MODEL_DIR`` can point at a directory that already contains the
    official files.  Otherwise the files are resolved through
    ``huggingface_hub`` without downloading anything new when they are cached.
    ``repo_id`` selects the official Vachik Spanda model repository (for example
    the Hindi or English Spanda model).
    """

    if revision is None:
        revision = os.environ.get("VAANIFLOW_MODEL_REVISION") or None

    if directory is not None:
        candidates = [Path(directory).expanduser()]
    else:
        override = os.environ.get("VAANIFLOW_MODEL_DIR")
        if override:
            candidates = [Path(override).expanduser()]
        else:
            candidates = []
            try:
                from huggingface_hub import snapshot_download
            except ImportError as exc:  # pragma: no cover - dependency is pinned
                raise OnnxEngineError(
                    "huggingface_hub is required to locate the official model files."
                ) from exc

            # ``snapshot_download`` can point at a stale, partially downloaded
            # snapshot.  Collect every cached snapshot for this repository so a
            # complete one can be selected below.
            cache_root = Path(
                os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))
            ) / "hub"
            repo_dir = cache_root / f"models--{repo_id.replace('/', '--')}"
            snapshots = sorted(
                (repo_dir / "snapshots").glob("*"), reverse=True
            )
            candidates.extend(snapshots)

            for local_only in (True, False):
                try:
                    kwargs = dict(
                        repo_id=repo_id,
                        allow_patterns=list(MODEL_FILES),
                        local_files_only=local_only,
                    )
                    if revision:
                        kwargs["revision"] = revision
                    candidates.append(Path(snapshot_download(**kwargs)))
                except Exception:
                    continue

    for candidate in candidates:
        if all((candidate / name).is_file() for name in MODEL_FILES):
            root = candidate
            break
    else:
        # Report the most relevant incomplete directory for diagnostics.
        root = candidates[0] if candidates else Path(directory or ".")

    missing = [name for name in MODEL_FILES if not (root / name).is_file()]
    if missing:
        raise OnnxEngineError(
            f"Missing official model files in {root}: {', '.join(missing)}"
        )
    return root


def _periods(features: np.ndarray) -> np.ndarray:
    """Convert feature 18 to pitch periods in samples.

    This is the formula documented by the PiVo reference and by the Vachik
    model card: ``round(256 / 2 ** (clip(f18, -10, 10) + 1.5))``, clipped to
    ``[32, 255]``.
    """

    return (
        np.rint(256.0 / np.power(2.0, np.clip(features[..., 18], -10.0, 10.0) + 1.5))
        .clip(32, 255)
        .astype(np.int64)
    )


def _periods_vaanix(features: np.ndarray) -> np.ndarray:
    """VaaniX English pitch-period formula from the FARGAN reference."""

    features = np.asarray(features, dtype=np.float32)
    if features.ndim != 2:
        raise OnnxEngineError("VaaniX period estimation expects a [frames, dim] matrix.")
    nb_bands = 18
    if features.shape[1] <= nb_bands:
        return np.full((1, features.shape[0]), 80, dtype=np.int64)

    pitch_feature = features[:, nb_bands].astype(np.float64)
    periods = np.floor(
        0.5 + 256.0 / np.power(2.0, pitch_feature + 1.5)
    ).astype(np.int64)
    return np.clip(periods, 32, 255).reshape(1, -1)


def phoneme_phase_features(
    durations: np.ndarray,
    max_token_frames: int,
) -> np.ndarray:
    """Compute the four per-frame timing signals used by the decoder.

    The decoder input width is ``width + 4`` (260 for the 5M model), which
    confirms that these four host-side features are concatenated to the
    repeated phone encodings.
    """

    durations = np.asarray(durations)
    if durations.ndim != 1 or durations.dtype.kind not in "iu":
        raise OnnxEngineError("Phase features require a 1-D integer duration array.")
    if (durations < 0).any():
        raise OnnxEngineError("Phase features require nonnegative durations.")
    if max_token_frames < 1:
        raise OnnxEngineError("max_token_frames must be positive.")

    counts = np.repeat(durations, durations).astype(np.float32)
    if counts.size == 0:
        return np.empty((0, 4), dtype=np.float32)

    starts = np.repeat(np.cumsum(durations) - durations, durations).astype(np.float32)
    fraction = (
        np.arange(counts.size, dtype=np.float32) - starts + 0.5
    ) / counts

    return np.stack(
        (
            2.0 * fraction - 1.0,
            np.sin(math.pi * fraction),
            np.cos(math.pi * fraction),
            np.log1p(counts) / math.log1p(max_token_frames),
        ),
        axis=-1,
    ).astype(np.float32)


def deemphasis(
    audio: np.ndarray,
    state: float = 0.0,
    coefficient: float = DEEMPHASIS_COEFFICIENT,
) -> Tuple[np.ndarray, float]:
    """Apply the fixed FARGAN de-emphasis filter, carrying state across chunks."""

    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim != 1:
        raise OnnxEngineError("De-emphasis expects mono audio.")

    output = np.empty_like(audio)
    for index, sample in enumerate(audio):
        state = float(sample) + coefficient * state
        output[index] = state
    return output, state


def wav_bytes(audio: np.ndarray, sample_rate: int = 16000) -> bytes:
    """Encode mono float audio as PCM16 WAV bytes (standard library ``wave``)."""

    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim != 1:
        raise OnnxEngineError("Only mono audio can be encoded.")
    if not np.isfinite(audio).all():
        raise OnnxEngineError("Refusing to encode non-finite audio.")

    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).round().astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.tobytes())
    return buffer.getvalue()


def write_wav(path: str | Path, audio: np.ndarray, sample_rate: int = 16000) -> Path:
    """Write mono PCM16 WAV with the standard library ``wave`` module."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(wav_bytes(audio, sample_rate))
    return path


def peak_normalize(
    audio: np.ndarray,
    *,
    threshold: float = 0.99,
    target: float = 0.95,
) -> np.ndarray:
    """Scale audio down to ``target`` peak only when it exceeds ``threshold``."""

    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim != 1:
        raise OnnxEngineError("Peak normalization expects mono audio.")
    if not np.isfinite(audio).all():
        raise OnnxEngineError("Refusing to normalize non-finite audio.")

    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > threshold:
        return (audio / peak * target).astype(np.float32)
    return audio.astype(np.float32, copy=True)


def apply_feat_sharpen(
    features: np.ndarray,
    feat_sharpen: np.ndarray,
    mode: str = FEAT_SHARPEN_NONE,
) -> np.ndarray:
    """Apply the config's per-feature cepstral sharpening.

    ``feat_sharpen`` has a zero entry for the energy feature, pitch and pitch
    correlation, so those are left untouched.  ``none`` reproduces the public
    PiVo reference runtime, which feeds decoder features to the vocoder
    unchanged; ``one_plus`` scales the nonzero coefficients by ``1 + amount``;
    ``vaanix_blend`` applies the sharpening blend used by the verified VaaniX
    English inference path.
    """

    features = np.asarray(features, dtype=np.float32)
    sharpen = np.asarray(feat_sharpen, dtype=np.float32)
    if features.shape[-1] != sharpen.shape[0]:
        raise OnnxEngineError("feat_sharpen length does not match feature_dim.")

    if mode == FEAT_SHARPEN_NONE:
        return features.astype(np.float32, copy=True)
    if mode == FEAT_SHARPEN_ONE_PLUS:
        return (features * (1.0 + sharpen)).astype(np.float32)
    if mode == FEAT_SHARPEN_VAANIX_BLEND:
        result = features.astype(np.float32, copy=True)
        if features.shape[0] <= 2:
            return result
        kernel = np.array([0.25, 0.5, 0.25], dtype=np.float32)
        for dimension in range(result.shape[1]):
            amount = float(sharpen[dimension])
            if amount <= 0.0:
                continue
            padded = np.pad(result[:, dimension], (1, 1), mode="edge")
            smooth = (
                kernel[0] * padded[:-2]
                + kernel[1] * padded[1:-1]
                + kernel[2] * padded[2:]
            )
            result[:, dimension] = (
                result[:, dimension] + amount * (result[:, dimension] - smooth)
            )
        return result.astype(np.float32)
    if mode == FEAT_SHARPEN_OFFICIAL:
        source = features.astype(np.float32, copy=True)
        result = source.copy()
        count = min(18, result.shape[1], sharpen.shape[0])
        if count == 0 or result.shape[0] <= 1:
            return result
        for index in range(result.shape[0]):
            # The official runtime takes the five-frame window from the
            # ORIGINAL decoder output, never from already-sharpened frames.
            window = np.stack(
                [
                    source[min(max(index + offset, 0), result.shape[0] - 1)]
                    for offset in (-2, -1, 0, 1, 2)
                ]
            )
            result[index, :count] += sharpen[:count] * (
                source[index, :count] - window[:, :count].mean(axis=0)
            )
        return result.astype(np.float32)
    raise OnnxEngineError(f"Unknown feature sharpening mode {mode!r}.")


class VachikOnnxEngine:
    """CPU ONNX inference for one official Vachik Spanda voice."""

    def __init__(
        self,
        model_dir: Optional[str | Path] = None,
        *,
        repo_id: str = TELUGU_MODEL_ID,
        text_to_token_ids: Optional[
            Callable[[str, PhoneTable | EnglishPhoneTable], List[int]]
        ] = None,
        threads: int = 1,
        chunk_frames: int = DEFAULT_DECODER_CHUNK_FRAMES,
    ) -> None:
        if threads < 1:
            raise OnnxEngineError("threads must be positive.")
        if chunk_frames < 1:
            raise OnnxEngineError("chunk_frames must be positive.")

        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover - dependency is pinned
            raise OnnxEngineError(
                "onnxruntime is required for inference."
            ) from exc

        self.repo_id = repo_id
        self.model_dir = _resolve_model_directory(model_dir, repo_id)
        self.config = ModelConfig.from_dict(self._read_json("config.json"))
        self.language = self.config.language
        self.phone_table: PhoneTable | EnglishPhoneTable = _load_phone_table_for_language(
            self.model_dir / "tokenizer.json", self.language
        )
        self.processing_policy = _processing_policy(self.language)
        self.stress_ids: Tuple[int, ...] = getattr(self.phone_table, "stress_ids", ())
        self.text_to_token_ids = text_to_token_ids or _telugu_token_ids
        self.chunk_frames = chunk_frames

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1

        # The Spanda graphs are int8 *weight-only* (int8 initializer +
        # DequantizeLinear).  ORT's QDQ fusion would turn those into int8
        # kernels that quantize the ACTIVATIONS too, introducing a per-step
        # error that makes speech robotic.  The official Viswam runtime sets
        # this flag; do the same for every graph that contains DequantizeLinear.
        quantized = {}
        for name in ("encoder", "decoder", "conditioning", "vocoder_step"):
            data = (self.model_dir / f"{name}.onnx").read_bytes()
            quantized[name] = b"DequantizeLinear" in data

        self.sessions = {}
        for name in ("encoder", "decoder", "conditioning", "vocoder_step"):
            session_options = options
            if quantized[name]:
                session_options = ort.SessionOptions()
                session_options.intra_op_num_threads = threads
                session_options.inter_op_num_threads = 1
                session_options.add_session_config_entry(
                    "session.disable_quant_qdq", "1"
                )
            self.sessions[name] = ort.InferenceSession(
                str(self.model_dir / f"{name}.onnx"),
                sess_options=session_options,
                providers=["CPUExecutionProvider"],
            )

        self.samples_per_frame = self.config.sample_rate // FRAMES_PER_SECOND
        excitation_width = int(
            self.sessions["vocoder_step"].get_outputs()[0].shape[1]
        )
        if excitation_width < 1 or self.samples_per_frame % excitation_width:
            raise OnnxEngineError(
                "The vocoder subframe width does not divide the frame length."
            )
        self.subframes_per_frame = self.samples_per_frame // excitation_width

        self._validate_graphs()
        self._cache_inputs = [
            item.name
            for item in self.sessions["decoder"].get_inputs()
            if item.name.startswith(("key", "value"))
        ]
        self._step_state_names = [
            item.name
            for item in self.sessions["vocoder_step"].get_inputs()
            if item.name
            not in {"conditioning", "period"}
        ]
        self._step_state_shapes = {
            item.name: tuple(
                int(dim) if isinstance(dim, int) else 1 for dim in item.shape
            )
            for item in self.sessions["vocoder_step"].get_inputs()
            if item.name in self._step_state_names
        }

    # ------------------------------------------------------------------ setup

    def _read_json(self, filename: str) -> dict:
        import json

        path = self.model_dir / filename
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except OSError as exc:
            raise OnnxEngineError(f"Could not read {path}.") from exc
        if not isinstance(data, dict):
            raise OnnxEngineError(f"{filename} must contain a JSON object.")
        return data

    def _validate_graphs(self) -> None:
        cfg = self.config
        expected = {
            "encoder": {
                "inputs": ("tokens", "voice", "lengths"),
                "outputs": ("encoded", "log_durations"),
            },
            "decoder": {
                "inputs": (
                    "expanded",
                    "position",
                    "key0",
                    "value0",
                    "key1",
                    "value1",
                    "key2",
                    "value2",
                ),
                "outputs": (
                    "features",
                    "key0_out",
                    "value0_out",
                    "key1_out",
                    "value1_out",
                    "key2_out",
                    "value2_out",
                ),
            },
            "conditioning": {
                "inputs": ("features", "periods"),
                "outputs": ("conditioning",),
            },
            "vocoder_step": {
                "inputs": (
                    "conditioning",
                    "period",
                    "memory",
                    "gru1",
                    "gru2",
                    "gru3",
                    "frame_state",
                ),
                "outputs": (
                    "excitation",
                    "memory_out",
                    "gru1_out",
                    "gru2_out",
                    "gru3_out",
                    "frame_state_out",
                ),
            },
        }

        for name, graph in expected.items():
            session = self.sessions[name]
            inputs = tuple(item.name for item in session.get_inputs())
            outputs = tuple(item.name for item in session.get_outputs())
            if inputs != graph["inputs"]:
                raise OnnxEngineError(
                    f"{name}.onnx inputs differ from the verified signature: {inputs}"
                )
            if outputs != graph["outputs"]:
                raise OnnxEngineError(
                    f"{name}.onnx outputs differ from the verified signature: {outputs}"
                )

        encoder_shapes = {
            item.name: tuple(item.shape) for item in self.sessions["encoder"].get_inputs()
        }
        if encoder_shapes["voice"][0] != 1:
            raise OnnxEngineError("Unexpected encoder voice input shape.")
        if encoder_shapes["lengths"][0] != 1:
            raise OnnxEngineError("Unexpected encoder lengths input shape.")

        encoded_width = self.sessions["encoder"].get_outputs()[0].shape[-1]
        if encoded_width != cfg.width:
            raise OnnxEngineError(
                f"Encoder width {encoded_width} does not match config width {cfg.width}."
            )

        expanded_shape = self.sessions["decoder"].get_inputs()[0].shape
        if int(expanded_shape[-1]) != cfg.width + 4:
            raise OnnxEngineError(
                "Decoder input width does not match width + 4 phase features."
            )

        cache_shape = self.sessions["decoder"].get_inputs()[2].shape
        if int(cache_shape[1]) != cfg.kv_heads or int(cache_shape[3]) != cfg.head_dim:
            raise OnnxEngineError("Decoder cache shape does not match the config.")

        feature_shape = self.sessions["decoder"].get_outputs()[0].shape
        if int(feature_shape[-1]) != cfg.feature_dim:
            raise OnnxEngineError(
                "Decoder feature width does not match config feature_dim."
            )

        conditioning_shape = self.sessions["conditioning"].get_outputs()[0].shape
        if int(conditioning_shape[-1]) != 80 * self.subframes_per_frame:
            raise OnnxEngineError(
                "Conditioning width does not match the vocoder subframe count."
            )

    # -------------------------------------------------------------- inference

    def encode(self, text: str) -> PreparedUtterance:
        """Validate text, run the encoder and expand phone durations."""

        if not isinstance(text, str) or not text.strip():
            raise ValueError(self._empty_text_message())

        token_ids = tuple(
            self.text_to_token_ids(text, self.phone_table)
        )
        tokens = np.asarray([token_ids], dtype=np.int64)
        lengths = np.asarray([len(token_ids)], dtype=np.int64)
        voice = np.asarray([self._voice_id()], dtype=np.int64)

        encoded, log_durations = self.sessions["encoder"].run(
            None,
            {"tokens": tokens, "voice": voice, "lengths": lengths},
        )

        durations = self._durations(tokens[0], log_durations[0])
        total_frames = int(durations.sum())
        if total_frames < 1:
            raise OnnxEngineError("The model predicted no acoustic frames for this text.")
        if total_frames > self.config.max_utterance_frames:
            raise OnnxEngineError(
                "The text exceeds the model's utterance frame budget "
                f"({total_frames} > {self.config.max_utterance_frames}). "
                "Split it into shorter clauses."
            )

        repeated = np.repeat(encoded[0], durations, axis=0)
        if self.processing_policy.phase_mode == PHASE_VAANIX_ZEROS:
            phase = np.zeros((repeated.shape[0], 4), dtype=np.float32)
        else:
            phase = phoneme_phase_features(durations, self.config.max_token_frames)
        if phase.shape[0] != repeated.shape[0]:
            raise OnnxEngineError("Phase features and expanded features disagree.")
        expanded = np.concatenate((repeated, phase), axis=-1)[None]

        return PreparedUtterance(
            text=text,
            token_ids=token_ids,
            tokens=tokens,
            encoded=encoded,
            log_durations=log_durations,
            durations=durations,
            expanded=expanded,
        )

    def _voice_id(self) -> int:
        """Return the voice embedding row for the configured voice.

        The model lists a single public voice and reserves two embedding rows.
        The listed voice is row 0; this is an implementation assumption.
        """

        if self.config.voices:
            return 0
        raise OnnxEngineError("config.json does not list a voice.")

    def _empty_text_message(self) -> str:
        """Return the empty-input error message for the configured language."""

        return {
            "te": "Please enter some Telugu text to synthesize.",
            "hi": "Please enter some Hindi text to synthesize.",
            "en": "Please enter some English text to synthesize.",
        }.get(self.language, "Please enter some text to synthesize.")

    def _durations(self, tokens: np.ndarray, log_durations: np.ndarray) -> np.ndarray:
        """Invert the log-duration predictor using the model's policy."""

        if self.processing_policy.duration_mode == DURATION_VAANIX:
            return self._durations_vaanix(tokens, log_durations)
        return self._durations_vaaniflow(tokens, log_durations)

    def _durations_vaaniflow(
        self, tokens: np.ndarray, log_durations: np.ndarray
    ) -> np.ndarray:
        """Official Viswam ``vachik`` duration rules.

        Matches ``OnnxVoice._durations``: expm1 inversion, exact spoken-id
        membership, short pause tokens set to zero (not a pause floor), and
        BOS/EOS kept when ``edge_token_frames`` is enabled in config.json.
        """

        max_frames = self.config.max_token_frames
        spoken = np.isin(tokens, self.phone_table.spoken_ids)
        pause = (~spoken) & (tokens > 2)

        clipped = np.clip(
            np.asarray(log_durations, dtype=np.float32),
            0.0,
            float(np.log1p(max_frames)),
        )
        durations = np.rint(np.expm1(clipped)).astype(np.int64)
        durations = np.clip(durations, 0, max_frames)
        durations = np.where(spoken, np.maximum(durations, 1), durations)

        if self.config.pause_floor:
            durations = np.where(
                pause & (durations < self.config.pause_floor), 0, durations
            )

        zero = tokens == PAD_ID
        if not self.config.edge_token_frames:
            zero = zero | (tokens == BOS_ID) | (tokens == EOS_ID)
        return np.where(zero, 0, durations).astype(np.int64)

    def _durations_vaanix(
        self, tokens: np.ndarray, log_durations: np.ndarray
    ) -> np.ndarray:
        """VaaniX English duration rules verified against the reference path."""

        durations = np.exp(np.asarray(log_durations, dtype=np.float32)).astype(
            np.float32
        )
        durations = np.round(durations).astype(np.int32)
        durations = np.clip(durations, 1, self.config.max_token_frames)

        # Stress markers are separate vocabulary entries outside spoken_ids;
        # the reference path still gives them at least one frame via the global
        # minimum.  Make that intent explicit for the 90-phone inventory.
        for stress_id in self.stress_ids:
            stress = tokens == stress_id
            if stress.any():
                durations[stress] = np.maximum(durations[stress], 1)

        if self.processing_policy.enforce_pause_floor:
            for punctuation_id in PUNCTUATION_IDS:
                punctuation = tokens == punctuation_id
                if punctuation.any():
                    floor = self.config.pause_floor + PUNCTUATION_PAUSE_EXTRA[
                        punctuation_id
                    ]
                    durations[punctuation] = np.maximum(
                        durations[punctuation], floor
                    )

        return durations.astype(np.int64)

    def decode_features(self, prepared: PreparedUtterance) -> np.ndarray:
        """Run the causal decoder and return one 20-dim feature per frame."""

        expanded = prepared.expanded
        total_frames = int(expanded.shape[1])

        cache: Dict[str, np.ndarray] = {
            name: np.zeros(
                (1, self.config.kv_heads, 0, self.config.head_dim),
                dtype=np.float32,
            )
            for name in self._cache_inputs
        }

        features: List[np.ndarray] = []
        for position in range(0, total_frames, self.chunk_frames):
            chunk = expanded[:, position : position + self.chunk_frames]
            feeds = {
                "expanded": chunk,
                "position": np.asarray(position, dtype=np.int64),
                **cache,
            }
            result = self.sessions["decoder"].run(None, feeds)
            for index, name in enumerate(self._cache_inputs):
                cache[name] = result[index + 1]
            features.append(result[0][0])

        if not features:
            raise OnnxEngineError("The decoder produced no features.")
        return np.concatenate(features, axis=0).astype(np.float32)

    def features_to_audio(
        self,
        features: np.ndarray,
        *,
        sharpen_mode: str = FEAT_SHARPEN_AUTO,
    ) -> np.ndarray:
        """Run conditioning and the vocoder for every frame.

        This mirrors the public PiVo reference runtime: each frame is conditioned
        on the previous, current and next frame (edges replicate the current
        frame), the conditioning graph emits four 80-wide subframes, and the
        vocoder step consumes one subframe at a time with persistent state.
        """

        features = np.asarray(features, dtype=np.float32)
        if features.ndim != 2 or features.shape[1] != self.config.feature_dim:
            raise OnnxEngineError(
                "Expected a [frames, feature_dim] feature matrix."
            )
        if features.shape[0] < 1:
            raise OnnxEngineError("No features to synthesise.")

        effective_sharpen_mode = (
            self.processing_policy.feat_sharpen_mode
            if sharpen_mode == FEAT_SHARPEN_AUTO
            else sharpen_mode
        )
        sharpened = apply_feat_sharpen(
            features, self.config.feat_sharpen, mode=effective_sharpen_mode
        )

        if self.processing_policy.vocoder_mode == VOCODER_VAANIX_FULL:
            return self._features_to_audio_vaanix(sharpened)

        state = {
            name: np.zeros(self._step_state_shapes[name], dtype=np.float32)
            for name in self._step_state_names
        }

        output: List[np.ndarray] = []
        deemphasis_state = 0.0
        previous: Optional[np.ndarray] = None

        for index, current in enumerate(sharpened):
            following = (
                sharpened[index + 1]
                if index + 1 < sharpened.shape[0]
                else current
            )
            if previous is None:
                previous = current

            context = np.stack((previous, current, following))[None]
            periods = _periods(context)
            conditioning = self.sessions["conditioning"].run(
                None,
                {"features": context, "periods": periods},
            )[0]

            frame: List[np.ndarray] = []
            for subframe in range(self.subframes_per_frame):
                result = self.sessions["vocoder_step"].run(
                    None,
                    {
                        "conditioning": conditioning[
                            :, 0, subframe * 80 : (subframe + 1) * 80
                        ],
                        "period": periods[:, 1],
                        **state,
                    },
                )
                state = {
                    name: result[position + 1]
                    for position, name in enumerate(self._step_state_names)
                }
                frame.append(result[0][0])

            if self.processing_policy.apply_deemphasis:
                pcm, deemphasis_state = deemphasis(
                    np.concatenate(frame), deemphasis_state
                )
            else:
                pcm = np.concatenate(frame).astype(np.float32)
            output.append(pcm)
            previous = current

        return np.concatenate(output).astype(np.float32)

    def _features_to_audio_vaanix(self, features: np.ndarray) -> np.ndarray:
        """Run the VaaniX English vocoder path over the full feature sequence."""

        feats = features.astype(np.float32)[None, :, :]
        periods = _periods_vaanix(features)
        conditioning = self.sessions["conditioning"].run(
            None,
            {"features": feats, "periods": periods.astype(np.int64)},
        )[0]
        steps_per_frame = conditioning.shape[-1] // 80
        total_steps = conditioning.shape[1] * steps_per_frame

        state = {
            name: np.zeros(self._step_state_shapes[name], dtype=np.float32)
            for name in self._step_state_names
        }
        audio_chunks: List[np.ndarray] = []
        last_period = int(periods[0, 0])

        for step in range(total_steps):
            frame_index = step // steps_per_frame
            subframe = step % steps_per_frame
            conditioning_slice = conditioning[
                :, frame_index, subframe * 80 : (subframe + 1) * 80
            ].astype(np.float32)
            result = self.sessions["vocoder_step"].run(
                None,
                {
                    "conditioning": conditioning_slice,
                    "period": np.array([last_period], dtype=np.int64),
                    **state,
                },
            )
            state = {
                name: result[position + 1]
                for position, name in enumerate(self._step_state_names)
            }
            audio_chunks.append(result[0][0])
            if subframe == steps_per_frame - 1:
                last_period = int(periods[0, frame_index])

        return np.concatenate(audio_chunks).astype(np.float32)

    def synthesize(
        self,
        text: str,
        *,
        sharpen_mode: str = FEAT_SHARPEN_AUTO,
    ) -> np.ndarray:
        """Synthesize float32 mono audio at the model's sample rate."""

        prepared = self.encode(text)
        features = self.decode_features(prepared)
        audio = self.features_to_audio(features, sharpen_mode=sharpen_mode)
        if self.processing_policy.english_declick:
            from app.english_audio import repair_click_artifacts

            audio = repair_click_artifacts(audio)
        if self.processing_policy.peak_normalize:
            audio = peak_normalize(audio)
        if self.processing_policy.english_polish:
            from app.english_audio import polish_english_audio

            audio = polish_english_audio(audio, self.config.sample_rate)
        return audio

    def synthesize_to_wav(
        self,
        text: str,
        path: str | Path,
        *,
        sharpen_mode: str = FEAT_SHARPEN_AUTO,
    ) -> Path:
        """Synthesize text and write a mono 16-bit PCM WAV."""

        audio = self.synthesize(text, sharpen_mode=sharpen_mode)
        return write_wav(path, audio, self.config.sample_rate)

    def synthesize_to_wav_bytes(
        self,
        text: str,
        *,
        sharpen_mode: str = FEAT_SHARPEN_AUTO,
    ) -> bytes:
        """Synthesize text and return mono 16-bit PCM WAV bytes."""

        audio = self.synthesize(text, sharpen_mode=sharpen_mode)
        return wav_bytes(audio, self.config.sample_rate)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Small CLI used to produce the Phase 3 verification WAV."""

    import argparse

    parser = argparse.ArgumentParser(
        description="Synthesize Telugu text with the official Spanda ONNX graphs."
    )
    parser.add_argument("text", help="Telugu text to synthesize.")
    parser.add_argument(
        "-o", "--output", default="output/vachik_spanda_test.wav", help="WAV path."
    )
    parser.add_argument(
        "--model-dir", default=None, help="Directory containing the six official files."
    )
    args = parser.parse_args(argv)

    try:
        engine = VachikOnnxEngine(args.model_dir)
        path = engine.synthesize_to_wav(args.text, args.output)
    except (ValueError, TeluguG2PError, OnnxEngineError) as exc:
        parser.error(str(exc))
        return 2

    print(path)
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through the CLI
    raise SystemExit(main())
