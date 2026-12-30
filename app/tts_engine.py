"""
TTS inference engine for Meta MMS-TTS (VITS) base models and custom
fine-tuned voice checkpoints (Hugging Face VitsModel format).
"""

from __future__ import annotations

import gc
import json
import os
import re

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

BASE_MODELS: List[Dict[str, str]] = [
    {
        "id": "base:facebook/mms-tts-tel",
        "hf_id": "facebook/mms-tts-tel",
        "name": "Telugu — Base Voice (Meta MMS)",
        "language": "tel",
        "language_label": "Telugu (తెలుగు)",
        "type": "base",
        "description": "Pre-trained Telugu voice (native Telugu script). Great for immediate testing and as the base checkpoint for fine-tuning your own voice.",
    },
    {
        "id": "base:facebook/mms-tts-eng",
        "hf_id": "facebook/mms-tts-eng",
        "name": "English — Base Voice (Meta MMS)",
        "language": "eng",
        "language_label": "English",
        "type": "base",
        "description": "Pre-trained English voice (Meta MMS VITS).",
    },
    {
        "id": "base:facebook/mms-tts-hin",
        "hf_id": "facebook/mms-tts-hin",
        "name": "Hindi — Base Voice (Meta MMS)",
        "language": "hin",
        "language_label": "Hindi (हिन्दी)",
        "type": "base",
        "description": "Pre-trained Hindi voice (Devanagari script).",
    },
    {
        "id": "base:facebook/mms-tts-tam",
        "hf_id": "facebook/mms-tts-tam",
        "name": "Tamil — Base Voice (Meta MMS)",
        "language": "tam",
        "language_label": "Tamil (தமிழ்)",
        "type": "base",
        "description": "Pre-trained Tamil voice (native Tamil script).",
    },
    {
        "id": "base:facebook/mms-tts-kan",
        "hf_id": "facebook/mms-tts-kan",
        "name": "Kannada — Base Voice (Meta MMS)",
        "language": "kan",
        "language_label": "Kannada (ಕನ್ನಡ)",
        "type": "base",
        "description": "Pre-trained Kannada voice (native Kannada script).",
    },
    {
        "id": "base:facebook/mms-tts-mal",
        "hf_id": "facebook/mms-tts-mal",
        "name": "Malayalam — Base Voice (Meta MMS)",
        "language": "mal",
        "language_label": "Malayalam (മലയാളം)",
        "type": "base",
        "description": "Pre-trained Malayalam voice (native Malayalam script).",
    },
]

# Basic Telugu number-to-words converter so digits in pasted Telugu text
# are spoken naturally instead of skipped by the character tokenizer.
_TE_ONES = {
    0: "సున్నా", 1: "ఒకటి", 2: "రెండు", 3: "మూడు", 4: "నాలుగు",
    5: "ఐదు", 6: "ఆరు", 7: "ఏడు", 8: "ఎనిమిది", 9: "తొమ్మిది",
    10: "పది", 11: "పదకొండు", 12: "పన్నెండు", 13: "పదమూడు", 14: "పద్నాలుగు",
    15: "పదిహేను", 16: "పదహారు", 17: "పదిహేడు", 18: "పద్దెనిమిది", 19: "పందొమ్మిది",
}
_TE_TENS = {
    20: "ఇరవై", 30: "ముప్పై", 40: "నలభై", 50: "యాభై",
    60: "అరవై", 70: "డెబ్బై", 80: "ఎనభై", 90: "తొంభై",
}


def _int_to_telugu(n: int) -> str:
    if n < 0:
        return "మైనస్ " + _int_to_telugu(-n)
    if n < 20:
        return _TE_ONES[n]
    if n < 100:
        tens, rem = divmod(n, 10)
        return _TE_TENS[tens * 10] if rem == 0 else f"{_TE_TENS[tens * 10]} {_TE_ONES[rem]}"
    if n < 1000:
        hundreds, rem = divmod(n, 100)
        prefix = "వంద" if hundreds == 1 else f"{_TE_ONES[hundreds]} వందల"
        if rem == 0:
            return "వంద" if hundreds == 1 else f"{_TE_ONES[hundreds]} వందలు"
        return f"నూట {_int_to_telugu(rem)}" if hundreds == 1 else f"{prefix} {_int_to_telugu(rem)}"
    if n < 100000:
        thousands, rem = divmod(n, 1000)
        prefix = "వెయ్యి" if thousands == 1 else f"{_int_to_telugu(thousands)} వేల"
        if rem == 0:
            return "వెయ్యి" if thousands == 1 else f"{_int_to_telugu(thousands)} వేలు"
        return f"{prefix} {_int_to_telugu(rem)}"
    # Fallback: read digit by digit for very long numbers (e.g. phone numbers)
    return " ".join(_TE_ONES[int(ch)] for ch in str(n))


def normalize_text_for_language(text: str, language: str = "tel") -> str:
    """Normalize whitespace, Telugu digits, and ASCII numbers for speech."""
    # Convert Telugu Unicode digits (౦-౯) to ASCII digits first
    telugu_digits = str.maketrans("౦౧౨౩౪౫౬౭౮౯", "0123456789")
    text = text.translate(telugu_digits)

    if language == "tel":
        # Convert standalone numbers (up to 6 digits) into Telugu words
        def _replace_num(match: re.Match[str]) -> str:
            raw = match.group(0)
            if len(raw) <= 5:
                return _int_to_telugu(int(raw))
            return " ".join(_TE_ONES[int(ch)] for ch in raw)

        text = re.sub(r"\d+", _replace_num, text)

    # Normalize quotes and dashes
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2013", " ").replace("\u2014", " ")
    return text.strip()


def split_into_chunks(text: str, max_chars: int = 200) -> List[Tuple[str, bool]]:
    """
    Split long pasted text into natural sentence/clause chunks.
    Returns list of (chunk_text, is_paragraph_end).
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", text.strip()) if p.strip()]
    chunks: List[Tuple[str, bool]] = []

    for p_idx, para in enumerate(paragraphs):
        # Replace single newlines inside paragraph with spaces
        para = re.sub(r"\s*\n\s*", " ", para)
        # Split on sentence-ending punctuation
        sentences = [s.strip() for s in re.split(r"(?<=[.!?।])\s+", para) if s.strip()]
        if not sentences:
            sentences = [para]

        for s_idx, sent in enumerate(sentences):
            is_last_in_para = s_idx == len(sentences) - 1
            if len(sent) <= max_chars:
                chunks.append((sent, is_last_in_para))
            else:
                # Further split long sentences on commas/semicolons or word boundaries
                sub_parts = [c.strip() for c in re.split(r"(?<=[,;:])\s+", sent) if c.strip()]
                buffer = ""
                for part in sub_parts:
                    if not buffer:
                        buffer = part
                    elif len(buffer) + 1 + len(part) <= max_chars:
                        buffer = f"{buffer} {part}"
                    else:
                        chunks.append((buffer, False))
                        buffer = part
                # If a single clause still exceeds max_chars, wrap by words
                while len(buffer) > max_chars:
                    cut = buffer.rfind(" ", 0, max_chars)
                    if cut <= 0:
                        cut = max_chars
                    chunks.append((buffer[:cut].strip(), False))
                    buffer = buffer[cut:].strip()
                if buffer:
                    chunks.append((buffer, is_last_in_para))

    return chunks


@dataclass
class SynthesisResult:
    output_path: Path
    filename: str
    format: str
    duration_sec: float
    sample_rate: int
    generation_sec: float
    chunks_count: int
    device_used: str


class TTSEngine:
    """Manages loading VITS models (base or custom fine-tuned) and generating audio."""

    def __init__(self, models_dir: Path, outputs_dir: Path):
        self.models_dir = models_dir
        self.outputs_dir = outputs_dir
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)

        self._loaded_model_id: Optional[str] = None
        self._model: Any = None
        self._tokenizer: Any = None
        self._device: str = "cpu"

    def get_runtime_info(self) -> Dict[str, Any]:
        info: Dict[str, Any] = {
            "torch_installed": False,
            "transformers_installed": False,
            "cuda_available": False,
            "gpu_name": None,
            "vram_gb": None,
            "ffmpeg_available": shutil.which("ffmpeg") is not None,
            "active_device": "cpu",
            "loaded_model": self._loaded_model_id,
        }
        try:
            import torch

            info["torch_installed"] = True
            info["torch_version"] = torch.__version__
            if torch.cuda.is_available():
                info["cuda_available"] = True
                info["gpu_name"] = torch.cuda.get_device_name(0)
                props = torch.cuda.get_device_properties(0)
                info["vram_gb"] = round(props.total_memory / (1024**3), 2)
                info["active_device"] = "cuda"
        except ImportError:
            pass

        try:
            import transformers

            info["transformers_installed"] = True
            info["transformers_version"] = transformers.__version__
        except ImportError:
            pass

        return info

    def list_models(self) -> List[Dict[str, Any]]:
        """Return custom trained models first, followed by built-in base models."""
        models: List[Dict[str, Any]] = []

        if self.models_dir.exists():
            for folder in sorted(self.models_dir.iterdir()):
                if not folder.is_dir():
                    continue
                if not (folder / "config.json").exists():
                    continue
                has_weights = (
                    (folder / "model.safetensors").exists()
                    or (folder / "pytorch_model.bin").exists()
                )
                if not has_weights:
                    continue

                meta_path = folder / "voice_meta.json"
                meta: Dict[str, Any] = {}
                if meta_path.exists():
                    try:
                        meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    except Exception:
                        meta = {}

                slug = folder.name
                lang = meta.get("language", "tel")
                models.append(
                    {
                        "id": f"custom:{slug}",
                        "slug": slug,
                        "name": meta.get("name", slug.replace("-", " ").replace("_", " ").title()),
                        "language": lang,
                        "language_label": meta.get("language_label", "Telugu (తెలుగు)" if lang == "tel" else lang.upper()),
                        "type": "custom",
                        "description": meta.get("description", "Your custom fine-tuned voice model."),
                        "created_at": meta.get("created_at"),
                        "path": str(folder),
                    }
                )

        # Optional cloud-configured custom Hugging Face models via env var:
        # CUSTOM_HF_MODELS="My Telugu Voice|username/my-telugu-voice|tel"
        raw_env = os.environ.get("CUSTOM_HF_MODELS", "").strip()
        if raw_env:
            for item in raw_env.split(","):
                parts = [p.strip() for p in item.split("|")]
                if len(parts) >= 2 and parts[1]:
                    name, hf_id = parts[0], parts[1]
                    lang = parts[2] if len(parts) >= 3 and parts[2] else "tel"
                    models.append(
                        {
                            "id": f"hf:{hf_id}",
                            "hf_id": hf_id,
                            "name": name,
                            "language": lang,
                            "language_label": "Telugu (తెలుగు)" if lang == "tel" else lang.upper(),
                            "type": "custom",
                            "description": f"Custom fine-tuned voice hosted on Hugging Face ({hf_id}).",
                        }
                    )

        models.extend(BASE_MODELS)
        return models

    def get_default_model_id(self) -> str:
        """Return the saved default voice, else first custom voice, else base Telugu."""
        models = self.list_models()
        valid_ids = {m["id"] for m in models}
        pref_file = self.models_dir / "default_voice.json"
        if pref_file.exists():
            try:
                saved = json.loads(pref_file.read_text(encoding="utf-8")).get("model_id")
                if saved in valid_ids:
                    return str(saved)
            except Exception:
                pass
        for m in models:
            if m.get("type") == "custom":
                return str(m["id"])
        return "base:facebook/mms-tts-tel"

    def set_default_model_id(self, model_id: str) -> str:
        models = self.list_models()
        valid_ids = {m["id"] for m in models}
        if model_id not in valid_ids:
            raise ValueError(f"Model '{model_id}' not found.")
        pref_file = self.models_dir / "default_voice.json"
        pref_file.write_text(json.dumps({"model_id": model_id}, indent=2), encoding="utf-8")
        return model_id

    def _resolve_model_source(self, model_id: str) -> Tuple[str, str]:
        """Returns (path_or_hf_id, language_code)."""
        if model_id.startswith("custom:"):
            slug = model_id.split("custom:", 1)[1]
            folder = self.models_dir / slug
            if not folder.exists() or not (folder / "config.json").exists():
                raise ValueError(f"Custom voice model '{slug}' was not found.")
            lang = "tel"
            meta_path = folder / "voice_meta.json"
            if meta_path.exists():
                try:
                    lang = json.loads(meta_path.read_text(encoding="utf-8")).get("language", "tel")
                except Exception:
                    pass
            return str(folder), lang

        if model_id.startswith("hf:"):
            hf_id = model_id.split("hf:", 1)[1].strip()
            for m in self.list_models():
                if m.get("id") == model_id:
                    return hf_id, m.get("language", "tel")
            return hf_id, "tel"

        if model_id.startswith("base:"):
            hf_id = model_id.split("base:", 1)[1]
            for bm in BASE_MODELS:
                if bm["hf_id"] == hf_id:
                    return hf_id, bm["language"]
            # Allow any valid facebook/mms-tts-* repo
            if hf_id.startswith("facebook/mms-tts-"):
                return hf_id, hf_id.split("mms-tts-")[-1]

        raise ValueError(f"Unknown model id: {model_id}")

    def _ensure_loaded(self, model_id: str) -> Tuple[Any, Any, str]:
        if self._loaded_model_id == model_id and self._model is not None and self._tokenizer is not None:
            return self._model, self._tokenizer, self._device

        try:
            import torch
            from transformers import AutoTokenizer, VitsModel
        except ImportError as exc:
            raise RuntimeError(
                "PyTorch and Transformers are required for speech generation. "
                "Please install requirements.txt first."
            ) from exc

        source, _ = self._resolve_model_source(model_id)

        # Free previous model memory before loading a new one (important for 4GB VRAM)
        if self._model is not None:
            del self._model
            del self._tokenizer
            self._model = None
            self._tokenizer = None
            self._loaded_model_id = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        device = "cuda" if torch.cuda.is_available() else "cpu"
        is_local = Path(source).exists()
        try:
            tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=is_local)
            model = VitsModel.from_pretrained(source, local_files_only=is_local)
        except Exception:
            # Offline fallback when model is already cached in Hugging Face local cache
            tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
            model = VitsModel.from_pretrained(source, local_files_only=True)
        model.eval()
        model.to(device)

        self._model = model
        self._tokenizer = tokenizer
        self._device = device
        self._loaded_model_id = model_id
        return model, tokenizer, device

    def _filter_to_vocab(self, text: str, tokenizer: Any) -> str:
        """Keep characters supported by the VITS tokenizer vocab to prevent OOV drops/errors."""
        vocab = getattr(tokenizer, "get_vocab", lambda: {})()
        if not vocab:
            return text
        allowed = set(vocab.keys())
        # Lowercase Latin letters if model vocab is lowercase
        if any("a" <= c <= "z" for c in allowed) and not any("A" <= c <= "Z" for c in allowed):
            text = text.lower()
        cleaned = []
        for ch in text:
            if ch in allowed or ch == " ":
                cleaned.append(ch)
            elif ch in ",.;:!?-()[]\"'":
                cleaned.append(" ")
        result = re.sub(r"\s+", " ", "".join(cleaned)).strip()
        return result

    def synthesize(
        self,
        text: str,
        model_id: str = "base:facebook/mms-tts-tel",
        output_format: str = "mp3",
        speaking_rate: float = 1.0,
        noise_scale: float = 0.667,
        noise_scale_duration: float = 0.8,
        sentence_pause_ms: int = 260,
    ) -> SynthesisResult:
        import torch
        from scipy.io import wavfile

        if not text or not text.strip():
            raise ValueError("Please enter or paste some text to generate speech.")

        output_format = output_format.lower().strip()
        if output_format not in ("wav", "mp3"):
            raise ValueError("Output format must be 'wav' or 'mp3'.")

        t0 = time.perf_counter()
        _, language = self._resolve_model_source(model_id)
        model, tokenizer, device = self._ensure_loaded(model_id)

        # Apply synthesis hyperparameters
        model.speaking_rate = float(np.clip(speaking_rate, 0.5, 1.8))
        model.noise_scale = float(np.clip(noise_scale, 0.1, 1.2))
        model.noise_scale_duration = float(np.clip(noise_scale_duration, 0.1, 1.5))

        sample_rate = int(getattr(model.config, "sampling_rate", 16000))
        normalized = normalize_text_for_language(text, language=language)
        chunks = split_into_chunks(normalized, max_chars=200)

        sent_silence = np.zeros(int(sample_rate * max(0, sentence_pause_ms) / 1000.0), dtype=np.float32)
        para_silence = np.zeros(int(sample_rate * max(0, int(sentence_pause_ms * 1.9)) / 1000.0), dtype=np.float32)

        audio_parts: List[np.ndarray] = []
        valid_chunks = 0

        torch.manual_seed(42)
        with torch.no_grad():
            for idx, (chunk_text, is_para_end) in enumerate(chunks):
                clean_chunk = self._filter_to_vocab(chunk_text, tokenizer)
                if not clean_chunk:
                    continue

                inputs = tokenizer(clean_chunk, return_tensors="pt")
                input_ids = inputs["input_ids"]
                if input_ids.numel() == 0:
                    continue

                inputs = {k: v.to(device) for k, v in inputs.items()}
                out = model(**inputs).waveform
                wav = out.squeeze().detach().cpu().float().numpy()

                if wav.ndim != 1 or wav.size == 0:
                    continue

                # Gentle fade in/out (5 ms) to avoid clicks between chunks
                fade_len = min(int(sample_rate * 0.005), wav.size // 4)
                if fade_len > 1:
                    fade = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
                    wav[:fade_len] *= fade
                    wav[-fade_len:] *= fade[::-1]

                audio_parts.append(wav)
                valid_chunks += 1

                if idx < len(chunks) - 1:
                    audio_parts.append(para_silence if is_para_end else sent_silence)

        if not audio_parts:
            raise ValueError(
                "No speakable characters matched this voice model's script. "
                "For Telugu models, make sure your text is in Telugu script (తెలుగు)."
            )

        full_audio = np.concatenate(audio_parts)
        # Peak normalize to -1 dBFS (0.89) cleanly without clipping
        peak = float(np.max(np.abs(full_audio)))
        if peak > 1e-6:
            full_audio = full_audio * (0.89 / peak)

        pcm16 = np.clip(full_audio * 32767.0, -32768, 32767).astype(np.int16)
        duration_sec = round(len(pcm16) / float(sample_rate), 2)

        stamp = time.strftime("%Y%m%d_%H%M%S")
        short_id = f"{int((time.time() % 1) * 1000):03d}"
        base_name = f"voice_{stamp}_{short_id}"
        wav_path = self.outputs_dir / f"{base_name}.wav"
        wavfile.write(str(wav_path), sample_rate, pcm16)

        final_path = wav_path
        final_format = "wav"

        if output_format == "mp3":
            ffmpeg_bin = shutil.which("ffmpeg")
            if ffmpeg_bin:
                mp3_path = self.outputs_dir / f"{base_name}.mp3"
                cmd = [
                    ffmpeg_bin,
                    "-y",
                    "-i",
                    str(wav_path),
                    "-codec:a",
                    "libmp3lame",
                    "-b:a",
                    "192k",
                    str(mp3_path),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True)
                if proc.returncode == 0 and mp3_path.exists():
                    wav_path.unlink(missing_ok=True)
                    final_path = mp3_path
                    final_format = "mp3"

        gen_sec = round(time.perf_counter() - t0, 2)
        return SynthesisResult(
            output_path=final_path,
            filename=final_path.name,
            format=final_format,
            duration_sec=duration_sec,
            sample_rate=sample_rate,
            generation_sec=gen_sec,
            chunks_count=valid_chunks,
            device_used=device,
        )
