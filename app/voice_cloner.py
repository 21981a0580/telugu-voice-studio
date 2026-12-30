"""
Expressive Zero-Shot Voice Cloner powered by AI4Bharat IndicF5.

Supports:
- Uploading 10 sec to 10+ min audio files (MP3/WAV/M4A/OGG/FLAC/WebM)
- Denoising + extracting up to 4 distinct expressive reference anchors
  (expressive, energetic, calm, neutral) from the uploaded audio
- Auto-transcribing reference anchors using Telugu Whisper
- Text-based automatic emotion/expression matching per sentence so speech
  sounds alive and expressive rather than flat robotic reading
"""

from __future__ import annotations

import gc
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import types
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _stub_unused_f5_training_deps() -> None:
    """f5_tts.model.__init__ eagerly imports trainer/dataset (wandb, datasets) even for inference."""
    import importlib.machinery

    if "wandb" not in sys.modules:
        try:
            import wandb  # noqa: F401
        except ImportError:
            w_mod = types.ModuleType("wandb")
            w_mod.__spec__ = importlib.machinery.ModuleSpec("wandb", None)
            sys.modules["wandb"] = w_mod
    if "datasets" not in sys.modules:
        try:
            import datasets  # noqa: F401
        except ImportError:
            ds_mod = types.ModuleType("datasets")
            ds_mod.__spec__ = importlib.machinery.ModuleSpec("datasets", None)
            ds_mod.Dataset = object  # type: ignore[attr-defined]
            ds_mod.load_from_disk = lambda *a, **kw: None  # type: ignore[attr-defined]
            sys.modules["datasets"] = ds_mod

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

CLONE_SR = 24000  # IndicF5 native 24 kHz studio audio
ASR_SR = 16000    # Whisper 16 kHz input

ENERGETIC_CUES = (
    "!", "భయంకర", "అద్భుత", "ఆశ్చర్య", "విజయ", "యుద్ధ", "శక్తి", "ప్రతిజ్ఞ",
    "వెంటనే", "అమ్మో", "భలే", "గొప్ప", "కోప", "ధైర్య", "పోరాట", "రహస్య",
    "amazing", "incredible", "shocking", "victory", "war", "power", "wow",
)
EXPRESSIVE_CUES = (
    "?", "ఎందుకు", "ఎలా", "తెలుసా", "ఏమిటి", "ఎవరు", "ఎక్కడ", "కదా",
    "అనగనగా", "కథ", "నిజానికి", "కానీ", "అప్పుడు", "ఒకరోజు", "చూడండి",
    "విన్నారా", "మరి", "అసలు", "story", "imagine", "actually", "however",
)
CALM_CUES = (
    "నమస్కార", "ధన్యవాద", "ప్రశాంత", "నిశ్శబ్ద", "ఆనంద", "మనసు", "హాయి",
    "ప్రేమ", "స్నేహ", "క్షేమ", "శుభోదయ", "చివరగా", "గుర్తుంచుకో",
    "thank you", "welcome", "peaceful", "quiet", "gentle", "finally",
)


def detect_text_emotion(sentence: str, mode: str = "auto") -> str:
    """Choose the best speaker expression style based on sentence meaning & punctuation."""
    if mode in ("expressive", "energetic", "calm", "neutral"):
        return mode

    s = sentence.strip()
    lower = s.lower()

    if "!" in s or any(k in lower for k in ENERGETIC_CUES):
        return "energetic"
    if "?" in s or any(k in lower for k in EXPRESSIVE_CUES):
        return "expressive"
    if any(k in lower for k in CALM_CUES):
        return "calm"
    # Default to expressive storytelling over flat monotone
    return "expressive"


def _ffmpeg_clean_wav(src: Path, dst: Path, sr: int, max_duration_sec: int = 660) -> None:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg is required on PATH to process uploaded audio.")

    af = "highpass=f=85,lowpass=f=11000,afftdn=nr=10:nf=-28:tn=1" if sr >= 22050 else "highpass=f=85,lowpass=f=7600,afftdn=nr=10:nf=-28:tn=1"
    cmd = [
        ffmpeg_bin,
        "-y",
        "-t",
        str(max_duration_sec),
        "-i",
        str(src),
        "-af",
        af,
        "-ac",
        "1",
        "-ar",
        str(sr),
        "-sample_fmt",
        "s16",
        str(dst),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not dst.exists():
        raise RuntimeError(f"Audio conversion failed: {proc.stderr[-300:]}")


def _read_wav_float(path: Path) -> Tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return arr, sr


def _write_wav_float(path: Path, samples: np.ndarray, sr: int) -> None:
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    if peak > 1e-6:
        samples = samples * (0.88 / peak)
    pad = np.zeros(int(sr * 0.06), dtype=np.float32)
    out = np.concatenate([pad, samples, pad])
    pcm = np.clip(out * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def extract_expressive_anchors(
    audio_24k: np.ndarray,
    sr: int = CLONE_SR,
    min_sec: float = 3.2,
    max_sec: float = 8.5,
) -> Dict[str, Tuple[int, int, Dict[str, float]]]:
    """
    Scan a 10s - 10min recording and pick up to 4 distinct clean reference clips
    representing different delivery styles: expressive, energetic, calm, neutral.
    """
    total_sec = len(audio_24k) / float(sr)
    if total_sec <= max_sec:
        # Short sample: trim leading/trailing silence and use as single reference
        meta = {"duration_sec": round(total_sec, 2), "rms": 0.1, "dynamics": 0.5}
        return {"expressive": (0, len(audio_24k), meta)}

    frame_ms = 20
    frame_len = int(sr * frame_ms / 1000)
    n_frames = len(audio_24k) // frame_len
    frames = audio_24k[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    db = 20.0 * np.log10(rms)

    noise_floor = float(np.percentile(db, 15))
    speech_lvl = float(np.percentile(db, 90))
    thresh = min(max(noise_floor + 8.0, speech_lvl - 20.0), -25.0)
    is_speech = db > thresh

    # Group speech runs and merge brief pauses (< 450ms)
    runs: List[Tuple[int, int]] = []
    in_seg = False
    s_idx = 0
    for i, flag in enumerate(is_speech):
        if flag and not in_seg:
            s_idx = i
            in_seg = True
        elif not flag and in_seg:
            runs.append((s_idx, i))
            in_seg = False
    if in_seg:
        runs.append((s_idx, n_frames))

    if not runs:
        end_s = min(len(audio_24k), int(sr * 7.0))
        return {"expressive": (0, end_s, {"duration_sec": round(end_s / sr, 2)})}

    min_sil = int(450 / frame_ms)
    merged: List[Tuple[int, int]] = [runs[0]]
    for s, e in runs[1:]:
        ps, pe = merged[-1]
        if (s - pe) < min_sil and ((e - ps) * frame_ms / 1000.0) <= max_sec:
            merged[-1] = (ps, e)
        else:
            merged.append((s, e))

    # Score candidate windows (3.2s - 8.5s)
    candidates: List[Dict[str, Any]] = []
    pad = int(sr * 0.08)
    for s, e in merged:
        dur = (e - s) * frame_ms / 1000.0
        if dur < min_sec:
            continue
        if dur > max_sec:
            e = s + int(max_sec * 1000 / frame_ms)
            dur = max_sec
        seg_s = max(0, s * frame_len - pad)
        seg_e = min(len(audio_24k), e * frame_len + pad)
        clip = audio_24k[seg_s:seg_e]
        seg_db = db[s:e]
        active_ratio = float(np.mean(seg_db > thresh))
        if active_ratio < 0.55:
            continue
        seg_rms = float(np.sqrt(np.mean(clip**2)))
        if seg_rms < 0.015:
            continue
        # Expressiveness proxy: variance in speech loudness + active pitch/energy modulation
        speech_dbs = seg_db[seg_db > thresh]
        dynamics = float(np.std(speech_dbs)) if speech_dbs.size > 4 else 0.0
        # Prefer clips around 5.0 - 7.5 seconds
        dur_bonus = 1.0 - abs(dur - 6.0) / 6.0
        clarity = active_ratio + dur_bonus * 0.4

        candidates.append(
            {
                "start": seg_s,
                "end": seg_e,
                "duration_sec": round(dur, 2),
                "rms": round(seg_rms, 4),
                "dynamics": round(dynamics, 2),
                "clarity": round(clarity, 3),
            }
        )

    if not candidates:
        # Fallback: take cleanest 6-second slice around loudest speech
        best_f = int(np.argmax(db))
        seg_s = max(0, best_f * frame_len - int(sr * 2.0))
        seg_e = min(len(audio_24k), seg_s + int(sr * 6.0))
        return {"expressive": (seg_s, seg_e, {"duration_sec": round((seg_e - seg_s) / sr, 2)})}

    # Keep top 50% clearest clips
    candidates.sort(key=lambda c: c["clarity"], reverse=True)
    pool = candidates[: max(4, len(candidates) // 2)]

    chosen: Dict[str, Tuple[int, int, Dict[str, float]]] = {}
    used_starts: List[int] = []

    def _pick_best(key_fn) -> Optional[Dict[str, Any]]:
        ranked = sorted(pool, key=key_fn, reverse=True)
        for item in ranked:
            # Ensure distinct clips at least 4s apart when possible
            if all(abs(item["start"] - u) > sr * 4 for u in used_starts):
                used_starts.append(item["start"])
                return item
        return ranked[0] if ranked else None

    # 1. Expressive storytelling: highest dynamic variation + clarity
    c_exp = _pick_best(lambda c: c["dynamics"] * 1.4 + c["clarity"] * 2.0)
    if c_exp:
        chosen["expressive"] = (c_exp["start"], c_exp["end"], c_exp)

    if len(pool) >= 2:
        # 2. Energetic / Dramatic: highest energy (RMS) + strong dynamics
        c_ene = _pick_best(lambda c: c["rms"] * 15.0 + c["dynamics"] * 0.8)
        if c_ene:
            chosen["energetic"] = (c_ene["start"], c_ene["end"], c_ene)

    if len(pool) >= 3:
        # 3. Calm / Warm: lower-moderate energy, smooth steady dynamics
        c_calm = _pick_best(lambda c: -c["rms"] * 8.0 - c["dynamics"] * 0.5 + c["clarity"] * 2.0)
        if c_calm:
            chosen["calm"] = (c_calm["start"], c_calm["end"], c_calm)

    if len(pool) >= 4:
        # 4. Neutral / Balanced: highest overall clarity near median energy
        med_rms = float(np.median([c["rms"] for c in pool]))
        c_neu = _pick_best(lambda c: c["clarity"] * 3.0 - abs(c["rms"] - med_rms) * 10.0)
        if c_neu:
            chosen["neutral"] = (c_neu["start"], c_neu["end"], c_neu)

    return chosen


def transcribe_wavs_telugu(
    wav_paths: List[Path],
    language: str = "tel",
) -> List[str]:
    """Transcribe a small set of reference clips (1-4 clips) for IndicF5 conditioning."""
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    # Use specialized IITM Telugu Whisper when language is Telugu, else Whisper-small multilingual
    model_id = "vasista22/whisper-telugu-base" if language == "tel" else "openai/whisper-small"
    lang_map = {
        "tel": "te", "hin": "hi", "tam": "ta", "kan": "kn", "mal": "ml",
        "ben": "bn", "mar": "mr", "guj": "gu", "pan": "pa", "eng": "en",
    }
    w_lang = lang_map.get(language, "te")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    try:
        processor = WhisperProcessor.from_pretrained(model_id, local_files_only=True)
        model = WhisperForConditionalGeneration.from_pretrained(model_id, local_files_only=True)
    except Exception:
        processor = WhisperProcessor.from_pretrained(model_id)
        model = WhisperForConditionalGeneration.from_pretrained(model_id)

    model.to(device)
    model.eval()
    try:
        forced = processor.get_decoder_prompt_ids(language=w_lang, task="transcribe")
        if forced:
            model.generation_config.forced_decoder_ids = forced
    except Exception:
        pass

    transcripts: List[str] = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        for idx, p in enumerate(wav_paths):
            wav16 = tmp_p / f"asr_{idx}.wav"
            _ffmpeg_clean_wav(p, wav16, sr=ASR_SR, max_duration_sec=30)
            audio, _ = _read_wav_float(wav16)
            inputs = processor(audio, sampling_rate=ASR_SR, return_tensors="pt")
            with torch.no_grad():
                pred_ids = model.generate(inputs.input_features.to(device), max_new_tokens=220)
            txt = processor.batch_decode(pred_ids, skip_special_tokens=True)[0]
            txt = re.sub(r"\s+", " ", txt).strip()
            transcripts.append(txt)

    del model, processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return transcripts


class IndicF5Engine:
    """Manages loading AI4Bharat IndicF5 and generating expressive cloned speech."""

    def __init__(self, cloned_dir: Path, outputs_dir: Path):
        self.cloned_dir = cloned_dir
        self.outputs_dir = outputs_dir
        self.cloned_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        self._model: Any = None
        self._vocoder: Any = None
        self._device: str = "cpu"

    def is_available(self) -> bool:
        try:
            import f5_tts  # noqa: F401
            return True
        except ImportError:
            return False

    def list_cloned_voices(self) -> List[Dict[str, Any]]:
        voices: List[Dict[str, Any]] = []
        if not self.cloned_dir.exists():
            return voices
        for folder in sorted(self.cloned_dir.iterdir()):
            meta_file = folder / "clone_profile.json"
            if not folder.is_dir() or not meta_file.exists():
                continue
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                slug = folder.name
                styles = list(meta.get("styles", {}).keys())
                voices.append(
                    {
                        "id": f"clone:{slug}",
                        "slug": slug,
                        "name": meta.get("name", slug),
                        "language": meta.get("language", "tel"),
                        "language_label": meta.get("language_label", "Telugu (తెలుగు)"),
                        "type": "clone",
                        "engine": "indicf5",
                        "styles": styles,
                        "source_duration_sec": meta.get("source_duration_sec", 0),
                        "created_at": meta.get("created_at", ""),
                        "description": (
                            f"Expressive cloned voice ({len(styles)} emotion styles: {', '.join(styles)}). "
                            "Automatically adapts expression & storytelling tone to your pasted text."
                        ),
                    }
                )
            except Exception:
                continue
        return voices

    def create_cloned_voice(
        self,
        audio_bytes: bytes,
        original_filename: str,
        name: str,
        language: str = "tel",
        manual_ref_text: Optional[str] = None,
        max_styles: int = 4,
    ) -> Dict[str, Any]:
        """Process a 10s - 10min audio upload into a multi-mood expressive cloned voice profile."""
        name = name.strip()
        if not name:
            raise ValueError("Voice name is required.")

        slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or f"clone-{int(time.time())}"
        dest = self.cloned_dir / slug
        if dest.exists():
            slug = f"{slug}-{int(time.time()) % 10000}"
            dest = self.cloned_dir / slug
        dest.mkdir(parents=True, exist_ok=True)

        suffix = Path(original_filename).suffix or ".mp3"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            raw_in = tmp_p / f"upload{suffix}"
            raw_in.write_bytes(audio_bytes)

            clean_24k = tmp_p / "clean_24k.wav"
            _ffmpeg_clean_wav(raw_in, clean_24k, sr=CLONE_SR, max_duration_sec=660)
            audio_arr, _ = _read_wav_float(clean_24k)
            src_dur = round(len(audio_arr) / float(CLONE_SR), 2)
            if src_dur < 2.0:
                shutil.rmtree(dest, ignore_errors=True)
                raise ValueError("Uploaded audio is too short (< 2 seconds). Upload at least 5 seconds (up to 10 minutes).")

            anchors = extract_expressive_anchors(audio_arr, sr=CLONE_SR)
            # Limit style count if requested
            style_items = list(anchors.items())[:max_styles]

            wav_paths: List[Path] = []
            style_names: List[str] = []
            style_stats: List[Dict[str, float]] = []

            for st_name, (s_pos, e_pos, st_meta) in style_items:
                out_wav = dest / f"ref_{st_name}.wav"
                _write_wav_float(out_wav, audio_arr[s_pos:e_pos], sr=CLONE_SR)
                wav_paths.append(out_wav)
                style_names.append(st_name)
                style_stats.append(st_meta)

            if manual_ref_text and manual_ref_text.strip() and len(wav_paths) == 1:
                transcripts = [manual_ref_text.strip()]
            else:
                transcripts = transcribe_wavs_telugu(wav_paths, language=language)

            styles_dict: Dict[str, Any] = {}
            for st_name, wpath, st_meta, txt in zip(style_names, wav_paths, style_stats, transcripts):
                styles_dict[st_name] = {
                    "wav": wpath.name,
                    "ref_text": txt or (manual_ref_text.strip() if manual_ref_text else ""),
                    "duration_sec": st_meta.get("duration_sec", 0),
                }

        lang_labels = {
            "tel": "Telugu (తెలుగు)", "hin": "Hindi (हिन्दी)", "tam": "Tamil (தமிழ்)",
            "kan": "Kannada (ಕನ್ನಡ)", "mal": "Malayalam (മലയാളം)", "ben": "Bengali (বাংলা)",
            "mar": "Marathi (मराठी)", "guj": "Gujarati (ગુજરાતી)", "eng": "English (Indian)",
        }
        profile = {
            "name": name,
            "slug": slug,
            "language": language,
            "language_label": lang_labels.get(language, language.upper()),
            "source_duration_sec": src_dur,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "styles": styles_dict,
        }
        (dest / "clone_profile.json").write_text(
            json.dumps(profile, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return profile

    def create_cloned_voice_from_clips(
        self,
        name: str,
        language: str,
        style_clips: Dict[str, Tuple[Path, str]],
        source_duration_sec: float = 0.0,
    ) -> Dict[str, Any]:
        """Build a multi-mood cloned voice profile directly from pre-sliced clean WAV clips + transcripts."""
        slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or f"clone-{int(time.time())}"
        dest = self.cloned_dir / slug
        dest.mkdir(parents=True, exist_ok=True)

        styles_dict: Dict[str, Any] = {}
        for st_name, (src_wav, ref_text) in style_clips.items():
            out_wav = dest / f"ref_{st_name}.wav"
            _ffmpeg_clean_wav(src_wav, out_wav, sr=CLONE_SR, max_duration_sec=15)
            arr, _ = _read_wav_float(out_wav)
            styles_dict[st_name] = {
                "wav": out_wav.name,
                "ref_text": ref_text.strip(),
                "duration_sec": round(len(arr) / float(CLONE_SR), 2),
            }

        profile = {
            "name": name,
            "slug": slug,
            "language": language,
            "language_label": "Telugu (తెలుగు)" if language == "tel" else language.upper(),
            "source_duration_sec": round(source_duration_sec, 1),
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "styles": styles_dict,
        }
        (dest / "clone_profile.json").write_text(
            json.dumps(profile, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return profile

    def delete_cloned_voice(self, slug: str) -> bool:
        target = self.cloned_dir / Path(slug).name
        if target.exists() and target.is_dir():
            shutil.rmtree(target)
            return True
        return False

    def _ensure_model(self) -> Tuple[Any, Any]:
        if self._model is not None and self._vocoder is not None:
            return self._model, self._vocoder

        import torch
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        from vocos import Vocos
        _stub_unused_f5_training_deps()
        from f5_tts.infer.utils_infer import load_model
        from f5_tts.model import DiT

        def _fetch(repo_id: str, filename: str) -> str:
            try:
                return hf_hub_download(repo_id=repo_id, filename=filename, local_files_only=True)
            except Exception:
                return hf_hub_download(repo_id=repo_id, filename=filename)

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        vocab_path = _fetch("Noothi/telugu-indicf5-combined-v2", "vocab.txt")
        ckpt_path = _fetch("dheeyantra/dhee-indic-f5", "model.safetensors")
        vocos_cfg = _fetch("charactr/vocos-mel-24khz", "config.yaml")

        model_cfg = dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4)
        ema_model = load_model(
            DiT,
            model_cfg,
            mel_spec_type="vocos",
            vocab_file=vocab_path,
            ode_method="euler",
            use_ema=True,
            device=self._device,
        )

        raw_sd = load_file(ckpt_path, device=self._device)
        ema_sd = {}
        voc_sd = {}
        for k, v in raw_sd.items():
            if k.startswith("ema_model."):
                clean_k = k[len("ema_model."):]
                if clean_k in ("initted", "step", "mel_spec.mel_stft.mel_scale.fb", "mel_spec.mel_stft.spectrogram.window"):
                    continue
                ema_sd[clean_k] = v
            elif k.startswith("vocoder."):
                voc_sd[k[len("vocoder."):]] = v

        ema_model.load_state_dict(ema_sd, strict=False)
        ema_model.eval()

        vocoder = Vocos.from_hparams(vocos_cfg)
        if voc_sd:
            vocoder.load_state_dict(voc_sd, strict=False)
        else:
            vocos_bin = _fetch("charactr/vocos-mel-24khz", "pytorch_model.bin")
            vocoder.load_state_dict(torch.load(vocos_bin, map_location="cpu", weights_only=True), strict=False)
        vocoder = vocoder.eval().to(self._device)

        del raw_sd, ema_sd, voc_sd
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        self._model = ema_model
        self._vocoder = vocoder
        return self._model, self._vocoder

    def synthesize_cloned(
        self,
        text: str,
        slug: str,
        output_format: str = "mp3",
        expression_mode: str = "auto",
        sentence_pause_ms: int = 240,
        speaking_rate: float = 1.0,
    ) -> Dict[str, Any]:
        import torch
        from scipy.io import wavfile
        _stub_unused_f5_training_deps()
        from f5_tts.infer.utils_infer import infer_batch_process
        from app.tts_engine import normalize_text_for_language, split_into_chunks

        profile_dir = self.cloned_dir / Path(slug).name
        meta_path = profile_dir / "clone_profile.json"
        if not meta_path.exists():
            raise ValueError(f"Cloned voice '{slug}' not found.")

        profile = json.loads(meta_path.read_text(encoding="utf-8"))
        styles: Dict[str, Any] = profile.get("styles", {})
        if not styles:
            raise ValueError("Cloned voice profile has no reference audio clips.")

        language = profile.get("language", "tel")
        t0 = time.perf_counter()
        ema_model, vocoder = self._ensure_model()

        normalized = normalize_text_for_language(text, language=language)
        raw_chunks = split_into_chunks(normalized, max_chars=170)
        # Merge very short sentences (e.g. "నమస్కారం!") with neighbor so flow-matching never clips them
        chunks: List[Tuple[str, bool]] = []
        for c_text, is_para in raw_chunks:
            if chunks and len(chunks[-1][0]) < 28 and not chunks[-1][1] and (len(chunks[-1][0]) + len(c_text) <= 185):
                chunks[-1] = (f"{chunks[-1][0]} {c_text}", is_para)
            else:
                chunks.append((c_text, is_para))

        sent_sil = np.zeros(int(CLONE_SR * max(0, sentence_pause_ms) / 1000.0), dtype=np.float32)
        para_sil = np.zeros(int(CLONE_SR * max(0, int(sentence_pause_ms * 1.8)) / 1000.0), dtype=np.float32)

        # Prosody tuning per emotion so output feels expressive rather than flat reading
        emotion_params = {
            "energetic": {"speed_mul": 1.04, "cfg": 2.3},
            "expressive": {"speed_mul": 1.00, "cfg": 2.1},
            "calm": {"speed_mul": 0.94, "cfg": 1.9},
            "neutral": {"speed_mul": 1.00, "cfg": 2.0},
        }
        nfe_steps = 32 if self._device == "cuda" else 16

        parts: List[np.ndarray] = []
        used_styles: List[str] = []

        for idx, (chunk_text, is_para_end) in enumerate(chunks):
            desired_style = detect_text_emotion(chunk_text, mode=expression_mode)
            if desired_style not in styles:
                desired_style = next(iter(styles.keys()))
            used_styles.append(desired_style)

            ref_info = styles[desired_style]
            ref_wav_path = profile_dir / ref_info["wav"]
            ref_arr, ref_sr = _read_wav_float(ref_wav_path)
            ref_tensor = torch.from_numpy(ref_arr).float().unsqueeze(0)

            ref_txt = ref_info.get("ref_text", "").strip()
            if ref_txt and not ref_txt.endswith((". ", ".", "?", "!", "।")):
                ref_txt += ". "
            elif ref_txt and ref_txt.endswith("."):
                ref_txt += " "

            ep = emotion_params.get(desired_style, emotion_params["expressive"])
            eff_speed = float(np.clip(speaking_rate * ep["speed_mul"], 0.65, 1.45))

            gen_wav, out_sr, _ = infer_batch_process(
                (ref_tensor, ref_sr),
                ref_txt,
                [chunk_text],
                ema_model,
                vocoder,
                mel_spec_type="vocos",
                nfe_step=nfe_steps,
                cfg_strength=ep["cfg"],
                speed=eff_speed,
                device=self._device,
            )

            wav = np.asarray(gen_wav, dtype=np.float32).squeeze()
            if wav.ndim != 1 or wav.size == 0:
                continue

            fade_n = min(int(CLONE_SR * 0.006), wav.size // 4)
            if fade_n > 1:
                fade = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
                wav[:fade_n] *= fade
                wav[-fade_n:] *= fade[::-1]

            parts.append(wav)
            if idx < len(chunks) - 1:
                parts.append(para_sil if is_para_end else sent_sil)

        if not parts:
            raise ValueError("Voice cloning produced empty audio. Check your input text.")

        full = np.concatenate(parts)
        peak = float(np.max(np.abs(full)))
        if peak > 1e-6:
            full = full * (0.90 / peak)

        pcm16 = np.clip(full * 32767.0, -32768, 32767).astype(np.int16)
        duration_sec = round(len(pcm16) / float(CLONE_SR), 2)

        stamp = time.strftime("%Y%m%d_%H%M%S")
        short_id = f"{int((time.time() % 1) * 1000):03d}"
        base_name = f"clone_{stamp}_{short_id}"
        wav_path = self.outputs_dir / f"{base_name}.wav"
        wavfile.write(str(wav_path), CLONE_SR, pcm16)

        final_path = wav_path
        final_format = "wav"
        if output_format.lower() == "mp3":
            ffmpeg_bin = shutil.which("ffmpeg")
            if ffmpeg_bin:
                mp3_path = self.outputs_dir / f"{base_name}.mp3"
                proc = subprocess.run(
                    [ffmpeg_bin, "-y", "-i", str(wav_path), "-codec:a", "libmp3lame", "-b:a", "192k", str(mp3_path)],
                    capture_output=True,
                    text=True,
                )
                if proc.returncode == 0 and mp3_path.exists():
                    wav_path.unlink(missing_ok=True)
                    final_path = mp3_path
                    final_format = "mp3"

        gen_sec = round(time.perf_counter() - t0, 2)
        return {
            "output_path": final_path,
            "filename": final_path.name,
            "format": final_format,
            "duration_sec": duration_sec,
            "sample_rate": CLONE_SR,
            "generation_sec": gen_sec,
            "chunks_count": len(chunks),
            "device_used": self._device,
            "expressions_used": sorted(set(used_styles)),
        }
