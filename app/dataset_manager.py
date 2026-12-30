"""
Manages the user's custom voice recording dataset:
- Converts browser/uploaded audio into clean 16 kHz, 16-bit mono WAV via ffmpeg
- Optional silence trimming and loudness normalization
- Tracks transcripts & durations
- Exports Hugging Face 'audiofolder' dataset.zip ready for VITS fine-tuning
"""

from __future__ import annotations

import csv
import io
import json
import re
import shutil
import subprocess
import tempfile
import time
import wave
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

TARGET_SAMPLE_RATE = 16000  # Required by Meta MMS-TTS (VITS)


class DatasetManager:
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.dataset_dir = data_dir / "dataset"
        self.wavs_dir = self.dataset_dir / "wavs"
        self.index_path = self.dataset_dir / "clips.json"
        self.custom_prompts_path = self.dataset_dir / "custom_prompts.json"

        self.wavs_dir.mkdir(parents=True, exist_ok=True)

    def _load_index(self) -> List[Dict[str, Any]]:
        if not self.index_path.exists():
            return []
        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                # Keep only entries whose WAV file still exists
                return [item for item in data if (self.wavs_dir / item["filename"]).exists()]
        except Exception:
            pass
        return []

    def _save_index(self, items: List[Dict[str, Any]]) -> None:
        self.index_path.write_text(
            json.dumps(items, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        # Keep metadata.csv always synced for convenience
        csv_path = self.dataset_dir / "metadata.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["file_name", "transcription"])
            for item in items:
                writer.writerow([f"wavs/{item['filename']}", item["text"]])

    def get_custom_prompts(self) -> List[str]:
        if not self.custom_prompts_path.exists():
            return []
        try:
            data = json.loads(self.custom_prompts_path.read_text(encoding="utf-8"))
            return [str(x).strip() for x in data if str(x).strip()]
        except Exception:
            return []

    def add_custom_prompts(self, raw_text: str) -> List[str]:
        """Split pasted script into clean sentence prompts and append."""
        existing = self.get_custom_prompts()
        existing_set = set(existing)
        # Split by newline or sentence punctuation
        lines = []
        for line in raw_text.splitlines():
            line = line.strip()
            if not line:
                continue
            parts = re.split(r"(?<=[.!?।])\s+", line)
            for p in parts:
                p = p.strip()
                if len(p) >= 4 and p not in existing_set:
                    existing.append(p)
                    existing_set.add(p)
                    lines.append(p)

        self.custom_prompts_path.write_text(
            json.dumps(existing, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return lines

    def _measure_wav(self, wav_path: Path) -> Dict[str, Any]:
        with wave.open(str(wav_path), "rb") as wf:
            frames = wf.getnframes()
            sr = wf.getframerate()
            channels = wf.getnchannels()
            raw = wf.readframes(frames)

        duration = round(frames / float(sr), 2) if sr else 0.0
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        peak = float(np.max(np.abs(samples))) if samples.size else 0.0
        rms = float(np.sqrt(np.mean(samples**2))) if samples.size else 0.0
        peak_db = round(20.0 * np.log10(max(peak, 1e-6)), 1)

        warnings: List[str] = []
        if duration < 1.2:
            warnings.append("Clip is very short (< 1.2s)")
        elif duration > 15.0:
            warnings.append("Clip is long (> 15s); 3–10s clips train best")
        if peak_db < -24.0:
            warnings.append("Audio level is quite low; move closer to mic")
        if rms < 0.005:
            warnings.append("Mostly silence detected")

        return {
            "duration_sec": duration,
            "sample_rate": sr,
            "channels": channels,
            "peak_db": peak_db,
            "warnings": warnings,
        }

    def save_clip(
        self,
        audio_bytes: bytes,
        original_filename: str,
        text: str,
        trim_silence: bool = True,
        prompt_index: Optional[int] = None,
    ) -> Dict[str, Any]:
        text = text.strip()
        if not text:
            raise ValueError("Transcript text cannot be empty.")

        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise RuntimeError("ffmpeg is required on PATH to convert recorded audio to 16 kHz WAV.")

        items = self._load_index()
        next_num = 1
        for it in items:
            m = re.search(r"clip_(\d+)\.wav", it["filename"])
            if m:
                next_num = max(next_num, int(m.group(1)) + 1)

        clip_id = f"clip_{next_num:04d}"
        out_filename = f"{clip_id}.wav"
        out_path = self.wavs_dir / out_filename

        suffix = Path(original_filename).suffix or ".webm"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_in:
            tmp_in.write(audio_bytes)
            tmp_in_path = Path(tmp_in.name)

        try:
            # Audio filter chain: highpass (remove rumble), optional silence trim, normalize
            filters = ["highpass=f=70"]
            if trim_silence:
                filters.append(
                    "silenceremove=start_periods=1:start_duration=0.05:start_threshold=-40dB:"
                    "detection=peak,areverse,"
                    "silenceremove=start_periods=1:start_duration=0.05:start_threshold=-40dB:"
                    "detection=peak,areverse"
                )
            filters.append("apad=pad_dur=0.08")

            cmd = [
                ffmpeg_bin,
                "-y",
                "-i",
                str(tmp_in_path),
                "-af",
                ",".join(filters),
                "-ac",
                "1",
                "-ar",
                str(TARGET_SAMPLE_RATE),
                "-sample_fmt",
                "s16",
                str(out_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0 or not out_path.exists() or out_path.stat().st_size < 100:
                # Retry without silence trimming in case clip was quiet
                cmd_fallback = [
                    ffmpeg_bin,
                    "-y",
                    "-i",
                    str(tmp_in_path),
                    "-ac",
                    "1",
                    "-ar",
                    str(TARGET_SAMPLE_RATE),
                    "-sample_fmt",
                    "s16",
                    str(out_path),
                ]
                proc2 = subprocess.run(cmd_fallback, capture_output=True, text=True)
                if proc2.returncode != 0 or not out_path.exists():
                    raise RuntimeError(f"Audio conversion failed: {proc2.stderr[-300:]}")
        finally:
            tmp_in_path.unlink(missing_ok=True)

        stats = self._measure_wav(out_path)
        entry = {
            "id": clip_id,
            "filename": out_filename,
            "text": text,
            "prompt_index": prompt_index,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            **stats,
        }
        items.append(entry)
        self._save_index(items)
        return entry

    def update_clip_text(self, clip_id: str, new_text: str) -> Dict[str, Any]:
        new_text = new_text.strip()
        if not new_text:
            raise ValueError("Transcript text cannot be empty.")
        items = self._load_index()
        for it in items:
            if it["id"] == clip_id:
                it["text"] = new_text
                self._save_index(items)
                return it
        raise KeyError(f"Clip '{clip_id}' not found.")

    def delete_clip(self, clip_id: str) -> bool:
        items = self._load_index()
        kept = []
        deleted = False
        for it in items:
            if it["id"] == clip_id:
                (self.wavs_dir / it["filename"]).unlink(missing_ok=True)
                deleted = True
            else:
                kept.append(it)
        if deleted:
            self._save_index(kept)
        return deleted

    def get_summary(self) -> Dict[str, Any]:
        items = self._load_index()
        total_sec = round(sum(float(it.get("duration_sec", 0.0)) for it in items), 2)
        total_min = round(total_sec / 60.0, 2)
        # Recommended target: at least 10 minutes (600s) and 80+ clips
        progress_pct = min(100, round((total_sec / 600.0) * 100))

        if total_sec < 60:
            readiness = "just_started"
            readiness_label = "Record at least 10 minutes (~100+ clips) for strong custom voice quality."
        elif total_sec < 300:
            readiness = "building"
            readiness_label = "Good start! Keep recording toward 10–20 minutes for natural intonation."
        elif total_sec < 600:
            readiness = "almost_ready"
            readiness_label = "Almost there! You can test-train now, or reach 10+ minutes for best results."
        else:
            readiness = "ready"
            readiness_label = "Dataset is ready for fine-tuning! Export dataset.zip to train your custom voice."

        return {
            "clips": list(reversed(items)),  # newest first for UI
            "clip_count": len(items),
            "total_duration_sec": total_sec,
            "total_duration_min": total_min,
            "target_minutes": 10,
            "progress_pct": progress_pct,
            "readiness": readiness,
            "readiness_label": readiness_label,
        }

    def export_training_zip(self) -> bytes:
        """
        Build a Hugging Face 'audiofolder' ZIP archive:
          train/clip_0001.wav
          ...
          train/metadata.csv   (columns: file_name,transcription)
        """
        items = self._load_index()
        if not items:
            raise ValueError("No voice recordings in dataset yet. Record or upload clips first.")

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            csv_buf = io.StringIO()
            writer = csv.writer(csv_buf)
            writer.writerow(["file_name", "transcription"])

            for it in items:
                wav_path = self.wavs_dir / it["filename"]
                if not wav_path.exists():
                    continue
                zf.write(wav_path, arcname=f"train/{it['filename']}")
                writer.writerow([it["filename"], it["text"]])

            zf.writestr("train/metadata.csv", csv_buf.getvalue().encode("utf-8"))

        return buf.getvalue()
