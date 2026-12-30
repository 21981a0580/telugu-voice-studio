"""
Clean, denoise, and slice long raw voice recordings (MP3/WAV/M4A) into
studio-clean 16 kHz mono WAV training clips (2.5s - 11.0s) for MMS-TTS VITS.

Usage:
    python training/prepare_from_raw.py --input-dir data/raw_drive --output-dir data/sliced_wavs
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import List, Tuple

import numpy as np

SR = 16000


def convert_and_clean(src_path: Path, dst_wav: Path, denoise: bool = True) -> None:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg not found on PATH")

    # Gentle studio cleanup: remove sub-85Hz rumble, gentle FFT denoise for fan hum, 16kHz mono s16
    af = "highpass=f=85,lowpass=f=7600"
    if denoise:
        af += ",afftdn=nr=10:nf=-28:tn=1"

    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(src_path),
        "-af",
        af,
        "-ac",
        "1",
        "-ar",
        str(SR),
        "-sample_fmt",
        "s16",
        str(dst_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed on {src_path.name}: {proc.stderr[-300:]}")


def load_wav_float(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def save_wav_float(path: Path, samples: np.ndarray) -> None:
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    if peak > 1e-6:
        samples = samples * (0.88 / peak)
    # 80ms quiet padding at start and end helps VITS alignment
    pad = np.zeros(int(SR * 0.08), dtype=np.float32)
    padded = np.concatenate([pad, samples, pad])
    pcm = np.clip(padded * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())


def detect_speech_segments(
    audio: np.ndarray,
    frame_ms: int = 20,
    min_silence_ms: int = 420,
    min_speech_sec: float = 2.0,
    max_speech_sec: float = 11.5,
) -> List[Tuple[int, int]]:
    """Adaptive-threshold energy VAD that splits cleanly on pauses."""
    frame_len = int(SR * frame_ms / 1000)
    n_frames = len(audio) // frame_len
    if n_frames == 0:
        return []

    frames = audio[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    db = 20.0 * np.log10(rms)

    # Estimate noise floor from 15th percentile and speech peak from 90th percentile
    noise_floor = float(np.percentile(db, 15))
    speech_level = float(np.percentile(db, 90))
    threshold = max(noise_floor + 8.0, speech_level - 22.0)
    threshold = min(threshold, -26.0)

    is_speech = db > threshold

    # Fill short pauses (< min_silence_ms) inside speech
    min_sil_frames = max(1, int(min_silence_ms / frame_ms))
    raw_regions: List[Tuple[int, int]] = []
    in_seg = False
    start_f = 0
    for i, flag in enumerate(is_speech):
        if flag and not in_seg:
            start_f = i
            in_seg = True
        elif not flag and in_seg:
            raw_regions.append((start_f, i))
            in_seg = False
    if in_seg:
        raw_regions.append((start_f, n_frames))

    if not raw_regions:
        return []

    # Merge regions separated by brief pauses
    merged: List[Tuple[int, int]] = [raw_regions[0]]
    for s, e in raw_regions[1:]:
        ps, pe = merged[-1]
        gap = s - pe
        combined_sec = (e - ps) * frame_ms / 1000.0
        if gap < min_sil_frames and combined_sec <= max_speech_sec:
            merged[-1] = (ps, e)
        else:
            merged.append((s, e))

    # Further split any segment still longer than max_speech_sec at its quietest internal frame
    final_frames: List[Tuple[int, int]] = []
    max_f = int(max_speech_sec * 1000 / frame_ms)
    min_f = int(min_speech_sec * 1000 / frame_ms)

    def _split_long(s: int, e: int) -> None:
        if e - s <= max_f:
            final_frames.append((s, e))
            return
        # Look for quietest frame in middle 50% of segment
        lo = s + max(min_f, int((e - s) * 0.30))
        hi = e - max(min_f, int((e - s) * 0.30))
        if hi <= lo:
            mid = (s + e) // 2
        else:
            mid = lo + int(np.argmin(db[lo:hi]))
        _split_long(s, mid)
        _split_long(mid, e)

    for s, e in merged:
        _split_long(s, e)

    # Convert to sample indices with 100ms context margin & filter too-short / noisy blips
    pad_samples = int(SR * 0.10)
    segments: List[Tuple[int, int]] = []
    for s, e in final_frames:
        dur = (e - s) * frame_ms / 1000.0
        if dur < min_speech_sec:
            continue
        seg_start = max(0, s * frame_len - pad_samples)
        seg_end = min(len(audio), e * frame_len + pad_samples)
        # Skip clips that are mostly silence or ultra-brief transients
        seg_rms = float(np.sqrt(np.mean(audio[seg_start:seg_end] ** 2)))
        if seg_rms < 0.012:
            continue
        segments.append((seg_start, seg_end))

    return segments


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--no-denoise", action="store_true")
    args = parser.parse_args()

    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    audio_files = sorted(
        p for p in in_dir.iterdir()
        if p.is_file() and p.suffix.lower() in (".mp3", ".wav", ".m4a", ".ogg", ".flac")
    )
    if not audio_files:
        raise SystemExit(f"No audio files found in {in_dir}")

    clip_idx = 0
    total_sec = 0.0
    manifest = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for src in audio_files:
            clean_wav = tmp_path / f"{src.stem}.wav"
            convert_and_clean(src, clean_wav, denoise=not args.no_denoise)
            audio = load_wav_float(clean_wav)
            segs = detect_speech_segments(audio)
            src_dur = round(len(audio) / SR, 1)
            seg_total = 0.0
            for s, e in segs:
                clip_idx += 1
                fname = f"clip_{clip_idx:04d}.wav"
                clip_audio = audio[s:e]
                dur = round(len(clip_audio) / SR, 2)
                save_wav_float(out_dir / fname, clip_audio)
                manifest.append(
                    {
                        "id": f"clip_{clip_idx:04d}",
                        "filename": fname,
                        "source": src.name,
                        "start_sec": round(s / SR, 2),
                        "end_sec": round(e / SR, 2),
                        "duration_sec": dur,
                    }
                )
                seg_total += dur
                total_sec += dur
            print(f"{src.name} ({src_dur}s raw) -> {len(segs)} clean clips ({round(seg_total, 1)}s speech)")

    (out_dir / "slices_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nTOTAL: {clip_idx} clean speech clips, {round(total_sec / 60.0, 2)} minutes ({round(total_sec, 1)}s)")


if __name__ == "__main__":
    main()
