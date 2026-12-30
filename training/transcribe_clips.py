"""
Transcribe sliced 16 kHz mono Telugu WAV clips using vasista22/whisper-telugu-base
(IITM / Bhashini Telugu Whisper), filter clean Telugu clips, populate the Web App
dataset (data/dataset/), and export data/telugu_voice_dataset.zip for VITS training.

Usage:
    python training/transcribe_clips.py --input-dir data/sliced_wavs --limit 0
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import time
import wave
import zipfile
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def load_wav_16k(path: Path) -> tuple[np.ndarray, float, float]:
    with wave.open(str(path), "rb") as wf:
        frames = wf.getnframes()
        sr = wf.getframerate()
        raw = wf.readframes(frames)
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    duration = round(frames / float(sr), 2) if sr else 0.0
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    peak_db = round(20.0 * np.log10(max(peak, 1e-6)), 1)
    return samples, duration, peak_db


def count_telugu_chars(text: str) -> int:
    return sum(1 for ch in text if "\u0C00" <= ch <= "\u0C7F")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default="data/sliced_wavs")
    parser.add_argument("--model-id", default="vasista22/whisper-telugu-base")
    parser.add_argument("--limit", type=int, default=0, help="Transcribe only N clips for quick test (0 = all).")
    parser.add_argument("--dry-run", action="store_true", help="Print transcripts without overwriting data/dataset.")
    args = parser.parse_args()

    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    in_dir = Path(args.input_dir)
    wav_files = sorted(in_dir.glob("clip_*.wav"))
    if args.limit > 0:
        wav_files = wav_files[: args.limit]
    if not wav_files:
        raise SystemExit(f"No clip_*.wav files found in {in_dir}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {args.model_id} on {device} for {len(wav_files)} clips...")
    t0 = time.perf_counter()
    processor = WhisperProcessor.from_pretrained(args.model_id)
    model = WhisperForConditionalGeneration.from_pretrained(args.model_id).to(device)
    model.eval()
    print(f"Model loaded in {time.perf_counter() - t0:.1f}s")

    # Configure forced Telugu transcription tokens cleanly for transformers v5
    gen_kwargs = {"max_new_tokens": 128}
    try:
        forced_ids = processor.get_decoder_prompt_ids(language="te", task="transcribe")
        if forced_ids:
            model.generation_config.forced_decoder_ids = forced_ids
    except Exception:
        pass

    results = []
    skipped = 0
    t_start = time.perf_counter()

    for idx, wav_path in enumerate(wav_files, 1):
        audio, dur, peak_db = load_wav_16k(wav_path)
        inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
        input_features = inputs.input_features.to(device)

        with torch.no_grad():
            pred_ids = model.generate(input_features, **gen_kwargs)

        text = processor.batch_decode(pred_ids, skip_special_tokens=True)[0]
        text = re.sub(r"\s+", " ", text).strip()

        te_chars = count_telugu_chars(text)
        if te_chars < 6:
            skipped += 1
            if args.dry_run or idx <= 5:
                print(f"[SKIP {idx}/{len(wav_files)}] {wav_path.name} ({dur}s): {text!r}")
            continue

        results.append(
            {
                "src_path": wav_path,
                "filename": wav_path.name,
                "text": text,
                "duration_sec": dur,
                "peak_db": peak_db,
            }
        )
        if args.dry_run or idx <= 5 or idx % 20 == 0 or idx == len(wav_files):
            elapsed = time.perf_counter() - t_start
            print(f"[{idx}/{len(wav_files)} | {elapsed:.1f}s] {wav_path.name} ({dur}s): {text}")

    total_sec = round(sum(r["duration_sec"] for r in results), 2)
    print(f"\nKept {len(results)} clips ({round(total_sec / 60.0, 2)} min), skipped {skipped}.")

    if args.dry_run:
        return

    # Populate Web App dataset (data/dataset/)
    root = Path(__file__).resolve().parent.parent
    ds_dir = root / "data" / "dataset"
    wavs_dir = ds_dir / "wavs"
    if wavs_dir.exists():
        shutil.rmtree(wavs_dir)
    wavs_dir.mkdir(parents=True, exist_ok=True)

    clips_index = []
    now_str = time.strftime("%Y-%m-%d %H:%M:%S")
    for new_i, item in enumerate(results, 1):
        clip_id = f"clip_{new_i:04d}"
        out_name = f"{clip_id}.wav"
        shutil.copy2(item["src_path"], wavs_dir / out_name)
        clips_index.append(
            {
                "id": clip_id,
                "filename": out_name,
                "text": item["text"],
                "prompt_index": None,
                "created_at": now_str,
                "duration_sec": item["duration_sec"],
                "sample_rate": 16000,
                "channels": 1,
                "peak_db": item["peak_db"],
                "warnings": [],
            }
        )

    (ds_dir / "clips.json").write_text(
        json.dumps(clips_index, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with (ds_dir / "metadata.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file_name", "transcription"])
        for c in clips_index:
            w.writerow([f"wavs/{c['filename']}", c["text"]])

    # Export ready-to-train Hugging Face audiofolder ZIP
    zip_out = root / "data" / "telugu_voice_dataset.zip"
    with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        csv_lines = ["file_name,transcription"]
        import io as _io
        cbuf = _io.StringIO()
        cw = csv.writer(cbuf)
        cw.writerow(["file_name", "transcription"])
        for c in clips_index:
            zf.write(wavs_dir / c["filename"], arcname=f"train/{c['filename']}")
            cw.writerow([c["filename"], c["text"]])
        zf.writestr("train/metadata.csv", cbuf.getvalue().encode("utf-8"))

    size_mb = zip_out.stat().st_size / (1024 * 1024)
    print(f"Saved dataset to {ds_dir} and exported {zip_out} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
