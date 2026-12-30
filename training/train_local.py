"""
Local VITS fine-tuning helper for Telugu Voice Studio.

Note on hardware:
- Full VITS adversarial fine-tuning works best on an 8 GB+ NVIDIA GPU (or free Google Colab T4 16 GB).
- On a 4 GB VRAM GPU (such as GTX 1650), use Google Colab (training/train_telugu_voice_colab.ipynb)
  for smooth 20-30 minute training, OR run this script inside WSL2 / Linux with --batch-size 2.

Usage:
    python training/train_local.py --dataset-zip path/to/telugu_voice_dataset.zip --voice-name "My Telugu Voice"
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
WORK_DIR = ROOT_DIR / "training" / "_work"
MODELS_DIR = ROOT_DIR / "models"


def run_cmd(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"\n>>> Running: {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None)
    if proc.returncode != 0:
        raise SystemExit(f"Command failed with exit code {proc.returncode}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a custom MMS-TTS VITS voice locally.")
    parser.add_argument("--dataset-zip", required=True, help="Path to telugu_voice_dataset.zip exported from the web app.")
    parser.add_argument("--voice-name", required=True, help="Display name for your trained voice.")
    parser.add_argument("--language", default="tel", choices=["tel", "eng", "hin", "tam", "kan", "mal"])
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=2, help="Use 2 on 4GB VRAM, 8 on 12-16GB VRAM.")
    parser.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps.")
    parser.add_argument("--lr", type=float, default=2e-5)
    args = parser.parse_args()

    zip_path = Path(args.dataset_zip).resolve()
    if not zip_path.exists():
        raise SystemExit(f"Dataset ZIP not found: {zip_path}")

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    repo_dir = WORK_DIR / "finetune-hf-vits"
    dataset_dir = WORK_DIR / "dataset"
    base_dir = WORK_DIR / f"mms-tts-{args.language}-base"
    out_dir = WORK_DIR / "train_output"

    if not repo_dir.exists():
        run_cmd(["git", "clone", "https://github.com/ylacombe/finetune-hf-vits.git", str(repo_dir)])
        run_cmd([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], cwd=repo_dir)
        mono_dir = repo_dir / "monotonic_align"
        (mono_dir / "monotonic_align").mkdir(exist_ok=True)
        run_cmd([sys.executable, "setup.py", "build_ext", "--inplace"], cwd=mono_dir)

    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)
    dataset_dir.mkdir(parents=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dataset_dir)

    if not base_dir.exists():
        run_cmd(
            [
                sys.executable,
                "convert_original_discriminator_checkpoint.py",
                "--language_code",
                args.language,
                "--pytorch_dump_folder_path",
                str(base_dir),
            ],
            cwd=repo_dir,
        )

    sample_text = (
        "నమస్కారం, ఇది నా స్వంత తెలుగు వాయిస్ మోడల్ పరీక్ష."
        if args.language == "tel"
        else "Hello, this is a test of my custom voice model."
    )

    cfg = {
        "project_name": f"local_voice_{args.language}",
        "push_to_hub": False,
        "report_to": ["tensorboard"],
        "overwrite_output_dir": True,
        "output_dir": str(out_dir),
        "dataset_name": str(dataset_dir),
        "audio_column_name": "audio",
        "text_column_name": "transcription",
        "train_split_name": "train",
        "eval_split_name": "train",
        "full_generation_sample_text": sample_text,
        "max_duration_in_seconds": 20.0,
        "min_duration_in_seconds": 0.5,
        "max_tokens_length": 500,
        "model_name_or_path": str(base_dir),
        "preprocessing_num_workers": 2,
        "do_train": True,
        "do_eval": True,
        "num_train_epochs": args.epochs,
        "gradient_accumulation_steps": args.grad_accum,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": 2,
        "eval_steps": 100,
        "save_steps": 200,
        "save_total_limit": 2,
        "logging_steps": 25,
        "learning_rate": args.lr,
        "lr_scheduler_type": "constant",
        "adam_beta1": 0.8,
        "adam_beta2": 0.99,
        "weight_decay": 0.01,
        "warmup_ratio": 0.01,
        "fp16": True,
        "weight_disc": 3,
        "weight_fmaps": 1,
        "weight_gen": 1,
        "weight_kl": 1.5,
        "weight_duration": 1,
        "weight_mel": 35,
        "seed": 456,
    }

    cfg_path = WORK_DIR / "local_config.json"
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    run_cmd([sys.executable, "-m", "accelerate.commands.launch", "run_vits_finetuning.py", str(cfg_path)], cwd=repo_dir)

    # Save clean inference model directly into models/<slug>/
    from transformers import AutoTokenizer, VitsModel

    slug = re.sub(r"[^a-z0-9]+", "-", args.voice_name.lower()).strip("-") or f"voice-{int(time.time())}"
    dest = MODELS_DIR / slug
    dest.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(str(out_dir))
    mdl = VitsModel.from_pretrained(str(out_dir))
    tok.save_pretrained(str(dest))
    mdl.save_pretrained(str(dest), safe_serialization=True)

    meta = {
        "name": args.voice_name,
        "language": args.language,
        "language_label": "Telugu (తెలుగు)" if args.language == "tel" else args.language.upper(),
        "description": "Locally fine-tuned custom voice model.",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (dest / "voice_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDone! Installed custom voice into: {dest}")
    print("Restart or refresh Telugu Voice Studio to select it immediately.")


if __name__ == "__main__":
    main()
