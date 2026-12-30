"""
Telugu Voice Studio — Local FastAPI Web Application
"""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.dataset_manager import DatasetManager
from app.prompts_telugu import ENGLISH_PROMPTS, TELUGU_PROMPTS
from app.tts_engine import TTSEngine

ROOT_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
TRAINING_DIR = ROOT_DIR / "training"

IS_CLOUD = bool(os.environ.get("VERCEL") or os.environ.get("VERCEL_ENV"))
RUNTIME_BASE = Path("/tmp/telugu-voice-studio") if IS_CLOUD else ROOT_DIR
DATA_DIR = RUNTIME_BASE / "data"
MODELS_DIR = RUNTIME_BASE / "models"
OUTPUTS_DIR = RUNTIME_BASE / "outputs"

DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Telugu Voice Studio", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

tts_engine = TTSEngine(models_dir=MODELS_DIR, outputs_dir=OUTPUTS_DIR)
dataset_manager = DatasetManager(data_dir=DATA_DIR)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/media/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")
app.mount(
    "/media/dataset",
    StaticFiles(directory=str(dataset_manager.wavs_dir)),
    name="dataset_wavs",
)


class GenerateRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=25000)
    model_id: Optional[str] = Field(default=None)
    output_format: str = Field(default="mp3")
    speaking_rate: float = Field(default=1.0, ge=0.5, le=1.8)
    noise_scale: float = Field(default=0.667, ge=0.1, le=1.2)
    noise_scale_duration: float = Field(default=0.8, ge=0.1, le=1.5)
    sentence_pause_ms: int = Field(default=260, ge=0, le=1500)


class SetDefaultModelRequest(BaseModel):
    model_id: str = Field(..., min_length=1)


class CustomPromptsRequest(BaseModel):
    raw_text: str = Field(..., min_length=1)


class UpdateClipRequest(BaseModel):
    text: str = Field(..., min_length=1)


@app.get("/", response_class=HTMLResponse)
async def serve_index() -> HTMLResponse:
    index_file = STATIC_DIR / "index.html"
    return HTMLResponse(index_file.read_text(encoding="utf-8"))


@app.get("/api/status")
async def get_status() -> Dict[str, Any]:
    runtime = tts_engine.get_runtime_info()
    models = tts_engine.list_models()
    ds = dataset_manager.get_summary()
    return {
        "runtime": runtime,
        "custom_model_count": sum(1 for m in models if m["type"] == "custom"),
        "dataset": {
            "clip_count": ds["clip_count"],
            "total_duration_min": ds["total_duration_min"],
            "readiness": ds["readiness"],
        },
    }


@app.get("/api/models")
async def list_models() -> Dict[str, Any]:
    return {
        "models": tts_engine.list_models(),
        "default_model_id": tts_engine.get_default_model_id(),
    }


@app.post("/api/models/default")
async def set_default_model(req: SetDefaultModelRequest) -> Dict[str, Any]:
    try:
        saved = tts_engine.set_default_model_id(req.model_id)
        return {"default_model_id": saved}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/tts/generate")
async def generate_speech(req: GenerateRequest) -> Dict[str, Any]:
    selected_model = req.model_id or tts_engine.get_default_model_id()
    try:
        result = tts_engine.synthesize(
            text=req.text,
            model_id=selected_model,
            output_format=req.output_format,
            speaking_rate=req.speaking_rate,
            noise_scale=req.noise_scale,
            noise_scale_duration=req.noise_scale_duration,
            sentence_pause_ms=req.sentence_pause_ms,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Speech generation failed: {exc}") from exc

    audio_bytes = result.output_path.read_bytes()
    mime_type = "audio/mpeg" if result.format == "mp3" else "audio/wav"
    # Inline base64 ensures stateless cloud deployments (like Vercel) play & download
    # reliably without depending on sticky container filesystems.
    audio_b64 = base64.b64encode(audio_bytes).decode("ascii") if len(audio_bytes) <= 3_000_000 else None

    return {
        "filename": result.filename,
        "format": result.format,
        "mime_type": mime_type,
        "duration_sec": result.duration_sec,
        "sample_rate": result.sample_rate,
        "generation_sec": result.generation_sec,
        "chunks_count": result.chunks_count,
        "device_used": result.device_used,
        "audio_url": f"/media/outputs/{result.filename}",
        "download_url": f"/api/outputs/{result.filename}/download",
        "audio_base64": audio_b64,
    }


@app.get("/api/outputs")
async def list_outputs() -> Dict[str, Any]:
    files = []
    for p in sorted(OUTPUTS_DIR.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
        if p.is_file() and p.suffix.lower() in (".wav", ".mp3"):
            st = p.stat()
            files.append(
                {
                    "filename": p.name,
                    "format": p.suffix.lstrip(".").lower(),
                    "size_kb": round(st.st_size / 1024.0, 1),
                    "created_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)),
                    "audio_url": f"/media/outputs/{p.name}",
                    "download_url": f"/api/outputs/{p.name}/download",
                }
            )
    return {"outputs": files[:30]}


@app.get("/api/outputs/{filename}/download")
async def download_output(filename: str) -> FileResponse:
    safe_name = Path(filename).name
    target = OUTPUTS_DIR / safe_name
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Audio file not found.")
    media_type = "audio/mpeg" if target.suffix.lower() == ".mp3" else "audio/wav"
    return FileResponse(path=str(target), filename=safe_name, media_type=media_type)


@app.delete("/api/outputs/{filename}")
async def delete_output(filename: str) -> Dict[str, Any]:
    safe_name = Path(filename).name
    target = OUTPUTS_DIR / safe_name
    if target.exists() and target.is_file():
        target.unlink()
        return {"deleted": True}
    raise HTTPException(status_code=404, detail="Audio file not found.")


@app.get("/api/prompts")
async def get_prompts(language: str = "tel") -> Dict[str, Any]:
    base_prompts = TELUGU_PROMPTS if language == "tel" else ENGLISH_PROMPTS
    custom = dataset_manager.get_custom_prompts()
    all_prompts = base_prompts + custom

    ds = dataset_manager.get_summary()
    recorded_texts = {c["text"].strip() for c in ds["clips"]}

    prompt_items = [
        {
            "index": idx,
            "text": text,
            "is_custom": idx >= len(base_prompts),
            "recorded": text.strip() in recorded_texts,
        }
        for idx, text in enumerate(all_prompts)
    ]
    return {"prompts": prompt_items, "total": len(prompt_items)}


@app.post("/api/prompts/custom")
async def add_custom_prompts(req: CustomPromptsRequest) -> Dict[str, Any]:
    added = dataset_manager.add_custom_prompts(req.raw_text)
    return {"added_count": len(added), "added": added}


@app.get("/api/dataset")
async def get_dataset() -> Dict[str, Any]:
    summary = dataset_manager.get_summary()
    for clip in summary["clips"]:
        clip["audio_url"] = f"/media/dataset/{clip['filename']}"
    return summary


@app.post("/api/dataset/record")
async def record_or_upload_clip(
    audio: UploadFile = File(...),
    text: str = Form(...),
    trim_silence: bool = Form(True),
    prompt_index: Optional[int] = Form(None),
) -> Dict[str, Any]:
    raw_bytes = await audio.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty audio upload.")
    try:
        clip = dataset_manager.save_clip(
            audio_bytes=raw_bytes,
            original_filename=audio.filename or "recording.webm",
            text=text,
            trim_silence=trim_silence,
            prompt_index=prompt_index,
        )
        clip["audio_url"] = f"/media/dataset/{clip['filename']}"
        return {"clip": clip}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.put("/api/dataset/clip/{clip_id}")
async def update_clip(clip_id: str, req: UpdateClipRequest) -> Dict[str, Any]:
    try:
        clip = dataset_manager.update_clip_text(clip_id, req.text)
        clip["audio_url"] = f"/media/dataset/{clip['filename']}"
        return {"clip": clip}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/dataset/clip/{clip_id}")
async def delete_clip(clip_id: str) -> Dict[str, Any]:
    if dataset_manager.delete_clip(clip_id):
        return {"deleted": True}
    raise HTTPException(status_code=404, detail="Clip not found.")


@app.get("/api/dataset/export")
async def export_dataset_zip() -> Response:
    try:
        zip_bytes = dataset_manager.export_training_zip()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="telugu_voice_dataset.zip"'},
    )


@app.post("/api/models/import")
async def import_custom_model(
    model_zip: UploadFile = File(...),
    name: str = Form(...),
    language: str = Form("tel"),
    description: str = Form("Custom fine-tuned voice model"),
) -> Dict[str, Any]:
    name = name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Voice name is required.")

    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    if not slug:
        slug = f"voice-{int(time.time())}"

    dest_dir = MODELS_DIR / slug
    if dest_dir.exists():
        slug = f"{slug}-{int(time.time()) % 10000}"
        dest_dir = MODELS_DIR / slug

    raw_bytes = await model_zip.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded ZIP file is empty.")

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        zip_path = tmp_path / "upload.zip"
        zip_path.write_bytes(raw_bytes)

        extract_root = tmp_path / "extracted"
        extract_root.mkdir()
        try:
            with zipfile.ZipFile(zip_path, "r") as zf:
                for member in zf.infolist():
                    # Prevent zip-slip directory traversal
                    resolved = (extract_root / member.filename).resolve()
                    if not str(resolved).startswith(str(extract_root.resolve())):
                        raise HTTPException(status_code=400, detail="Invalid ZIP path detected.")
                zf.extractall(extract_root)
        except zipfile.BadZipFile as exc:
            raise HTTPException(status_code=400, detail="Uploaded file is not a valid ZIP archive.") from exc

        # Find the directory containing config.json
        config_files = list(extract_root.rglob("config.json"))
        if not config_files:
            raise HTTPException(
                status_code=400,
                detail="No Hugging Face VITS 'config.json' found inside the ZIP.",
            )
        model_src_dir = config_files[0].parent
        has_weights = (
            (model_src_dir / "model.safetensors").exists()
            or (model_src_dir / "pytorch_model.bin").exists()
        )
        if not has_weights:
            raise HTTPException(
                status_code=400,
                detail="Model weights ('model.safetensors' or 'pytorch_model.bin') not found in ZIP.",
            )

        shutil.copytree(model_src_dir, dest_dir)

    lang_labels = {
        "tel": "Telugu (తెలుగు)",
        "eng": "English",
        "hin": "Hindi (हिन्दी)",
        "tam": "Tamil (தமிழ்)",
        "kan": "Kannada (ಕನ್ನಡ)",
        "mal": "Malayalam (മലയാളം)",
    }
    meta = {
        "name": name,
        "language": language,
        "language_label": lang_labels.get(language, language.upper()),
        "description": description.strip() or "Custom fine-tuned voice model.",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (dest_dir / "voice_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    model_id = f"custom:{slug}"
    tts_engine.set_default_model_id(model_id)

    return {"imported": True, "model_id": model_id, "slug": slug, "meta": meta, "is_default": True}


@app.delete("/api/models/{slug}")
async def delete_custom_model(slug: str) -> Dict[str, Any]:
    safe_slug = Path(slug).name
    target = MODELS_DIR / safe_slug
    if not target.exists() or not target.is_dir():
        raise HTTPException(status_code=404, detail="Custom model not found.")
    shutil.rmtree(target)
    return {"deleted": True}


@app.get("/api/training/notebook")
async def download_colab_notebook() -> FileResponse:
    nb_path = TRAINING_DIR / "train_telugu_voice_colab.ipynb"
    if not nb_path.exists():
        raise HTTPException(status_code=404, detail="Training notebook not found.")
    return FileResponse(
        path=str(nb_path),
        filename="train_telugu_voice_colab.ipynb",
        media_type="application/x-ipynb+json",
    )
