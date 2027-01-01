#!/usr/bin/env python3
"""FastAPI Web Studio for Synthetic Image Data Generator.

Run locally with:
    python3 -m uvicorn app:app --host 0.0.0.0 --port 8000
Then open http://localhost:8000 in your browser.
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
import shutil
import tempfile
import time
import uuid
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

from data_generator.config import GeneratorConfig, VALID_MODES, VALID_PRESETS
from data_generator.diffusion_backend import is_diffusion_backend_available
from data_generator.gan_backend import is_gan_backend_available
from data_generator.pipeline import DataGeneratorPipeline
from generate_data import _create_demo_dataset


BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
SESSIONS_ROOT = Path(tempfile.gettempdir()) / "synthetic_image_studio_sessions"
SESSIONS_ROOT.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB per file
SESSION_TTL_SECONDS = 4 * 3600  # 4 hours
SAFE_ID_RE = re.compile(r"^[a-f0-9]{12,32}$")

app = FastAPI(title="Synthetic Image Data Generator Studio", version="1.1.0")
app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


class GenerateRequest(BaseModel):
    mode: str = "hybrid"
    preset: str = "photoreal_medical"
    target_per_class: int = Field(default=30, ge=1, le=500)
    image_size: int = Field(default=128, ge=32, le=512)
    enable_realism_ops: bool = True
    enable_tone_transfer: bool = True
    tone_transfer_strength: float = Field(default=0.45, ge=0.0, le=1.0)
    gan_ratio: float = Field(default=0.5, ge=0.0, le=1.0)
    min_gan_samples: int = Field(default=50, ge=5, le=1000)
    gan_epochs: int = Field(default=100, ge=1, le=1000)
    latent_dim: int = Field(default=128, ge=8, le=512)
    diffusion_mode: str = "auto"
    diffusion_model_id: Optional[str] = None
    diffusion_prompt: Optional[str] = None
    diffusion_strength: float = Field(default=0.45, ge=0.15, le=0.85)
    diffusion_steps: int = Field(default=28, ge=5, le=100)
    lora_path: Optional[str] = None
    lora_scale: float = Field(default=0.85, ge=0.1, le=1.5)
    min_hash_distance: int = Field(default=2, ge=0, le=64)
    min_seed_hash_distance: int = Field(default=1, ge=0, le=64)
    min_sharpness: float = Field(default=1.5, ge=0.0, le=100.0)
    min_contrast_std: float = Field(default=5.0, ge=0.0, le=128.0)
    max_clipped_ratio: float = Field(default=0.25, ge=0.0, le=1.0)
    include_original_seeds: bool = False
    seed: int = 42


class DownloadRequest(BaseModel):
    excluded: List[str] = Field(default_factory=list)


def _sanitize_label(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", (raw or "").strip().lower()).strip("_-")
    return cleaned[:48] or "default"


def _sanitize_filename(raw: str) -> str:
    name = os.path.basename(raw or "image.png")
    stem, ext = os.path.splitext(name)
    safe_stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", stem).strip("_-") or "img"
    safe_ext = ext.lower() if ext.lower() in ALLOWED_EXTENSIONS else ".png"
    return f"{safe_stem[:60]}{safe_ext}"


def _cleanup_old_sessions() -> None:
    now = time.time()
    try:
        for entry in SESSIONS_ROOT.iterdir():
            if entry.is_dir() and (now - entry.stat().st_mtime) > SESSION_TTL_SECONDS:
                shutil.rmtree(entry, ignore_errors=True)
    except OSError:
        pass


def _session_dir(session_id: str, must_exist: bool = True) -> Path:
    if not SAFE_ID_RE.match(session_id):
        raise HTTPException(status_code=400, detail="Invalid session ID.")
    path = (SESSIONS_ROOT / session_id).resolve()
    if SESSIONS_ROOT.resolve() not in path.parents:
        raise HTTPException(status_code=400, detail="Invalid session path.")
    if must_exist and not path.is_dir():
        raise HTTPException(status_code=404, detail="Session not found or expired.")
    return path


def _safe_child(parent: Path, *parts: str) -> Path:
    candidate = parent.joinpath(*parts).resolve()
    if parent.resolve() not in candidate.parents:
        raise HTTPException(status_code=400, detail="Invalid file path.")
    return candidate


def _list_seeds(session_id: str) -> Dict:
    sdir = _session_dir(session_id)
    seeds_root = sdir / "seeds"
    classes: List[Dict] = []
    total = 0

    if seeds_root.is_dir():
        for cls_dir in sorted(seeds_root.iterdir()):
            if not cls_dir.is_dir() or cls_dir.name.startswith("."):
                continue
            files = []
            for img_path in sorted(cls_dir.iterdir()):
                if not img_path.is_file() or img_path.suffix.lower() not in ALLOWED_EXTENSIONS:
                    continue
                files.append({
                    "filename": img_path.name,
                    "url": f"/api/sessions/{session_id}/seeds/{cls_dir.name}/{img_path.name}",
                })
            if files:
                total += len(files)
                warning = None
                if len(files) < 20:
                    warning = "Under 20 images — augmentation mode gives the cleanest results."
                elif len(files) < 50:
                    warning = "Small seed count — hybrid mode uses augmentation unless threshold is lowered."
                classes.append({
                    "class_name": cls_dir.name,
                    "count": len(files),
                    "warning": warning,
                    "images": files,
                })

    return {"session_id": session_id, "total_seeds": total, "classes": classes}


STUDIO_MODE = os.environ.get("STUDIO_MODE", "local").strip().lower()
if STUDIO_MODE not in ("local", "server"):
    STUDIO_MODE = "local"


@app.get("/")
def serve_index():
    index_file = WEB_DIR / "index.html"
    if not index_file.is_file():
        raise HTTPException(status_code=404, detail="Frontend not built.")
    return FileResponse(str(index_file))


@app.get("/api/status")
def api_status():
    gan_ok, gan_reason = is_gan_backend_available()
    diff_ok, diff_reason = is_diffusion_backend_available()
    return {
        "studio_mode": STUDIO_MODE,
        "privacy_mode": "local_only" if STUDIO_MODE == "local" else "hosted_server",
        "gan_available": gan_ok,
        "gan_status": gan_reason,
        "diffusion_available": diff_ok,
        "diffusion_status": diff_reason,
        "modes": list(VALID_MODES),
        "presets": list(VALID_PRESETS),
        "image_sizes": [64, 128, 256],
    }


@app.post("/api/sessions")
def create_session():
    _cleanup_old_sessions()
    session_id = uuid.uuid4().hex[:16]
    sdir = _session_dir(session_id, must_exist=False)
    (sdir / "seeds").mkdir(parents=True, exist_ok=True)
    (sdir / "runs").mkdir(parents=True, exist_ok=True)
    return _list_seeds(session_id)


@app.get("/api/sessions/{session_id}/seeds")
def get_seeds(session_id: str):
    return _list_seeds(session_id)


@app.post("/api/sessions/{session_id}/upload")
async def upload_seeds(
    session_id: str,
    class_name: str = Form("default"),
    files: List[UploadFile] = File(...),
):
    sdir = _session_dir(session_id)
    safe_class = _sanitize_label(class_name)
    cls_dir = _safe_child(sdir / "seeds", safe_class)
    cls_dir.mkdir(parents=True, exist_ok=True)

    uploaded = 0
    rejected: List[Dict[str, str]] = []

    for up in files:
        raw_name = up.filename or "upload.png"
        ext = os.path.splitext(raw_name)[1].lower()
        if ext not in ALLOWED_EXTENSIONS:
            rejected.append({"filename": raw_name, "reason": "Unsupported file type"})
            continue

        content = await up.read()
        if len(content) > MAX_UPLOAD_BYTES:
            rejected.append({"filename": raw_name, "reason": "Exceeds 20 MB limit"})
            continue

        try:
            with Image.open(io.BytesIO(content)) as img:
                img.verify()
        except Exception:
            rejected.append({"filename": raw_name, "reason": "Invalid or corrupted image"})
            continue

        safe_name = _sanitize_filename(raw_name)
        dest = cls_dir / safe_name
        # Avoid overwriting identically named files inside the same class
        if dest.exists():
            stem, dext = os.path.splitext(safe_name)
            dest = cls_dir / f"{stem}_{uuid.uuid4().hex[:6]}{dext}"

        dest.write_bytes(content)
        uploaded += 1

    # Touch session directory mtime so TTL resets on activity
    os.utime(sdir, None)
    state = _list_seeds(session_id)
    state["uploaded_count"] = uploaded
    state["rejected"] = rejected
    state["target_class"] = safe_class
    return state


@app.post("/api/sessions/{session_id}/demo")
def load_demo_seeds(session_id: str):
    sdir = _session_dir(session_id)
    seeds_root = sdir / "seeds"
    shutil.rmtree(seeds_root, ignore_errors=True)
    seeds_root.mkdir(parents=True, exist_ok=True)
    _create_demo_dataset(str(seeds_root), seeds_per_class=10, size=128)
    os.utime(sdir, None)
    return _list_seeds(session_id)


@app.delete("/api/sessions/{session_id}/seeds")
def clear_all_seeds(session_id: str):
    sdir = _session_dir(session_id)
    shutil.rmtree(sdir / "seeds", ignore_errors=True)
    (sdir / "seeds").mkdir(parents=True, exist_ok=True)
    return _list_seeds(session_id)


@app.delete("/api/sessions/{session_id}/seeds/{class_name}")
def delete_class_seeds(session_id: str, class_name: str):
    sdir = _session_dir(session_id)
    safe_class = _sanitize_label(class_name)
    cls_dir = _safe_child(sdir / "seeds", safe_class)
    if cls_dir.is_dir():
        shutil.rmtree(cls_dir, ignore_errors=True)
    return _list_seeds(session_id)


@app.delete("/api/sessions/{session_id}/seeds/{class_name}/{filename}")
def delete_single_seed(session_id: str, class_name: str, filename: str):
    sdir = _session_dir(session_id)
    safe_class = _sanitize_label(class_name)
    img_path = _safe_child(sdir / "seeds", safe_class, os.path.basename(filename))
    if img_path.is_file():
        img_path.unlink()
        parent = img_path.parent
        if parent.is_dir() and not any(parent.iterdir()):
            parent.rmdir()
    return _list_seeds(session_id)


@app.get("/api/sessions/{session_id}/seeds/{class_name}/{filename}")
def serve_seed_image(session_id: str, class_name: str, filename: str):
    sdir = _session_dir(session_id)
    img_path = _safe_child(sdir / "seeds", _sanitize_label(class_name), os.path.basename(filename))
    if not img_path.is_file():
        raise HTTPException(status_code=404, detail="Seed image not found.")
    return FileResponse(str(img_path))


@app.post("/api/sessions/{session_id}/generate")
def generate_dataset(session_id: str, req: GenerateRequest):
    sdir = _session_dir(session_id)
    seed_state = _list_seeds(session_id)
    if seed_state["total_seeds"] == 0:
        raise HTTPException(status_code=400, detail="Please upload at least one image before generating.")

    if req.mode not in VALID_MODES:
        raise HTTPException(status_code=400, detail=f"Invalid mode '{req.mode}'.")
    if req.preset not in VALID_PRESETS:
        raise HTTPException(status_code=400, detail=f"Invalid preset '{req.preset}'.")

    run_id = uuid.uuid4().hex[:12]
    run_dir = _safe_child(sdir / "runs", run_id)
    run_dir.mkdir(parents=True, exist_ok=True)

    cfg = GeneratorConfig(
        input_dir=str(sdir / "seeds"),
        output_dir=str(run_dir),
        mode=req.mode,
        preset=req.preset,
        target_per_class=req.target_per_class,
        image_size=req.image_size,
        enable_realism_ops=req.enable_realism_ops,
        enable_tone_transfer=req.enable_tone_transfer,
        tone_transfer_strength=req.tone_transfer_strength,
        gan_ratio=req.gan_ratio,
        min_gan_samples=req.min_gan_samples,
        gan_epochs=req.gan_epochs,
        latent_dim=req.latent_dim,
        diffusion_mode=req.diffusion_mode,
        diffusion_model_id=req.diffusion_model_id or None,
        diffusion_prompt=req.diffusion_prompt or None,
        diffusion_strength=req.diffusion_strength,
        diffusion_steps=req.diffusion_steps,
        lora_path=req.lora_path or None,
        lora_scale=req.lora_scale,
        min_hash_distance=req.min_hash_distance,
        min_seed_hash_distance=req.min_seed_hash_distance,
        min_sharpness=req.min_sharpness,
        min_contrast_std=req.min_contrast_std,
        max_clipped_ratio=req.max_clipped_ratio,
        include_original_seeds=req.include_original_seeds,
        seed=req.seed,
        export_contact_sheet=True,
        contact_sheet_samples_per_class=6,
    )

    started = time.perf_counter()
    try:
        report = DataGeneratorPipeline(cfg).run()
    except (ValueError, RuntimeError) as exc:
        shutil.rmtree(run_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=str(exc))
    elapsed_sec = round(time.perf_counter() - started, 2)

    items: List[Dict] = []
    manifest_file = run_dir / "manifest.csv"
    if manifest_file.is_file():
        with open(manifest_file, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rel = row["filename"].replace("\\", "/")
                parts = rel.split("/", 1)
                if len(parts) != 2:
                    continue
                cls_name, fname = parts
                items.append({
                    **row,
                    "rel_path": rel,
                    "url": f"/api/sessions/{session_id}/generated/{run_id}/{cls_name}/{fname}",
                })

    os.utime(sdir, None)
    perf = report.get("performance", {})
    response_payload = {
        "session_id": session_id,
        "run_id": run_id,
        "studio_mode": STUDIO_MODE,
        "elapsed_seconds": elapsed_sec,
        "throughput_img_per_sec": perf.get("throughput_img_per_sec"),
        "total_generated_images": report["total_generated_images"],
        "evaluation_summary": report.get("evaluation_summary"),
        "gan_backend_available": report["gan_backend_available"],
        "gan_backend_status": report["gan_backend_status"],
        "diffusion_backend_available": report["diffusion_backend_available"],
        "diffusion_backend_status": report["diffusion_backend_status"],
        "contact_sheet_url": (
            f"/api/sessions/{session_id}/contact-sheet/{run_id}"
            if report.get("contact_sheet_path")
            else None
        ),
        "download_url": f"/api/sessions/{session_id}/download/{run_id}",
        "classes": report["classes"],
        "config": report["config"],
        "items": items,
    }
    # Policy: expose detailed latency, memory & compute device ONLY in local/on-device mode.
    # In shared server mode, hide internal memory consumption from end users.
    if STUDIO_MODE == "local":
        response_payload["resource_metrics"] = {
            "avg_latency_ms": perf.get("avg_latency_ms"),
            "avg_latency_us": perf.get("avg_latency_us"),
            "peak_memory_kb": perf.get("peak_memory_kb"),
            "peak_memory_mb": perf.get("peak_memory_mb"),
            "compute_device": perf.get("compute_device"),
        }
    return response_payload


@app.get("/api/sessions/{session_id}/generated/{run_id}/{class_name}/{filename}")
def serve_generated_image(session_id: str, run_id: str, class_name: str, filename: str):
    if not SAFE_ID_RE.match(run_id):
        raise HTTPException(status_code=400, detail="Invalid run ID.")
    sdir = _session_dir(session_id)
    img_path = _safe_child(
        sdir / "runs" / run_id,
        _sanitize_label(class_name),
        os.path.basename(filename),
    )
    if not img_path.is_file():
        raise HTTPException(status_code=404, detail="Generated image not found.")
    return FileResponse(str(img_path))


@app.get("/api/sessions/{session_id}/contact-sheet/{run_id}")
def serve_contact_sheet(session_id: str, run_id: str):
    if not SAFE_ID_RE.match(run_id):
        raise HTTPException(status_code=400, detail="Invalid run ID.")
    sdir = _session_dir(session_id)
    cs_path = _safe_child(sdir / "runs" / run_id, "contact_sheet.png")
    if not cs_path.is_file():
        raise HTTPException(status_code=404, detail="Contact sheet not found.")
    return FileResponse(str(cs_path), media_type="image/png")


@app.post("/api/sessions/{session_id}/download/{run_id}")
def download_zip(
    session_id: str,
    run_id: str,
    payload: Optional[DownloadRequest] = Body(default=None),
):
    if not SAFE_ID_RE.match(run_id):
        raise HTTPException(status_code=400, detail="Invalid run ID.")
    sdir = _session_dir(session_id)
    run_dir = _safe_child(sdir / "runs", run_id)
    if not run_dir.is_dir():
        raise HTTPException(status_code=404, detail="Run not found.")

    excluded = {p.replace("\\", "/") for p in (payload.excluded if payload else [])}

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        manifest_path = run_dir / "manifest.csv"
        kept_rows = []
        fieldnames = None
        if manifest_path.is_file():
            with open(manifest_path, encoding="utf-8") as f:
                reader = csv.DictReader(f)
                fieldnames = reader.fieldnames
                for row in reader:
                    rel = row["filename"].replace("\\", "/")
                    if rel in excluded:
                        continue
                    kept_rows.append(row)
                    img_file = run_dir / rel
                    if img_file.is_file():
                        zf.write(img_file, arcname=rel)

        if fieldnames and kept_rows:
            csv_buf = io.StringIO()
            writer = csv.DictWriter(csv_buf, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(kept_rows)
            zf.writestr("manifest.csv", csv_buf.getvalue())

        report_path = run_dir / "summary_report.json"
        if report_path.is_file():
            data = json.loads(report_path.read_text(encoding="utf-8"))
            data["exported_after_review"] = len(kept_rows)
            data["excluded_count"] = len(excluded)
            zf.writestr("summary_report.json", json.dumps(data, indent=2))

        cs_path = run_dir / "contact_sheet.png"
        if cs_path.is_file():
            zf.write(cs_path, arcname="contact_sheet.png")

    buf.seek(0)
    filename = f"synthetic_dataset_{run_id}.zip"
    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
