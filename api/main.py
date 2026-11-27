"""FastAPI backend. Run from project root:  uvicorn api.main:app --port 8000"""
import io
import sqlite3
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import List

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import prediction  # noqa: E402

NEW_DATA = ROOT / "data" / "new_data"
DB_PATH = ROOT / "data" / "uploads.db"
app = FastAPI(title="Audio Classification API")
START = time.time()
retrain_state = {"status": "idle", "result": None}


def init_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS uploads (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   label TEXT NOT NULL,
                   filename TEXT NOT NULL,
                   saved_path TEXT NOT NULL,
                   uploaded_at TEXT NOT NULL)"""
        )


def record_upload(label, filename, saved_path):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT INTO uploads (label, filename, saved_path, uploaded_at) VALUES (?, ?, ?, ?)",
            (label, filename, str(saved_path), datetime.now().isoformat(timespec="seconds")),
        )


init_db()


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": prediction.model_available(),
            "uptime_seconds": round(time.time() - START)}


@app.get("/metrics")
def metrics():
    if not prediction.model_available():
        raise HTTPException(404, "No trained model found.")
    return prediction.get_metadata()


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".wav"):
        raise HTTPException(400, "Only .wav files are supported.")
    if not prediction.model_available():
        raise HTTPException(503, "Model not trained yet.")
    data = await file.read()
    try:
        return prediction.predict(io.BytesIO(data))
    except Exception as e:  # unreadable audio
        raise HTTPException(400, f"Could not process audio: {e}")


@app.post("/upload-data")
async def upload_data(label: str = Form(...), files: List[UploadFile] = File(...)):
    classes = prediction.get_metadata().get("classes", [])
    if label not in classes:
        raise HTTPException(400, f"Unknown label '{label}'. Valid: {classes}")
    dest = NEW_DATA / label
    dest.mkdir(parents=True, exist_ok=True)
    saved = 0
    for f in files:
        if f.filename.lower().endswith(".wav"):
            path = dest / Path(f.filename).name
            path.write_bytes(await f.read())
            record_upload(label, path.name, path)
            saved += 1
    return {"saved": saved, "label": label}


@app.get("/uploads")
def uploads():
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT id, label, filename, uploaded_at FROM uploads ORDER BY id DESC LIMIT 200"
        ).fetchall()
    return {"count": len(rows), "uploads": [dict(r) for r in rows]}


def _run_retrain():
    import retraining
    try:
        result = retraining.retrain()
        retrain_state["result"] = result
        status = result.get("status")
        if status == "accepted":
            prediction.get_model(reload=True)
            retrain_state["status"] = "done"
        elif status in {"rejected", "skipped"}:
            retrain_state["status"] = status
        else:
            raise RuntimeError(f"Unexpected retraining status: {status}")
    except Exception as e:
        retrain_state.update(status="failed", result={"error": str(e)})


@app.post("/retrain")
def retrain():
    if retrain_state["status"] == "running":
        raise HTTPException(409, "Retraining already in progress.")
    retrain_state.update(status="running", result=None)
    threading.Thread(target=_run_retrain, daemon=True).start()
    return {"status": "started"}


@app.get("/retrain/status")
def retrain_status():
    return retrain_state
