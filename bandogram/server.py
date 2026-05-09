import os
from pathlib import Path
import asyncio
import csv

import av as _av

from . import track_video


def _read_fps(path: Path) -> float | None:
    try:
        c = _av.open(str(path))
        fps = float(c.streams.video[0].average_rate)
        c.close()
        return fps
    except Exception:
        return None

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

DATA_DIR    = Path(os.environ.get("BANDOGRAM_DATA_DIR", "data"))
DATA_INPUT  = DATA_DIR / "input"
DATA_OUTPUT = DATA_DIR / "output"
DATA_NOTES  = DATA_DIR / "notes"
VIEWER_BUILD = Path(__file__).parent / "static"

_corpus_dir_env = os.environ.get("BANDOGRAM_CORPUS_DIR")
_corpus_db_env  = os.environ.get("BANDOGRAM_CORPUS_DB")

CORPUS_MODE   = bool(_corpus_dir_env)
CORPUS_DIR    = Path(_corpus_dir_env) if _corpus_dir_env else None
CORPUS_DB     = Path(_corpus_db_env)  if _corpus_db_env  else None
CORPUS_OUTPUT = DATA_DIR / "corpus-output"

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)


@app.get("/api/config")
def get_config():
    return {"corpus": CORPUS_MODE}


@app.get("/api/videos")
def list_videos():
    if CORPUS_MODE:
        raise HTTPException(status_code=404, detail="Not available in corpus mode")
    if not DATA_OUTPUT.exists():
        return []
    return [
        {
            "name": v.stem,
            "video": f"output/{v.name}",
            "plot": f"output/{v.stem}_marginless.png",
            "violin_plot": f"output/{v.stem}_violin.png"
                           if (DATA_OUTPUT / f"{v.stem}_violin.png").exists() else None,
            "fps": _read_fps(v),
        }
        for v in sorted(DATA_OUTPUT.glob("*.mp4"))
        if (DATA_OUTPUT / f"{v.stem}_marginless.png").exists()
    ]


@app.get("/api/inputs")
def list_inputs():
    if CORPUS_MODE:
        raise HTTPException(status_code=404, detail="Not available in corpus mode")
    if not DATA_INPUT.exists():
        return []
    return [
        {
            "name": mp4.stem,
            "processed": (
                (DATA_OUTPUT / (mp4.stem + '.mp4')).exists()
                and (DATA_OUTPUT / f"{mp4.stem}_marginless.png").exists()
            ),
        }
        for mp4 in sorted(DATA_INPUT.glob("*.mp4"))
    ]


@app.post("/api/process/{name}")
async def process_video(name: str):
    try:
        output_path = DATA_OUTPUT / f"{name}.mp4"
        await asyncio.to_thread(track_video, DATA_INPUT / f"{name}.mp4", output_path, DATA_OUTPUT)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Corpus endpoints ──

@app.get("/api/corpus/search")
def corpus_search(q: str = ""):
    if not CORPUS_MODE:
        raise HTTPException(status_code=404, detail="Not available outside corpus mode")
    from .corpus import search
    signs = search(CORPUS_DB, q)
    return [
        {
            "id": s.id,
            "gloss": s.gloss,
            "notation": s.notation,
            "corpus_video": f"corpus/{s.video}",
            "video": f"corpus-output/{s.id}.mp4"
                     if (CORPUS_OUTPUT / f"{s.id}.mp4").exists() else None,
            "plot": f"corpus-output/{s.id}_marginless.png"
                    if (CORPUS_OUTPUT / f"{s.id}_marginless.png").exists() else None,
            "violin_plot": f"corpus-output/{s.id}_violin.png"
                           if (CORPUS_OUTPUT / f"{s.id}_violin.png").exists() else None,
            "fps": _read_fps(CORPUS_OUTPUT / f"{s.id}.mp4")
                   if (CORPUS_OUTPUT / f"{s.id}.mp4").exists() else None,
        }
        for s in signs
    ]


@app.post("/api/corpus/process/{sign_id}")
async def process_corpus_sign(sign_id: str):
    if not CORPUS_MODE:
        raise HTTPException(status_code=404, detail="Not available outside corpus mode")
    from .corpus import get_sign
    sign = get_sign(CORPUS_DB, sign_id)
    if sign is None:
        raise HTTPException(status_code=404, detail="Sign not found")
    source = CORPUS_DIR / sign.video
    if not source.exists():
        raise HTTPException(status_code=404, detail="Corpus video not found")
    try:
        output_path = CORPUS_OUTPUT / f"{sign_id}.mp4"
        await asyncio.to_thread(track_video, source, output_path, CORPUS_OUTPUT)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Notes ──

class Note(BaseModel):
    start: float
    end: float


def _notes_path(name: str) -> Path:
    return DATA_NOTES / f"{name}.csv"


def _read_notes(name: str) -> list[dict]:
    path = _notes_path(name)
    if not path.exists():
        return []
    with open(path, newline='') as f:
        reader = csv.DictReader(f)
        return [{"start": float(r["start"]), "end": float(r["end"])} for r in reader]


def _write_notes(name: str, notes: list[dict]):
    DATA_NOTES.mkdir(parents=True, exist_ok=True)
    with open(_notes_path(name), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=["start", "end"])
        writer.writeheader()
        writer.writerows(notes)


@app.get("/api/notes/{name}")
def get_notes(name: str):
    return _read_notes(name)


@app.post("/api/notes/{name}")
def add_note(name: str, note: Note):
    notes = _read_notes(name)
    notes.append({"start": note.start, "end": note.end})
    _write_notes(name, notes)
    return notes


@app.delete("/api/notes/{name}/{index}")
def delete_note(name: str, index: int):
    notes = _read_notes(name)
    if index < 0 or index >= len(notes):
        raise HTTPException(status_code=404, detail="Note not found")
    notes.pop(index)
    _write_notes(name, notes)
    return notes


# ── Static files and startup ──

if CORPUS_MODE:
    CORPUS_OUTPUT.mkdir(parents=True, exist_ok=True)
    app.mount("/corpus-output", StaticFiles(directory=str(CORPUS_OUTPUT)), name="corpus-output")
    app.mount("/corpus", StaticFiles(directory=str(CORPUS_DIR)), name="corpus")
else:
    DATA_INPUT.mkdir(parents=True, exist_ok=True)
    DATA_OUTPUT.mkdir(parents=True, exist_ok=True)
    app.mount("/output", StaticFiles(directory=str(DATA_OUTPUT)), name="output")
    app.mount("/input", StaticFiles(directory=str(DATA_INPUT)), name="input")

DATA_NOTES.mkdir(parents=True, exist_ok=True)

if VIEWER_BUILD.exists():
    app.mount("/", StaticFiles(directory=str(VIEWER_BUILD), html=True), name="viewer")
