import sqlite3
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Sign:
    id: str        # str(number), filesystem-safe
    gloss: str     # Spanish translation
    notation: str  # linguistic code
    video: str     # relative path within corpus_dir, e.g. "12/345.mp4"


def _row_to_sign(row) -> Sign:
    number = row["number"]
    s = str(number).zfill(5)
    return Sign(
        id=str(number),
        gloss=row["gloss"],
        notation=row["notation"],
        video=f"{s[:3]}/{s[3:]}.mp4",
    )


def search(db_path: Path, query: str) -> list[Sign]:
    with sqlite3.connect(db_path) as con:
        con.row_factory = sqlite3.Row
        rows = con.execute(
            "SELECT number, gloss, notation FROM signs WHERE notation LIKE ?",
            (f"%{query}%",),
        ).fetchall()
    return [_row_to_sign(r) for r in rows]


def get_sign(db_path: Path, sign_id: str) -> Sign | None:
    with sqlite3.connect(db_path) as con:
        con.row_factory = sqlite3.Row
        row = con.execute(
            "SELECT number, gloss, notation FROM signs WHERE number = ?",
            (int(sign_id),),
        ).fetchone()
    return _row_to_sign(row) if row else None
