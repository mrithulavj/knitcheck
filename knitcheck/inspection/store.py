"""SQLite record of every inspected roll."""
from __future__ import annotations

import json
import secrets
import sqlite3
from datetime import datetime
from pathlib import Path

import cv2

from knitcheck.config import ROOT

VAR = ROOT / "var"
_SCHEMA = """
CREATE TABLE IF NOT EXISTS rolls (
  roll_id TEXT PRIMARY KEY, reference TEXT, fabric TEXT, started TEXT, finished TEXT, source TEXT,
  detector TEXT, detector_kind TEXT, trained INTEGER, provenance TEXT, threshold REAL,
  length_m REAL, width_mm REAL, position_method TEXT, frames INTEGER, summary TEXT, status TEXT);
CREATE TABLE IF NOT EXISTS defects (
  roll_id TEXT REFERENCES rolls(roll_id), number INTEGER, category TEXT, position_m REAL, across_mm REAL,
  length_mm REAL, width_mm REAL, confidence REAL, frames_seen INTEGER, crop TEXT, PRIMARY KEY (roll_id, number));
"""


def new_roll_id(now: datetime | None = None) -> str:
    return f"KC-{(now or datetime.now()):%Y%m%d-%H%M%S}-{secrets.token_hex(2).upper()}"


class Store:
    def __init__(self, folder: Path = VAR):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.executescript(_SCHEMA)

    def _db(self):
        db = sqlite3.connect(self.folder / "knitcheck.db", timeout=10)
        db.row_factory = sqlite3.Row
        return db

    def save_roll(self, roll: dict, defects: list[dict]) -> None:
        """Writes the roll and its defects in one transaction."""
        crops = self.folder / "crops" / roll["roll_id"]
        rows = []
        for d in defects:
            d, path, crop = dict(d), "", d.get("crop")
            if crop is not None and crop.size:
                crops.mkdir(parents=True, exist_ok=True)
                path = str(crops / f"{d['number']:03d}.jpg")
                cv2.imwrite(path, crop)
            d["crop"], d["roll_id"] = path, roll["roll_id"]
            rows.append(d)
        r = {**roll, "summary": json.dumps(roll["summary"])}
        db = self._db()
        try:
            with db:
                db.execute(f"INSERT INTO rolls ({','.join(r)}) VALUES ({','.join(':' + k for k in r)})", r)
                for d in rows:
                    db.execute(f"INSERT INTO defects ({','.join(d)}) VALUES ({','.join(':' + k for k in d)})", d)
        finally:
            db.close()

    def rolls(self) -> list[dict]:
        db = self._db()
        try:
            return [self._roll(r) for r in db.execute("SELECT * FROM rolls ORDER BY started DESC")]
        finally:
            db.close()

    @staticmethod
    def _roll(r) -> dict:
        return {**dict(r), "summary": json.loads(r["summary"])}

    def roll(self, roll_id: str) -> tuple[dict, list[dict]]:
        db = self._db()
        try:
            r = db.execute("SELECT * FROM rolls WHERE roll_id=?", (roll_id,)).fetchone()
            if r is None:
                raise KeyError(roll_id)
            ds = db.execute("SELECT * FROM defects WHERE roll_id=? ORDER BY number", (roll_id,)).fetchall()
            return self._roll(r), [dict(d) for d in ds]
        finally:
            db.close()
