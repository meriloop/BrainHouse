"""SQLite memory with deterministic lexical recall and weighted links."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import time
from pathlib import Path

from .semantic import Encoder, SemanticIndex

DIM = 256
REAL_EDGE = 0.60
SHADOW_EDGE = 0.35

_WORD = re.compile(r"[\w']+", re.UNICODE)


def embed(text: str) -> list[float]:
    """Hash tokens and adjacent pairs into a normalized vector."""
    v = [0.0] * DIM
    words = [w.lower() for w in _WORD.findall(text)]
    for tok in words + [f"{a}_{b}" for a, b in zip(words, words[1:])]:
        h = int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=4).digest(), "big")
        v[h % DIM] += 1.0 if (h // DIM) & 1 else -1.0
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def cos(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class Brain:
    def __init__(
        self, db_path: Path, *, encoder: Encoder | None = None, semantic_floor: float = 0.3
    ):
        if not 0 <= semantic_floor <= 1:
            raise ValueError("semantic_floor must be between 0 and 1")
        self._index = SemanticIndex(encoder) if encoder is not None else None
        self._semantic_floor = semantic_floor
        self.last_retrieval = "none"
        self.db = sqlite3.connect(str(db_path))
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS nodes(
            id INTEGER PRIMARY KEY, kind TEXT, text TEXT, vec TEXT,
            energy REAL DEFAULT 1.0, created REAL, meta TEXT DEFAULT '{}');
        CREATE TABLE IF NOT EXISTS edges(
            src INTEGER, dst INTEGER, type TEXT DEFAULT 'similar',
            confidence REAL, relevance REAL DEFAULT 1.0, shadow INTEGER DEFAULT 0,
            UNIQUE(src, dst, type));
        CREATE TABLE IF NOT EXISTS events(
            id INTEGER PRIMARY KEY, ts REAL, etype TEXT, situation TEXT,
            action TEXT, outcome TEXT, consolidated INTEGER DEFAULT 0);
        """)

    def log_event(
        self, etype: str, situation: str, action: str, outcome: str | None = None
    ) -> None:
        """Record an event without calling a model."""
        with self.db:
            self.db.execute(
                "INSERT INTO events(ts, etype, situation, action, outcome) VALUES(?,?,?,?,?)",
                (time.time(), etype, situation[:200], action[:120], outcome),
            )

    def consolidate(self) -> int:
        """Group observations by action and outcome. Return the number of new patterns."""
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            return self._consolidate()

    def _consolidate(self) -> int:
        rows = self.db.execute(
            "SELECT id, situation, action, outcome FROM events WHERE consolidated=0"
        ).fetchall()
        made = 0
        for eid, situation, action, outcome in rows:
            if outcome not in ("ok", "fail"):
                self.db.execute("UPDATE events SET consolidated=1 WHERE id=?", (eid,))
                continue
            key = f"{action}|{outcome}"
            hit = self.db.execute(
                "SELECT id, meta FROM nodes WHERE kind='pattern' AND json_extract(meta,'$.key')=?",
                (key,),
            ).fetchone()
            if hit:
                meta = json.loads(hit[1])
                meta["evidence_n"] = meta.get("evidence_n", 1) + 1
                self.db.execute(
                    "UPDATE nodes SET meta=?, energy=energy+0.2 WHERE id=?",
                    (json.dumps(meta, ensure_ascii=False), hit[0]),
                )
            else:
                verb = "Success" if outcome == "ok" else "Failure"
                self._insert(
                    f"{verb}: {action} — {situation}",
                    kind="pattern",
                    meta={"key": key, "evidence_n": 1, "outcome": outcome},
                )
                made += 1
            self.db.execute("UPDATE events SET consolidated=1 WHERE id=?", (eid,))
        return made

    def sleep(self, factor: float = 0.98) -> dict:
        """Consolidate events and decay memory weights."""
        if not 0 <= factor <= 1:
            raise ValueError("factor must be between 0 and 1")
        new_patterns = self.consolidate()
        self.decay(factor)
        return {"new_patterns": new_patterns, **self.stats()}

    def add(self, text: str, kind: str = "thought", meta: dict | None = None) -> int:
        with self.db:
            return self._insert(text, kind, meta)

    def _insert(self, text: str, kind: str, meta: dict | None) -> int:
        vec = embed(text)
        cur = self.db.execute(
            "INSERT INTO nodes(kind, text, vec, created, meta) VALUES(?,?,?,?,?)",
            (
                kind,
                text,
                json.dumps(vec),
                time.time(),
                json.dumps(meta or {}, ensure_ascii=False),
            ),
        )
        nid = cur.lastrowid
        self._auto_link(nid, vec)
        return nid

    def _auto_link(self, nid: int, vec: list[float]) -> None:
        """Store similar items as links or tentative links."""
        for oid, ovec in self.db.execute("SELECT id, vec FROM nodes WHERE id != ?", (nid,)):
            c = cos(vec, json.loads(ovec))
            if c >= SHADOW_EDGE:
                self.db.execute(
                    "INSERT OR IGNORE INTO edges(src,dst,confidence,shadow) VALUES(?,?,?,?)",
                    (nid, oid, round(c, 3), 0 if c >= REAL_EDGE else 1),
                )

    def recall(self, query: str, k: int = 5, kinds: tuple | None = None) -> list[dict]:
        """Rank by cosine similarity and energy, then reinforce the hits."""
        self.last_retrieval = "none"
        if k < 1 or kinds == () or not query.strip():
            return []
        sql, args = "SELECT id, kind, text, vec, energy FROM nodes", ()
        if kinds:
            sql += f" WHERE kind IN ({','.join('?' * len(kinds))})"
            args = tuple(kinds)
        rows = self.db.execute(sql, args).fetchall()
        if not rows:
            return []
        similarities = None
        if self._index is not None:
            try:
                similarities = self._index.similarities(query, [(r[0], r[2]) for r in rows])
            except Exception:
                # A failed batch must never mix scores from different spaces.
                self._index.clear()
                self.last_retrieval = "lexical-fallback"
        else:
            self.last_retrieval = "lexical"
        if similarities is None:
            qv = embed(query)
            similarities = [cos(qv, json.loads(r[3])) for r in rows]
        else:
            self.last_retrieval = "semantic"

        scored = []
        for similarity, row in zip(similarities, rows, strict=True):
            score = similarity * (0.5 + 0.5 * min(row[4], 2.0))
            if self.last_retrieval == "semantic":
                if similarity <= self._semantic_floor:
                    continue
            elif score <= 0.05:
                continue
            scored.append((score, row))
        scored.sort(key=lambda x: (-x[0], x[1][0]))
        hits = []
        for score, (nid, kind, text, _, _) in scored[:k]:
            self.db.execute("UPDATE nodes SET energy = energy + 0.1 WHERE id = ?", (nid,))
            hits.append({"id": nid, "kind": kind, "text": text, "score": round(score, 3)})
        self.db.commit()
        return hits

    def decay(self, factor: float = 0.98) -> None:
        """Reduce memory weights and promote near-threshold links."""
        if not 0 <= factor <= 1:
            raise ValueError("factor must be between 0 and 1")
        self.db.execute("UPDATE nodes SET energy = energy * ?", (factor,))
        self.db.execute(
            "UPDATE edges SET shadow = 0 WHERE shadow = 1 AND confidence >= ?",
            (REAL_EDGE - 0.05,),
        )
        self.db.commit()

    def close(self) -> None:
        if self._index is not None:
            self._index.clear()
        self.db.close()

    def stats(self) -> dict:
        n = self.db.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
        e, s = self.db.execute("SELECT SUM(shadow=0), SUM(shadow=1) FROM edges").fetchone() or (
            0,
            0,
        )
        return {"nodes": n, "edges": e or 0, "shadow_edges": s or 0}
