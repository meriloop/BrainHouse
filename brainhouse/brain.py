"""SQLite memory with deterministic lexical recall and weighted links."""

from __future__ import annotations

import hashlib
import json
import math
import operator
import re
import sqlite3
import time
import unicodedata
from collections import Counter
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from itertools import groupby
from pathlib import Path
from typing import NamedTuple
from uuid import UUID

from ._json import parse_wire_json
from .semantic import Encoder, SemanticIndex

DIM = 256
REAL_EDGE = 0.60
SHADOW_EDGE = 0.35

_WORD = re.compile(r"[\w']+", re.UNICODE)


class EvidenceUnavailable(RuntimeError):
    """The lookup could not establish one eligible, retrievable source."""


def _tokens(text: str) -> list[str]:
    if text.isascii():
        return [word.lower() for word in _WORD.findall(text)]
    # Marks without a precomposed form belong to the preceding word.
    text = unicodedata.normalize("NFC", text)
    tokens = []
    start = None
    for index, char in enumerate(text):
        if char.isalnum() or char in "_'":
            if start is None:
                start = index
        elif start is not None and not unicodedata.category(char).startswith("M"):
            tokens.append(text[start:index].lower())
            start = None
    if start is not None:
        tokens.append(text[start:].lower())
    return tokens


def embed(text: str) -> list[float]:
    """Hash tokens and adjacent pairs into a normalized vector."""
    v = [0.0] * DIM
    words = _tokens(text)
    for tok in words + [f"{a}_{b}" for a, b in zip(words, words[1:])]:
        h = int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=4).digest(), "big")
        v[h % DIM] += 1.0 if (h // DIM) & 1 else -1.0
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def _stored_hash(text: str, raw: str) -> list[float]:
    # Old vectors may have lost combining marks. Keep historical rows intact.
    if not text.isascii() and (
        not unicodedata.is_normalized("NFC", text)
        or any(unicodedata.category(c).startswith("M") for c in text)
    ):
        return embed(text)
    return json.loads(raw)


def cos(a: list[float], b: list[float]) -> float:
    # Match sparse scoring across Python versions, including near ties.
    return math.fsum(x * y for x, y in zip(a, b))


def _compare_hashes(vector: list[float]) -> Callable[[list[float]], float]:
    """Reuse nonzero coordinates for a scan, preserving summation order."""
    active = [(i, value) for i, value in enumerate(vector) if value]

    def compare(other: list[float]) -> float:
        if len(other) != len(vector):
            return cos(vector, other)
        return math.fsum(value * other[i] for i, value in active)

    return compare


def _code_similarity(code: str, words: list[str]) -> float:
    """Cosine for one digit string without hash collisions or cancellation."""
    occurrences = words.count(code)
    if not occurrences:
        return 0.0
    singles = Counter(words)
    pairs = Counter(zip(words, words[1:]))
    squared = sum(n * n for counts in (singles, pairs) for n in counts.values())
    return occurrences / math.sqrt(squared)


def _compare_records(text: str, vector: list[float]) -> Callable[[str, str], float]:
    compare = _compare_hashes(vector)
    source = _tokens(text)

    code = text.strip()
    if code.isdecimal():
        return lambda candidate, raw: _code_similarity(code, _tokens(candidate))

    def score(candidate: str, raw: str) -> float:
        # Apply the same rule in either insertion order when building links.
        other_code = candidate.strip()
        if other_code.isdecimal():
            return _code_similarity(other_code, source)
        similarity = compare(_stored_hash(candidate, raw))
        # Different single tokens can occupy the same signed bucket. With
        # no other features present, their true lexical overlap is zero.
        if similarity > 0 and len(source) == 1:
            other = _tokens(candidate)
            if len(other) == 1 and source != other:
                return 0.0
        return similarity

    return score


def _is_han(char: str) -> bool:
    return unicodedata.name(char, "").startswith(
        ("CJK UNIFIED IDEOGRAPH-", "CJK COMPATIBILITY IDEOGRAPH-")
    )


_VARIATION_SELECTORS = re.compile(r"[\ufe00-\ufe0f\U000e0100-\U000e01ef]+")


def _han_terms(text: str):
    """Split Han runs into overlapping pairs without joining across token boundaries."""
    for token in _tokens(text):
        if token.isascii():
            yield token
            continue
        # A glyph variant must neither split a Han pair nor score as a word.
        token = _VARIATION_SELECTORS.sub(
            lambda m: "" if m.start() and _is_han(m.string[m.start() - 1]) else m[0],
            token,
        )
        for han, chars in groupby(token, key=_is_han):
            run = "".join(chars)
            if han and len(run) > 1:
                for start in range(len(run) - 1):
                    yield run[start : start + 2]
            else:
                yield run


def _word_vector(text: str, *, han=False) -> dict[str, float]:
    counts = Counter(_han_terms(text) if han else _tokens(text))
    norm = math.sqrt(sum(n * n for n in counts.values()))
    return {word: n / norm for word, n in counts.items()}


def _word_similarity(query: dict[str, float], text: str, *, han=False) -> float:
    # A permutation of identical counts must not win a tie due to summation order.
    return math.fsum(
        query.get(word, 0.0) * value for word, value in _word_vector(text, han=han).items()
    )


def normalize_kinds(kinds: tuple[str, ...] | list[str] | None) -> tuple[str, ...] | None:
    """An empty selection must never silently widen to all records."""
    if kinds is None:
        return None
    if not isinstance(kinds, (list, tuple)) or any(
        not isinstance(kind, str) or not kind.strip() for kind in kinds
    ):
        raise ValueError("Expected a list or tuple of nonempty record kinds")
    return tuple(kinds)


def proposal_references(hits: list[dict], *, before: int = 2**63) -> list[dict]:
    """Copy only public numeric fields, including for custom proposal callbacks."""
    if not isinstance(hits, list):
        raise ValueError("Invalid episode references")
    references = []
    for hit in hits:
        if not isinstance(hit, dict):
            raise ValueError("Invalid episode references")
        node_id, score = hit.get("id"), hit.get("score")
        if (
            type(node_id) is not int
            or not 0 < node_id < before
            or type(score) not in (int, float)
            or not 0 <= score <= 1.5
        ):
            raise ValueError("Invalid episode references")
        references.append({"id": node_id, "score": score})
    return references


def _known_backend(value):
    if type(value) is str and value in (
        "none",
        "lexical",
        "words",
        "semantic",
        "lexical-fallback",
        "words-fallback",
        "han_bigrams",
        "han_bigrams-fallback",
    ):
        return value
    return None


def _proposal_lookup(metadata, refs):
    """Limit historical lookup diagnostics to known labels and boolean outcomes."""
    backend = _known_backend(metadata.get("proposal_backend")) if refs is not None else None
    if backend == "none" and refs:
        backend = None
    reinforced = metadata.get("proposal_reinforced")
    if backend is None or type(reinforced) is not bool or (reinforced and not refs):
        reinforced = None
    return backend, reinforced


def _episode_metadata(raw, episode_id):
    metadata = parse_wire_json(raw or "{}")
    if not isinstance(metadata, dict):
        raise ValueError("Invalid episode metadata")
    sources = metadata.get("proposal_sources")
    refs = None if sources is None else proposal_references(sources, before=episode_id)
    backend, reinforced = _proposal_lookup(metadata, refs)
    if "selected_receipt" not in metadata:
        return refs, None, backend, reinforced
    receipt = metadata["selected_receipt"]
    if not isinstance(receipt, list) or len(receipt) != 2:
        raise ValueError("Invalid selected receipt")
    nid, token = receipt
    if (
        type(nid) is not int
        or not refs
        or not any(ref["id"] == nid for ref in refs)
        or not isinstance(token, str)
        or not re.fullmatch("[0-9a-f]{32}", token)
    ):
        raise ValueError("Invalid selected receipt")
    return refs, (nid, _round_key(UUID(hex=token))), backend, reinforced


def _episode_filter(episode_round, require_episode):
    if type(require_episode) is not bool:
        raise TypeError("require_episode must be a boolean")
    if episode_round is None:
        if require_episode:
            raise ValueError("require_episode needs an episode_round")
        return None
    return _round_key(episode_round)


def _round_key(round_id: UUID) -> bytes:
    if type(round_id) is not UUID or round_id.version != 4:
        raise ValueError("Expected a random UUID4 for this round")
    return round_id.bytes


class _EpisodeStatus(NamedTuple):
    retired: frozenset[int]
    dependent: frozenset[int]


def _latest_copies(scored):
    """Keep the first slot per episode text but return the newest eligible source."""
    result = []
    slots = {}
    for score, row in scored:
        nid, kind, text = row[:3]
        if kind == "episode":
            if text in slots:
                slot = slots[text]
                if nid > result[slot][1][0]:
                    result[slot] = (score, row)
                continue
            slots[text] = len(result)
        result.append((score, row))
    return result


def _prefer_latest_episode(scored, distinct):
    """Rotate episode candidates without moving facts or notes."""
    slots = [i for i, (_, row) in enumerate(scored) if row[1] == "episode"]
    if not slots:
        return
    newest = max(slots, key=lambda i: scored[i][1][0])
    latest = scored[newest]
    pending = latest
    for i in slots:
        scored[i], pending = pending, scored[i]
        if i == newest:
            break
        if distinct and pending[1][2] == latest[1][2]:
            # The displaced copy will be skipped by normal text deduplication.
            scored[newest] = pending
            break


class Brain:
    def __init__(
        self,
        db_path: Path,
        *,
        encoder: Encoder | None = None,
        semantic_floor: float = 0.3,
        lexical_floor: float = 0.0,
        lexical_mode: str = "hashed",
    ):
        if lexical_mode not in ("hashed", "words", "han_bigrams"):
            raise ValueError("lexical_mode must be hashed, words or han_bigrams")
        self._lexical_mode = lexical_mode
        if not 0 <= semantic_floor <= 1:
            raise ValueError("semantic_floor must be between 0 and 1")
        if not 0 <= lexical_floor <= 1:
            raise ValueError("lexical_floor must be between 0 and 1")
        self._lexical_floor = lexical_floor
        self._index = SemanticIndex(encoder) if encoder is not None else None
        self._semantic_floor = semantic_floor
        self.last_retrieval = "none"
        self._last_reinforced = False
        self.db = sqlite3.connect(str(db_path))
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS nodes(
            id INTEGER PRIMARY KEY, kind TEXT, text TEXT, vec TEXT,
            energy REAL DEFAULT 1.0, created REAL, meta TEXT DEFAULT '{}');
        CREATE INDEX IF NOT EXISTS nodes_by_kind ON nodes(kind);
        CREATE TABLE IF NOT EXISTS fact_revisions(
            previous_id INTEGER PRIMARY KEY REFERENCES nodes(id),
            next_id INTEGER NOT NULL UNIQUE REFERENCES nodes(id),
            CHECK(next_id > previous_id));
        CREATE TABLE IF NOT EXISTS episode_retirements(
            seq INTEGER PRIMARY KEY, episode_id INTEGER NOT NULL UNIQUE REFERENCES nodes(id));
        CREATE TABLE IF NOT EXISTS council_rounds(
            round_id BLOB PRIMARY KEY NOT NULL, episode_id INTEGER NOT NULL UNIQUE REFERENCES nodes(id));
        CREATE TABLE IF NOT EXISTS edges(
            src INTEGER, dst INTEGER, type TEXT DEFAULT 'similar',
            confidence REAL, relevance REAL DEFAULT 1.0, shadow INTEGER DEFAULT 0,
            UNIQUE(src, dst, type));
        CREATE TABLE IF NOT EXISTS events(
            id INTEGER PRIMARY KEY, ts REAL, etype TEXT, situation TEXT,
            action TEXT, outcome TEXT, consolidated INTEGER DEFAULT 0);
        """)
        self._episode_cache: tuple[tuple[int, int], _EpisodeStatus] | None = None
        if self._index is not None:
            self._retirement_cursor = self._retirement_version()
            self._revision_cursor = self.db.execute(
                "SELECT COALESCE(MAX(next_id), 0) FROM fact_revisions"
            ).fetchone()[0]

    def _retirement_version(self) -> int:
        return self.db.execute(
            "SELECT COALESCE(MAX(seq), 0) FROM episode_retirements"
        ).fetchone()[0]

    def _discard_replaced_vectors(self, since: tuple[int, int] | None = None) -> None:
        # A rollback can free a tentative replacement ID for another writer.
        # Only advance the cursor for committed replacements.
        if self._index is None or self.db.in_transaction:
            return
        # Replacement IDs are increasing and indexed. Include other connections'
        # corrections, even when the current query was filtered to another kind.
        cursor, previous_retirement = since or (self._revision_cursor, self._retirement_cursor)
        for old, new in self.db.execute(
            "SELECT previous_id, next_id FROM fact_revisions WHERE next_id > ? ORDER BY next_id",
            (cursor,),
        ):
            self._index.discard(old)
            self._revision_cursor = new
        retired = self._retirement_version()
        if cursor != self._revision_cursor or retired != previous_retirement:
            for nid in self._outdated_episodes():
                self._index.discard(nid)
            self._retirement_cursor = retired

    @contextmanager
    def _finish_recall(self, reinforce: bool, cursors: tuple[int, int] | None):
        try:
            with self._write() if reinforce else nullcontext():
                yield
        finally:
            # An encoder or filter can commit a correction on this connection
            # before the batch caches its vectors. Replay those invalidations
            # after leaving the write transaction, including on a refused hit.
            self._discard_replaced_vectors(cursors)

    def _outdated_episodes(self) -> frozenset[int]:
        status = self._episode_status()
        return status.retired | status.dependent

    def sources_current(self, ids: tuple[int, ...]) -> bool:
        """Check local proposal IDs without reinforcing them or running a new search."""
        if not isinstance(ids, tuple) or any(
            type(n) is not int or not 0 < n < 2**63 for n in ids
        ):
            raise ValueError("Expected local source IDs")
        if self.db.in_transaction:
            raise RuntimeError("Cannot check current sources inside an open transaction")
        if not ids:
            return True
        rows = self.db.execute(
            """SELECT n.id, n.kind FROM json_each(?) AS refs
               JOIN nodes AS n ON n.id=refs.value
               WHERE NOT EXISTS (
                   SELECT 1 FROM fact_revisions WHERE previous_id=n.id
               )""",
            (json.dumps(ids),),
        ).fetchall()
        if len(rows) != len(ids):
            return False
        episodes = {nid for nid, kind in rows if kind == "episode"}
        return not episodes or episodes.isdisjoint(self._outdated_episodes())

    def _memory_version(self) -> tuple[int, int]:
        return self.db.total_changes, self.db.execute("PRAGMA data_version").fetchone()[0]

    def _episode_status(self) -> _EpisodeStatus:
        # total_changes tracks this connection. data_version tracks commits on
        # other connections. A transaction can have a private or older snapshot.
        if self.db.in_transaction:
            return self._scan_outdated_episodes()
        version = self._memory_version()
        if self._episode_cache is None or self._episode_cache[0] != version:
            self._episode_cache = (version, self._scan_outdated_episodes())
        return self._episode_cache[1]

    def _scan_outdated_episodes(self) -> _EpisodeStatus:
        """Follow recorded local references, never infer dependencies from prose."""
        outdated = {nid for (nid,) in self.db.execute("SELECT previous_id FROM fact_revisions")}
        retired = frozenset(
            nid for (nid,) in self.db.execute("SELECT episode_id FROM episode_retirements")
        )
        outdated.update(retired)
        episodes = set()
        # Only earlier, eligible records can support an episode. This also
        # catches a missing ancestor in a restored store without revision rows.
        available = None
        receipts = None
        for nid, raw in self.db.execute(
            "SELECT id, meta FROM nodes WHERE kind='episode' ORDER BY id"
        ):
            try:
                refs, receipt, _, _ = _episode_metadata(raw, nid)
                if receipt is not None:
                    if receipts is None:
                        receipts = dict(
                            self.db.execute(
                                """SELECT r.episode_id, r.round_id FROM council_rounds AS r
                               JOIN nodes AS n ON n.id=r.episode_id WHERE n.kind='episode'"""
                            )
                        )
                    if receipts.get(receipt[0]) != receipt[1]:
                        episodes.add(nid)
                        outdated.add(nid)
                        continue
                if not refs:
                    continue
            except (TypeError, ValueError, RecursionError):
                episodes.add(nid)
                outdated.add(nid)
                continue
            if available is None:
                available = {key for (key,) in self.db.execute("SELECT id FROM nodes")}
            if any(ref["id"] not in available or ref["id"] in outdated for ref in refs):
                episodes.add(nid)
                outdated.add(nid)
        return _EpisodeStatus(retired, frozenset(episodes))

    def _write(self) -> sqlite3.Connection:
        # Begin before entering the connection context. If BEGIN fails, that
        # context must never get a chance to roll back a caller's transaction.
        self.db.execute("BEGIN IMMEDIATE")
        return self.db

    def log_event(
        self, etype: str, situation: str, action: str, outcome: str | None = None
    ) -> None:
        """Record an event without calling a model."""
        if len(action) > 120:
            # Keep the existing text limit. The suffix also puts these labels
            # outside the range of literal short actions and legacy prefixes.
            digest = hashlib.blake2b(action.encode(), digest_size=16).hexdigest()
            action = f"{action[:120]}…{digest}"
        with self._write():
            self.db.execute(
                "INSERT INTO events(ts, etype, situation, action, outcome) VALUES(?,?,?,?,?)",
                (time.time(), etype, situation[:200], action, outcome),
            )

    def consolidate(self) -> int:
        """Group observations by action and outcome. Return the number of new patterns."""
        with self._write():
            return self._consolidate()

    def _matching_patterns(self, pending: set[str]) -> dict[str, tuple[int, dict]]:
        # Keep only this batch's keys. Older houses can have several matches,
        # so preserve the first pattern for each action and outcome.
        matches = {}
        if not pending:
            return matches
        # A single parameter avoids SQLite's variable limit on large batches.
        for nid, raw in self.db.execute(
            """SELECT id, meta FROM nodes WHERE kind='pattern'
               AND json_extract(meta,'$.key') IN (SELECT value FROM json_each(?))
               ORDER BY id""",
            (json.dumps(list(pending), ensure_ascii=False),),
        ):
            meta = json.loads(raw)
            # Check the complete key even if SQLite cut a string at a NUL.
            key = meta["key"]
            if key in pending:
                matches[key] = (nid, meta)
                pending.remove(key)
                if not pending:
                    break
        return matches

    def _consolidate(self) -> int:
        rows = self.db.execute(
            "SELECT id, situation, action, outcome FROM events WHERE consolidated=0 ORDER BY id"
        ).fetchall()
        patterns = self._matching_patterns(
            {
                f"{action}|{outcome}"
                for _, _, action, outcome in rows
                if outcome in ("ok", "fail")
            }
        )
        made = 0
        for eid, situation, action, outcome in rows:
            if outcome not in ("ok", "fail"):
                self.db.execute("UPDATE events SET consolidated=1 WHERE id=?", (eid,))
                continue
            key = f"{action}|{outcome}"
            if key in patterns:
                nid, meta = patterns[key]
                meta["evidence_n"] = meta.get("evidence_n", 1) + 1
                self.db.execute(
                    "UPDATE nodes SET meta=?, energy=energy+0.2 WHERE id=?",
                    (json.dumps(meta, ensure_ascii=False), nid),
                )
            else:
                verb = "Success" if outcome == "ok" else "Failure"
                meta = {"key": key, "evidence_n": 1, "outcome": outcome}
                nid = self._insert(f"{verb}: {action} — {situation}", "pattern", meta)
                patterns[key] = (nid, meta)
                made += 1
            self.db.execute("UPDATE events SET consolidated=1 WHERE id=?", (eid,))
        return made

    def sleep(self, factor: float = 0.98) -> dict:
        """Commit consolidation, weight changes and link promotions together."""
        if not 0 <= factor <= 1:
            raise ValueError("factor must be between 0 and 1")
        with self._write():
            new_patterns = self._consolidate()
            self._decay(factor)
            return {"new_patterns": new_patterns, **self.stats()}

    def add(
        self,
        text: str,
        kind: str = "thought",
        meta: dict | None = None,
        *,
        round_id: UUID | None = None,
    ) -> int:
        if round_id is not None and kind != "episode":
            raise ValueError("Only episodes can have a round ID")
        with self._write():
            key = self._insert(text, kind, meta)
            if round_id is not None:
                self.db.execute(
                    "INSERT INTO council_rounds(round_id, episode_id) VALUES (?, ?)",
                    (_round_key(round_id), key),
                )
            return key

    def episode_for_round(self, round_id: UUID) -> int | None:
        """Look up the local receipt without reading or reinforcing the decision."""
        row = self.db.execute(
            "SELECT episode_id FROM council_rounds WHERE round_id=?", (_round_key(round_id),)
        ).fetchone()
        return row[0] if row else None

    def _source_rounds(self, ids: tuple[int, ...]) -> set[UUID]:
        """Resolve local episode references without exposing keys in reports."""
        keys = set()
        for (raw,) in self.db.execute(
            """SELECT r.round_id FROM json_each(?) AS refs
               JOIN nodes AS n ON n.id=refs.value
               LEFT JOIN council_rounds AS r ON r.episode_id=n.id
               WHERE n.kind='episode'""",
            (json.dumps(ids),),
        ):
            if not isinstance(raw, bytes) or len(raw) != 16:
                raise ValueError("Missing or invalid source round")
            key = UUID(bytes=raw)
            _round_key(key)
            keys.add(key)
        return keys

    def _episode_row(self, episode_id, *, include_text=False):
        if type(episode_id) is not int or not 0 < episode_id < 2**63:
            raise ValueError("Provide a local episode ID")
        columns = "text, meta" if include_text else "meta"
        row = self.db.execute(
            f"SELECT {columns} FROM nodes WHERE id=? AND kind='episode'", (episode_id,)
        ).fetchone()
        if row is None:
            raise ValueError("Expected an episode in this apartment")
        return row

    def episode_sources(self, episode_id: int) -> list[dict] | None:
        """Read ranked proposal references without reinforcement. None means unrecorded."""
        (raw,) = self._episode_row(episode_id)
        return _episode_metadata(raw, episode_id)[0]

    def read_episode(self, episode_id: int) -> dict:
        """Read a historical decision without ranking it or changing its weight."""
        text, raw = self._episode_row(episode_id, include_text=True)
        sources, _, backend, reinforced = _episode_metadata(raw, episode_id)
        status = self._episode_status()
        return {
            "id": episode_id,
            "text": text,
            "proposal_sources": sources,
            "proposal_backend": backend,
            "proposal_reinforced": reinforced,
            "retired": episode_id in status.retired,
            "has_replaced_source": None if sources is None else episode_id in status.dependent,
        }

    def retire_episode(self, episode_id: int) -> bool:
        """Exclude a local decision and its tracked descendants without deleting history."""
        if type(episode_id) is not int or not 0 < episode_id < 2**63:
            raise ValueError("Provide a local episode ID")
        with self._write():
            if not self.db.execute(
                "SELECT 1 FROM nodes WHERE id=? AND kind='episode'", (episode_id,)
            ).fetchone():
                raise ValueError("Expected an episode in this apartment")
            inserted = self.db.execute(
                "INSERT INTO episode_retirements(episode_id) VALUES (?) ON CONFLICT(episode_id) DO NOTHING",
                (episode_id,),
            ).rowcount
        self._discard_replaced_vectors()
        return bool(inserted)

    def correct_fact(self, previous_id: int, text: str) -> int:
        """Append a replacement only if the supplied fact is still current."""
        if (
            type(previous_id) is not int
            or previous_id < 1
            or not isinstance(text, str)
            or not text.strip()
        ):
            raise ValueError("Provide a fact ID and nonempty replacement")
        with self._write():
            current = self.db.execute(
                """SELECT 1 FROM nodes WHERE id=? AND kind='fact'
                   AND NOT EXISTS (SELECT 1 FROM fact_revisions WHERE previous_id=nodes.id)""",
                (previous_id,),
            ).fetchone()
            if not current:
                raise ValueError("Expected a current fact in this apartment")
            next_id = self._insert(text, "fact", None, replaces=previous_id)
        self._discard_replaced_vectors()
        return next_id

    def fact_history(self, node_id: int) -> list[dict]:
        """Return the chain containing this fact, oldest first, without reinforcement."""
        if type(node_id) is not int or node_id < 1:
            raise ValueError("Provide a fact ID")
        rows = self.db.execute(
            """
            WITH RECURSIVE
            ancestors(id) AS (
                SELECT id FROM nodes WHERE id=? AND kind='fact'
                UNION ALL
                SELECT previous_id FROM fact_revisions JOIN ancestors ON next_id=ancestors.id
            ),
            versions(id) AS (
                SELECT MIN(id) FROM ancestors
                UNION ALL
                SELECT next_id FROM fact_revisions JOIN versions ON previous_id=versions.id
            )
            SELECT id, text, created, next_id FROM nodes JOIN versions USING(id)
            LEFT JOIN fact_revisions ON previous_id=nodes.id ORDER BY id
            """,
            (node_id,),
        )
        return [
            {"id": nid, "text": text, "created": created, "replaced_by": successor}
            for nid, text, created, successor in rows
        ]

    def _insert(
        self, text: str, kind: str, meta: dict | None, *, replaces: int | None = None
    ) -> int:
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
        if replaces is not None:
            # Retire the predecessor before choosing similarity targets in this transaction.
            self.db.execute(
                "INSERT INTO fact_revisions(previous_id,next_id) VALUES (?,?)",
                (replaces, nid),
            )
        self._auto_link(nid, text, vec)
        return nid

    def _auto_link(self, nid: int, text: str, vec: list[float]) -> None:
        """Create similarity links only to records current at insertion time."""
        outdated = self._outdated_episodes()
        if nid in outdated:
            return
        compare = _compare_records(text, vec)
        for oid, candidate, ovec in self.db.execute(
            """SELECT id, text, vec FROM nodes WHERE id != ?
               AND NOT EXISTS (SELECT 1 FROM fact_revisions WHERE previous_id=nodes.id)""",
            (nid,),
        ):
            if oid in outdated:
                continue
            c = compare(candidate, ovec)
            if c >= SHADOW_EDGE:
                self.db.execute(
                    "INSERT OR IGNORE INTO edges(src,dst,confidence,shadow) VALUES(?,?,?,?)",
                    (nid, oid, round(c, 3), 0 if c >= REAL_EDGE else 1),
                )

    def _require_episode(self, episode_round, hits):
        nid = self.episode_for_round(episode_round)
        if (
            nid is None
            or not any(h["kind"] == "episode" and h["id"] == nid for h in hits)
            or nid in self._outdated_episodes()
        ):
            raise EvidenceUnavailable(
                "The selected episode was not retrieved or is no longer current"
            )

    def _candidate_rows(self, kinds, receipt, *, identities_only=False):
        if kinds == ():
            return []
        columns = "id, kind, text" if identities_only else "id, kind, text, vec, energy"
        sql = f"""SELECT {columns} FROM nodes
                 WHERE NOT EXISTS (SELECT 1 FROM fact_revisions WHERE previous_id=nodes.id)"""
        args = ()
        if kinds:
            sql += f" AND kind IN ({','.join('?' * len(kinds))})"
            args = tuple(kinds)
        if receipt is not None:
            sql += """ AND (kind != 'episode' OR id IN
                       (SELECT episode_id FROM council_rounds WHERE round_id=?))"""
            args += (receipt,)
        records = self.db.execute(sql + " ORDER BY id", args).fetchall()
        if any(row[1] == "episode" for row in records):
            outdated = self._outdated_episodes()
            records = [row for row in records if row[0] not in outdated]
        return records

    def recall(
        self,
        query: str,
        k: int = 5,
        kinds: tuple[str, ...] | list[str] | None = None,
        *,
        reinforce: bool = True,
        reinforce_fallback: bool = True,
        distinct_episodes: bool = False,
        min_facts: int = 0,
        accept: Callable[[str, str], bool] | None = None,
        require_unique: bool = False,
        prefer_latest_episode: bool = False,
        prefer_latest_copy: bool = False,
        episode_round: UUID | None = None,
        require_episode: bool = False,
    ) -> list[dict]:
        """Rank by similarity and energy. Inspection skips all database writes."""
        self.last_retrieval = "none"
        self._last_reinforced = False
        if type(prefer_latest_copy) is not bool:
            raise TypeError("prefer_latest_copy must be a boolean")
        if type(prefer_latest_episode) is not bool:
            raise TypeError("prefer_latest_episode must be a boolean")
        if type(require_unique) is not bool:
            raise TypeError("require_unique must be a boolean")
        if accept is not None and not callable(accept):
            raise TypeError("accept must be callable")
        if type(reinforce_fallback) is not bool:
            raise TypeError("reinforce_fallback must be a boolean")
        if type(reinforce) is not bool:
            raise TypeError("reinforce must be a boolean")
        if type(distinct_episodes) is not bool:
            raise TypeError("distinct_episodes must be a boolean")
        if type(min_facts) is not int or min_facts < 0:
            raise ValueError("min_facts must be a nonnegative integer")
        receipt = _episode_filter(episode_round, require_episode)
        k = operator.index(k)
        kinds = normalize_kinds(kinds)
        if k < 1 or kinds == () or not query.strip():
            if require_unique or require_episode:
                raise EvidenceUnavailable("Lookup disabled or empty")
            return []
        private = self.db.in_transaction
        version = self._memory_version()
        cursors = (
            (self._revision_cursor, self._retirement_cursor)
            if self._index is not None
            else None
        )

        snapshot = self._candidate_rows(kinds, receipt)

        def lost_snapshot():
            # ROLLBACK TO can remove private rows without changing either
            # SQLite counter or closing the caller's transaction.
            if not private or (
                self.db.in_transaction and self._candidate_rows(kinds, receipt) == snapshot
            ):
                return False
            if require_unique or require_episode:
                raise EvidenceUnavailable("Memory changed during lookup")
            return True

        rows = snapshot
        if accept is not None:
            # Apply trusted constraints before encoding, slot allocation or writes.
            eligible = []
            for row in rows:
                keep = accept(row[1], row[2])
                if type(keep) is not bool:
                    raise TypeError("accept must return a boolean")
                if keep:
                    eligible.append(row)
            rows = eligible
            # The predicate may itself have made a separate lookup.
            self.last_retrieval = "none"
            self._last_reinforced = False
            if lost_snapshot():
                return []
        if require_unique and len(rows) != 1:
            self._discard_replaced_vectors()
            raise EvidenceUnavailable("Expected exactly one eligible record")
        if require_episode and not any(row[1] == "episode" for row in rows):
            self._discard_replaced_vectors()
            raise EvidenceUnavailable("The selected episode is not eligible")
        if not rows:
            self._discard_replaced_vectors()
            return []
        similarities = None
        if self._index is not None:
            try:
                similarities = self._index.similarities(
                    query,
                    [(r[0], r[2]) for r in rows],
                    cache_updates=not private and not self.db.in_transaction,
                )
            except Exception:
                # A failed batch must never mix scores from different spaces.
                self._index.clear()
                self.last_retrieval = "lexical-fallback"
                reinforce = reinforce and reinforce_fallback
            self._last_reinforced = False
            if lost_snapshot():
                return []
        else:
            self.last_retrieval = "lexical"
        if similarities is None:
            if self._lexical_mode in ("words", "han_bigrams"):
                han = self._lexical_mode == "han_bigrams"
                backend = "han_bigrams" if han else "words"
                self.last_retrieval = backend + ("-fallback" if self._index is not None else "")
                words = _word_vector(query, han=han)
                similarities = [_word_similarity(words, r[2], han=han) for r in rows]
            else:
                compare = _compare_records(query, embed(query))
                similarities = [compare(r[2], r[3]) for r in rows]
        else:
            self.last_retrieval = "semantic"

        scored = []
        for similarity, row in zip(similarities, rows, strict=True):
            # Roundoff in a normalized dot product can put an exact match above one.
            similarity = min(similarity, 1.0)
            score = similarity * (0.5 + 0.5 * min(row[4], 2.0))
            if self.last_retrieval == "semantic":
                if similarity <= self._semantic_floor:
                    continue
            elif score <= 0.05 or similarity <= self._lexical_floor:
                continue
            scored.append((score, row))
        scored.sort(key=lambda x: (-x[0], x[1][0]))
        hits = []
        with self._finish_recall(reinforce and bool(scored), cursors):
            if scored and self._memory_version() != version:
                if require_unique:
                    # A new record could match the predicate without replacing our hit.
                    raise EvidenceUnavailable("Memory changed during lookup")
                # Recheck only candidates. Avoid loading unrelated text from
                # record kinds the caller excluded when another writer commits.
                current = set(
                    self.db.execute(
                        """SELECT n.id, n.kind, n.text FROM json_each(?) AS candidate
                           JOIN nodes AS n ON n.id=candidate.value""",
                        (json.dumps([row[0] for _, row in scored]),),
                    )
                )
                if receipt is not None:
                    selected = self.episode_for_round(episode_round)
                    current = {
                        row for row in current if row[1] != "episode" or row[0] == selected
                    }
                check_episodes = any(row[1] == "episode" for _, row in scored)
                outdated = self._outdated_episodes() if check_episodes else set()
                scored = [
                    (score, row)
                    for score, row in scored
                    if row[:3] in current and row[0] not in outdated
                ]
            if prefer_latest_copy:
                scored = _latest_copies(scored)
            if prefer_latest_episode:
                _prefer_latest_episode(scored, distinct_episodes)
            # Reserve only for eligible facts. A writer may have corrected
            # a candidate during encoding, so count against the current snapshot.
            other_slots = k
            if min_facts:
                for _, row in scored:
                    if (
                        row[1] == "fact"
                        and not self.db.execute(
                            "SELECT 1 FROM fact_revisions WHERE previous_id=?", (row[0],)
                        ).fetchone()
                    ):
                        other_slots -= 1
                        if other_slots == max(0, k - min_facts):
                            break
            seen_episodes = set()
            for score, (nid, kind, text, _, _) in scored:
                if kind != "fact" and not other_slots:
                    continue
                # Only the first eligible copy uses a slot and gains energy.
                episode = distinct_episodes and kind == "episode"
                if episode and text in seen_episodes:
                    continue
                # Another connection can replace a fact while the encoder runs.
                if reinforce:
                    updated = self.db.execute(
                        """UPDATE nodes SET energy = energy + 0.1 WHERE id = ?
                           AND NOT EXISTS (SELECT 1 FROM fact_revisions
                                           WHERE previous_id=nodes.id)""",
                        (nid,),
                    )
                    if not updated.rowcount:
                        continue
                elif self.db.execute(
                    "SELECT 1 FROM fact_revisions WHERE previous_id=?", (nid,)
                ).fetchone():
                    continue
                hits.append({"id": nid, "kind": kind, "text": text, "score": round(score, 3)})
                if kind != "fact":
                    other_slots -= 1
                if episode:
                    seen_episodes.add(text)
                if len(hits) == k:
                    break
            # Refuse inside the transaction so unrelated hits gain no energy on failure.
            if require_episode:
                self._require_episode(episode_round, hits)
        # Only the energy column changed if each hit accounts for exactly
        # one local write. Extra writes (including triggers) invalidate the
        # cache. Retain the original data_version so peer commits still do too.
        if reinforce and hits and self._episode_cache is not None:
            cached_version, status = self._episode_cache
            expected_changes = version[0] + len(hits)
            if cached_version == version and self.db.total_changes == expected_changes:
                self._episode_cache = ((expected_changes, version[1]), status)
        if require_unique and not hits:
            raise EvidenceUnavailable("The eligible record was not retrieved")
        # Only report updates that survived the recall transaction.
        self._last_reinforced = reinforce and bool(hits)
        return hits

    def decay(self, factor: float = 0.98) -> None:
        """Reduce memory weights and promote near-threshold links."""
        if not 0 <= factor <= 1:
            raise ValueError("factor must be between 0 and 1")
        with self._write():
            self._decay(factor)

    def _decay(self, factor: float) -> None:
        self.db.execute("UPDATE nodes SET energy = energy * ?", (factor,))
        self.db.execute(
            "UPDATE edges SET shadow = 0 WHERE shadow = 1 AND confidence >= ?",
            (REAL_EDGE - 0.05,),
        )

    def close(self) -> None:
        self._episode_cache = None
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
