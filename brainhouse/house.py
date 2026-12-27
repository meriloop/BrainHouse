"""Separate local storage for each agent."""

from __future__ import annotations

import re
from pathlib import Path

_TENANT_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,40}$")


class IsolationError(Exception):
    """The requested name or path falls outside the storage layout."""


class Apartment:
    """Paths for one agent."""

    def __init__(self, root: Path, tenant_id: str):
        self.tenant_id = tenant_id
        self._root = root.resolve()
        self._root.mkdir(parents=True, exist_ok=True)

    @property
    def brain_db(self) -> Path:
        return self._path("brain.db")

    def skills_dir(self) -> Path:
        p = self._path("skills")
        p.mkdir(exist_ok=True)
        return p

    def _path(self, name: str) -> Path:
        """Resolve a path relative to this agent only."""
        p = (self._root / name).resolve()
        if self._root != p and self._root not in p.parents:
            raise IsolationError("Requested path leaves the agent directory")
        return p


class House:
    """Create and reopen per-agent directories."""

    def __init__(self, base_dir: str | Path):
        self.base = Path(base_dir).resolve()
        (self.base / "apartments").mkdir(parents=True, exist_ok=True)

    def apartment(self, tenant_id: str) -> Apartment:
        if not isinstance(tenant_id, str) or not _TENANT_RE.fullmatch(tenant_id):
            raise IsolationError(
                "Use 2–41 lowercase ASCII letters, digits, hyphens or underscores "
                "for the agent ID, starting with a letter or digit"
            )
        if tenant_id in {"con", "prn", "aux", "nul"} or re.fullmatch(
            r"(com|lpt)[1-9]", tenant_id
        ):
            raise IsolationError("Agent ID is a reserved device name")
        directory = self.base / "apartments" / tenant_id
        if directory.resolve() != directory:
            raise IsolationError("expected a regular agent directory")
        return Apartment(directory, tenant_id)

    def tenants(self) -> list[str]:
        return sorted(p.name for p in (self.base / "apartments").iterdir() if p.is_dir())
