"""Check source archives and wheel manifests without a Git checkout."""

import io
import json
import re
import runpy
import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path

import pytest

release = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools" / "release.py"))


@pytest.mark.parametrize("ending", [b"\n", b"\r\n"])
def test_project_metadata_allows_only_declared_fields_and_description(ending):
    tracked = {
        "README.md": b"Example\n",
        "pyproject.toml": b"""[project]
name = "fixture"
version = "1.0"
description = "Example package"
requires-python = ">=3.11"
license = "MIT"
dependencies = []
[project.optional-dependencies]
dev = ["pytest>=8,<10"]
""",
    }
    headers = [
        b"Metadata-Version: 2.4",
        b"Name: fixture",
        b"Version: 1.0",
        b"Summary: Example package",
        b"Requires-Python: >=3.11",
        b"License-Expression: MIT",
        b"License-File: LICENSE",
        b"Description-Content-Type: text/markdown",
        b"Provides-Extra: dev",
        b'Requires-Dist: pytest<10,>=8; extra == "dev"',
    ]

    def check(fields, body=b"Example"):
        raw = ending.join([*fields, b"", body, b""])
        release["verify_project_metadata"](raw, tracked)

    check(headers)
    check([*headers, b"Dynamic: license-file"])
    for injected in (
        b"Author: fixture",
        b"Maintainer-email: fixture",
        b"Project-URL: fixture",
        b"Name: fixture",
        b"Dynamic: author",
        b"Requires-Dist: unrelated",
        b"Requires-Dist: invalid fixture",
        b" continuation",
    ):
        with pytest.raises(ValueError, match="package") as exc:
            check([*headers, injected])
        assert "fixture" not in str(exc.value)
    for index in range(len(headers)):
        with pytest.raises(ValueError, match="package"):
            check(headers[:index] + headers[index + 1 :])
    with pytest.raises(ValueError, match="description"):
        check(headers, b"Different")


def test_release_exercises_each_documented_offline_probe(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAINHOUSE_MODEL", "fixture")
    monkeypatch.setenv("brainhouse_origin", "unused")
    monkeypatch.setenv("BRAINHOUSE_BROWSER", "chromium")
    environment = release["build_environment"]()
    assert environment["BRAINHOUSE_BROWSER"] == "chromium"
    assert not any(k.upper() in {"BRAINHOUSE_MODEL", "BRAINHOUSE_ORIGIN"} for k in environment)
    calls = []
    row = {
        "round": 3,
        "limits": [0, 1],
        "answer": 1,
        "recalls": {"support": {"prior_answers": [1], "prior_rounds": [1]}},
    }
    changes = {
        "model_requests": 0,
        "policies": {
            name: {
                "scheduled": 64,
                "correct": 0,
                "history_seen": 64,
                "previous_round_seen": 0,
                "wrong_matches_history": 64,
                "runs": [{"rounds": [row] * 8}] * 8,
            }
            for name in (
                "fresh",
                "distinct",
                "four_facts",
                "retire_peer",
                "facts",
                "short_query",
                "numeric_fact",
                "recent_numeric",
            )
        },
    }

    rounds = [
        dict(
            round=t,
            limits=[t, 10],
            answer=t,
            confirmed_at_save=True,
            history_confirmed_at_save=t == 1,
            lookups=[
                dict(
                    target=n,
                    receipt_answer=n if n < t else None,
                    receipt_source=n if n < t else None,
                    current_confirmed=False,
                )
                for n in range(1, t + 1)
            ],
        )
        for t in range(1, 9)
    ]
    verification = {
        policy: dict(history_confirmed_at_save=count, receipt_supported=224, correct=64)
        for policy, count in (("mixed", 8), ("facts_only", 64))
    }
    lookup = dict(
        model_requests=0,
        arms={
            name: dict(runs=[dict(rounds=rounds)] * 8, verification=verification)
            for name in ("reinforced", "unreinforced")
        },
    )

    replay = dict(
        model_requests=0,
        attempts=[],
        expected=12,
        recorded_answer=14,
        recorded_arbiter_measurements=None,
        plan=[
            dict(measurements={}, input_chars=419),
            dict(measurements={"support": 12, "servers": 25}, input_chars=497),
        ],
        recorded_positions=dict(
            gap_before=8,
            gap_after=3,
            gap_change=-5,
            capacity_delta_before=0,
            capacity_delta_after=2,
            absolute_error_change=2,
        ),
        stage_path=dict(proposal_min="exact", revision_min="over", decision="over"),
    )
    review = dict(
        recorded_positions=replay["recorded_positions"].copy(),
        model_requests=0,
        attempts=[],
        plan=[dict(peer_review=n, input_chars=520) for n in (11, 16, 16, 11, 14, 19, 19, 14)],
        sensitivity={
            name: dict(shifted_minus_recorded=[None, None]) for name in ("support", "servers")
        },
    )

    def capture(command, *, cwd, env):
        assert cwd == tmp_path
        assert not any(k.upper() in {"BRAINHOUSE_MODEL", "BRAINHOUSE_ORIGIN"} for k in env)
        assert command[:3] == ["python", "-I", "-m"]
        calls.append(" ".join(command[3:]))
        if "--compare-arbiters" in command:
            return json.dumps(replay)
        if "--compare-reviews" in command:
            return json.dumps(review)
        if "--round-lookup" in command:
            return json.dumps(lookup)
        if "--changing-limits" in command:
            return json.dumps(changes)
        return json.dumps(
            {
                "summary": [None] * 4,
                "paired_accuracy": [None] * 4,
                "total_pairs": 1_000_000,
                "baseline": {"scores": {"lexical": {"answerable": 6}}},
                "backend": "words" if "--words" in command else "lexical",
                "cases": [None] * 16,
            }
        )

    monkeypatch.setattr(subprocess, "check_output", capture)
    release["check_readme_commands"]("python", tmp_path)
    for path in (Path(__file__).resolve().parents[1] / "docs").glob("guide*.md"):
        commands = re.findall(
            r"^python -m (brainhouse\.(?:experiment|retrieval_probe)\b.*)$",
            path.read_text(encoding="utf8"),
            re.MULTILINE,
        )
        assert sorted(calls) == sorted(commands)
    for source, key, invalid, reason in (
        (lookup, "model_requests", 1, "round lookup conditions"),
        (rounds[1], "history_confirmed_at_save", True, "round lookup decision"),
        (rounds[1]["lookups"][0], "receipt_source", 2, "round lookup receipt"),
        (rounds[1]["lookups"][1], "receipt_answer", 1, "round lookup receipt"),
        (
            verification["facts_only"],
            "history_confirmed_at_save",
            8,
            "round lookup verification",
        ),
        (replay, "recorded_answer", 12, "recorded decision"),
        (replay, "recorded_arbiter_measurements", {}, "recorded decision"),
        (replay["plan"][0], "measurements", {"support": 12}, "recorded decision"),
        (replay["recorded_positions"], "absolute_error_change", -2, "recorded decision"),
        (review["recorded_positions"], "gap_change", 5, "offline review"),
        (review, "model_requests", 1, "offline review"),
        (review["plan"][1], "input_chars", 522, "offline review"),
        (review["sensitivity"]["support"], "shifted_minus_recorded", [0, 0], "offline review"),
    ):
        previous = source[key]
        source[key] = invalid
        with pytest.raises(ValueError, match=reason):
            release["check_readme_commands"]("python", tmp_path)
        source[key] = previous
    short = changes["policies"].pop("short_query")
    with pytest.raises(ValueError, match="changing-limit"):
        release["check_readme_commands"]("python", tmp_path)
    changes["policies"]["short_query"] = short
    for field in ("correct", "history_seen", "previous_round_seen", "wrong_matches_history"):
        short[field] += 1
        with pytest.raises(ValueError, match="Inconsistent changing-limit scores"):
            release["check_readme_commands"]("python", tmp_path)
        short[field] -= 1
    changes["policies"]["distinct"]["runs"].pop()
    with pytest.raises(ValueError, match="changing-limit"):
        release["check_readme_commands"]("python", tmp_path)


@pytest.mark.skipif(not shutil.which("git"), reason="requires a temporary Git repository")
def test_build_stages_only_snapshot_bytes(tmp_path):
    root = tmp_path / "repository"
    root.mkdir()

    def git(*args):
        return subprocess.check_output(["git", "-c", "core.autocrlf=false", *args], cwd=root)

    git("init", "-q")
    module = root / "module.py"
    module.write_bytes(b"original\n")
    (root / "media.bin").write_bytes(b"\x00\xff\n")
    git("add", "module.py", "media.bin")
    tree = git("write-tree").decode().strip()
    module.write_bytes(b"staged\n")
    (root / "extra.py").write_bytes(b"extra\n")
    git("add", "module.py", "extra.py")
    module.write_bytes(b"working\n")
    (root / "media.bin").unlink()
    (root / "untracked.py").write_bytes(b"local\n")
    target = tmp_path / "stage"
    snapshot = release["stage"](target, root=root, tree=tree)
    assert snapshot == {"module.py": b"original\n", "media.bin": b"\x00\xff\n"}
    assert {p.name: p.read_bytes() for p in target.iterdir()} == snapshot
    assert module.read_bytes() == b"working\n"
    nested = root / "nested"
    nested.mkdir()
    with pytest.raises(ValueError, match="BrainHouse Git checkout"):
        release["stage"](tmp_path / "second", root=nested, tree=tree)


@pytest.mark.parametrize(
    "defect", [None, "missing", "duplicate", "unknown", "digest", "size", "self", "no_self"]
)
def test_wheel_record(defect):
    import base64
    import hashlib

    name = "example.dist-info/RECORD"
    payload = b"example"
    digest = base64.urlsafe_b64encode(hashlib.sha256(payload).digest()).decode().rstrip("=")
    row = f"example.py,sha256={digest},{len(payload)}"
    rows = [row, name + ",,"]
    if defect == "missing":
        rows.pop(0)
    elif defect == "duplicate":
        rows.append(row)
    elif defect == "unknown":
        rows.append("unknown.py,,")
    elif defect == "digest":
        payload = b"changed"
    elif defect == "size":
        rows[0] = row[:-1] + "8"
    elif defect == "self":
        rows[1] += "0"
    elif defect == "no_self":
        rows.pop()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("example.py", payload)
        archive.writestr(name, "\r\n".join(rows) + "\r\n")
    with zipfile.ZipFile(buffer) as archive:
        if defect is None:
            release["verify_record"](archive, name)
        else:
            with pytest.raises(ValueError):
                release["verify_record"](archive, name)


def test_sources_read_from_finished_archive(tmp_path):
    source = tmp_path / "release.tar.gz"
    target = tmp_path / "unpacked"
    with tarfile.open(source, "w:gz") as archive:
        member = tarfile.TarInfo(release["BASE"] + "/docs/example.md")
        member.mtime = release["EPOCH"]
        member.size = 5
        archive.addfile(member, io.BytesIO(b"pilot"))
    release["unpack_release"](source, target, {"docs/example.md"})
    assert (target / "docs/example.md").read_bytes() == b"pilot"


@pytest.mark.parametrize(
    "defect", ["extra", "missing", "duplicate", "owner", "timestamp", "link"]
)
def test_reject_unexpected_archive_contents(tmp_path, defect):
    source = tmp_path / "release.tar.gz"
    with tarfile.open(source, "w:gz") as archive:
        name = "extra.txt" if defect == "extra" else "expected.txt"
        member = tarfile.TarInfo(release["BASE"] + "/" + name)
        member.mtime = 0 if defect == "timestamp" else release["EPOCH"]
        if defect == "owner":
            member.uname = "fixture"
        if defect == "link":
            member.type = tarfile.SYMTYPE
            member.linkname = "other.txt"
        if defect != "missing":
            archive.addfile(member)
        if defect == "duplicate":
            archive.addfile(member)
    with pytest.raises(ValueError):
        release["unpack_release"](source, tmp_path / "unpacked", {"expected.txt"})
