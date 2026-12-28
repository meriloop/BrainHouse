"""Build from tracked files, normalize source ownership and smoke-test the wheel."""

import argparse
import base64
import csv
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"
VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf8"))["project"][
    "version"
]
BASE = "meriloop_brainhouse-" + VERSION
EPOCH = 946684800


def build_environment():
    """Keep provider settings out of build, test and example processes."""
    return {
        key: value
        for key, value in os.environ.items()
        if not key.upper().startswith("BRAINHOUSE_") or key.upper() == "BRAINHOUSE_BROWSER"
    }


def run(*args, cwd):
    subprocess.run(
        args,
        cwd=cwd,
        check=True,
        env={
            **build_environment(),
            "PYTHONPATH": "",
            "PIP_NO_INDEX": "1",
            "PIP_DISABLE_PIP_VERSION_CHECK": "1",
            "SOURCE_DATE_EPOCH": str(EPOCH),
        },
    )


def stage(target, *, root=ROOT, tree="HEAD"):
    """Read a single committed tree, ignoring checkout filters and local edits."""
    git = ["git", "--no-replace-objects"]
    env = build_environment()
    top = subprocess.check_output([*git, "rev-parse", "--show-toplevel"], cwd=root, env=env)
    if not os.path.samefile(os.fsdecode(top.rstrip(b"\r\n")), root):
        raise ValueError("Run the release build from a BrainHouse Git checkout")
    listing = subprocess.check_output([*git, "ls-tree", "-rz", tree], cwd=root, env=env)
    objects = {}
    for entry in filter(None, listing.split(b"\0")):
        header, raw = entry.split(b"\t", 1)
        mode, kind, oid = header.split()
        name = raw.decode()
        if name.startswith(".github/") or name == ".gitignore":
            continue
        if kind != b"blob" or mode not in (b"100644", b"100755"):
            raise ValueError("Expected regular source files")
        if not (target / name).resolve().is_relative_to(target.resolve()):
            raise ValueError("Unexpected source path")
        objects[name] = oid
    # Batch by object ID so HEAD cannot change the inputs between files.
    data = io.BytesIO(
        subprocess.check_output(
            [*git, "cat-file", "--batch"],
            cwd=root,
            env=env,
            input=b"".join(oid + b"\n" for oid in objects.values()),
        )
    )
    files = {}
    for name, expected in objects.items():
        oid, kind, size = data.readline().split()
        content = data.read(int(size))
        if (
            oid != expected
            or kind != b"blob"
            or len(content) != int(size)
            or data.read(1) != b"\n"
        ):
            raise ValueError("Unexpected source object")
        path = target / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as dest:
            dest.write(content)
        files[name] = content
    return files


def verify_project_metadata(data, tracked):
    """Only ship the public project fields and the committed long description."""
    project = tomllib.loads(tracked["pyproject.toml"].decode("utf8"))["project"]
    headers, separator, body = data.replace(b"\r\n", b"\n").partition(b"\n\n")
    if not separator or body != tracked["README.md"].replace(b"\r\n", b"\n"):
        raise ValueError("Unexpected package description")
    expected = Counter(
        {
            ("Name", project["name"]): 1,
            ("Version", project["version"]): 1,
            ("Summary", project["description"]): 1,
            ("Requires-Python", project["requires-python"]): 1,
            ("License-Expression", project["license"]): 1,
            ("License-File", "LICENSE"): 1,
            ("Description-Content-Type", "text/markdown"): 1,
        }
    )
    dependencies = Counter(Requirement(spec) for spec in project["dependencies"])
    for extra, specs in project["optional-dependencies"].items():
        expected["Provides-Extra", extra] += 1
        for spec in specs:
            dependencies[Requirement(f'{spec}; extra == "{extra}"')] += 1

    fields = Counter()
    requirements = Counter()
    for line in headers.decode("utf8").split("\n"):
        key, delimiter, value = line.partition(": ")
        if not delimiter:
            raise ValueError("Unexpected package header")
        if key == "Requires-Dist":
            try:
                requirements[Requirement(value)] += 1
            except ValueError:
                raise ValueError("Invalid package requirement") from None
        elif key == "Metadata-Version" and re.fullmatch(r"2\.[0-9]", value):
            fields["format"] += 1
        elif key == "Dynamic" and value.lower() == "license-file":
            fields["license"] += 1
        else:
            fields[key, value] += 1
    if (
        fields.pop("format", 0) != 1
        or fields.pop("license", 0) > 1
        or fields != expected
        or requirements != dependencies
    ):
        raise ValueError("Unexpected package metadata")


def normalize(source, output, tracked):
    """Read only regular files. Rebuild headers without user, group or host timestamps."""
    generated = {
        "PKG-INFO",
        "setup.cfg",
        *(
            "meriloop_brainhouse.egg-info/" + name
            for name in (
                "PKG-INFO",
                "SOURCES.txt",
                "dependency_links.txt",
                "requires.txt",
                "top_level.txt",
            )
        ),
    }
    seen = set()
    with (
        tarfile.open(source, "r:gz") as archive,
        output.open("wb") as raw,
        gzip.GzipFile(
            filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=1
        ) as compressed,
        tarfile.open(fileobj=compressed, mode="w") as normalized,
    ):
        for member in archive:
            if member.isdir():
                continue
            name = str(PurePosixPath(member.name).relative_to(BASE))
            if not member.isfile() or name in seen or name not in tracked.keys() | generated:
                raise ValueError("Unexpected or duplicate source member")
            seen.add(name)
            data = archive.extractfile(member).read()
            if name in tracked and data != tracked[name]:
                raise ValueError("Packaged source differs from Git snapshot")
            if PurePosixPath(name).name == "PKG-INFO":
                verify_project_metadata(data, tracked)
            clean = tarfile.TarInfo(f"{BASE}/{name}")
            clean.size = len(data)
            clean.mtime = EPOCH
            normalized.addfile(clean, io.BytesIO(data))
    if "PKG-INFO" not in seen or not tracked.keys() <= seen:
        raise ValueError("Missing tracked sources")
    return seen


def unpack_release(source, target, expected):
    """Build only from files read back from the final distribution."""
    pending = {f"{BASE}/{name}": name for name in expected}
    with tarfile.open(source, "r:gz") as archive:
        for member in archive:
            if not member.isfile() or member.name not in pending:
                raise ValueError("Unexpected or duplicate release member")
            name = pending.pop(member.name)
            if member.uid or member.gid or member.uname or member.gname or member.pax_headers:
                raise ValueError("Unexpected release metadata")
            if member.mtime != EPOCH:
                raise ValueError("Unexpected release timestamp")
            path = target / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as dest:
                shutil.copyfileobj(archive.extractfile(member), dest)
    if pending:
        raise ValueError("Incomplete release archive")


def verify_record(archive, record):
    """Check the SHA-256 manifest produced by our unsigned setuptools build."""
    pending = set(archive.namelist())
    with (
        archive.open(record) as raw,
        io.TextIOWrapper(raw, encoding="utf8", newline="") as text,
    ):
        for name, digest, size in csv.reader(text, strict=True):
            if name not in pending:
                raise ValueError("Unexpected or duplicate wheel record")
            pending.remove(name)
            if name == record:
                if digest or size:
                    raise ValueError("Unexpected self-reference in wheel record")
                continue
            data = archive.read(name)
            checksum = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
            if digest != "sha256=" + checksum.decode("ascii") or size != str(len(data)):
                raise ValueError("Wheel record differs from file")
    if pending:
        raise ValueError("Incomplete wheel record")


def verify_wheel(wheel, tracked):
    expected = {name for name in tracked if name.startswith("brainhouse/")}
    info = BASE + ".dist-info/"
    expected.update(
        info + f for f in ("METADATA", "WHEEL", "RECORD", "top_level.txt", "licenses/LICENSE")
    )
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        if len(names) != len(expected) or set(names) != expected or archive.testzip():
            raise ValueError("Unexpected wheel contents")
        if archive.comment or any(entry.comment or entry.extra for entry in archive.infolist()):
            raise ValueError("Unexpected wheel metadata")
        verify_record(archive, info + "RECORD")
        verify_project_metadata(archive.read(info + "METADATA"), tracked)
        for name in expected:
            if name.startswith("brainhouse/") and archive.read(name) != tracked[name]:
                raise ValueError("Packaged module differs from Git snapshot")
        if archive.read(info + "licenses/LICENSE") != tracked["LICENSE"]:
            raise ValueError("License mismatch")


def smoke(wheel, folder, *, check_examples=False):
    run(sys.executable, "-I", "-m", "venv", "env", cwd=folder)
    python = folder / "env" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    run(python, "-I", "-m", "pip", "install", "--no-index", "./" + wheel.name, cwd=wheel.parent)
    run(python, "-I", "-m", "pip", "check", cwd=folder)
    for module in ("brainhouse", "brainhouse.pilot"):
        run(python, "-I", "-m", module, cwd=folder)
    check = """
from importlib.metadata import version
from importlib.resources import files
from brainhouse.studio import ASSETS
from brainhouse.session import session
from brainhouse.experiment import evaluate
from brainhouse.retrieval_probe import probe
import sys
assert version("meriloop-brainhouse") == sys.argv[1]
for name, _ in ASSETS.values():
    assert files("brainhouse").joinpath("web", name).read_bytes()
events = []
assert session(12, 25, events.append)["synthesis"] == "Invite 12 users."
assert events[-1]["stage"] == "saved"
assert len(evaluate()["summary"]) == 4
assert probe()["scores"]["lexical"]["answerable"] == 6
assert "sentence_transformers" not in sys.modules
"""
    run(python, "-I", "-c", check, VERSION, cwd=folder)
    if check_examples:
        # Supply only the recording from the unpacked release, keeping the
        # checkout and the unpacked Python sources off the import path.
        (folder / "docs").mkdir()
        sample = Path("docs/pilot-over-capacity.json")
        shutil.copyfile(folder / BASE / sample, folder / sample)
        check_readme_commands(python, folder)


def check_round_lookup(report):
    """Check historical answers against prior rounds in the installed CLI report."""
    if report["model_requests"] != 0 or set(report["arms"]) != {"reinforced", "unreinforced"}:
        raise ValueError("Unexpected round lookup conditions")
    for arm in report["arms"].values():
        if len(arm["runs"]) != 8:
            raise ValueError("Incomplete round lookup schedules")
        for run in arm["runs"]:
            answers = {}
            if len(run["rounds"]) != 8:
                raise ValueError("Incomplete round lookup sequence")
            for turn, row in enumerate(run["rounds"], 1):
                if (
                    row["round"] != turn
                    or row["answer"] != min(row["limits"])
                    or not row["confirmed_at_save"]
                    or row["history_confirmed_at_save"] != (turn == 1)
                    or len(row["lookups"]) != turn
                ):
                    raise ValueError("Unexpected round lookup decision")
                for target, q in enumerate(row["lookups"], 1):
                    if (
                        q["target"] != target
                        or q["receipt_answer"] != answers.get(target)
                        or q["receipt_source"] != (target if target < turn else None)
                        or q["current_confirmed"]
                    ):
                        raise ValueError("Unexpected round lookup receipt")
                answers[turn] = row["answer"]
        for policy, count in (("mixed", 8), ("facts_only", 64)):
            scores = arm["verification"][policy]
            if (
                scores["history_confirmed_at_save"] != count
                or scores["receipt_supported"] != 224
                or scores["correct"] != 64
            ):
                raise ValueError("Unexpected round lookup verification")


def check_readme_commands(python, folder):
    """Exercise the offline CLI from the installed wheel, outside the source tree."""
    env = build_environment()

    def report(module, *args):
        return json.loads(
            subprocess.check_output(
                [python, "-I", "-m", "brainhouse." + module, *args], cwd=folder, env=env
            )
        )

    experiment = report("experiment")
    if len(experiment["summary"]) != 4 or len(experiment["paired_accuracy"]) != 4:
        raise ValueError("Missing experiment conditions")
    if report("experiment", "--studio-depth")["total_pairs"] != 1_000_000:
        raise ValueError("Incomplete Studio coverage")
    changes = report("experiment", "--changing-limits")
    policies = changes["policies"]
    if (
        changes["model_requests"] != 0
        or set(policies)
        != {
            "fresh",
            "distinct",
            "four_facts",
            "retire_peer",
            "facts",
            "short_query",
            "numeric_fact",
            "recent_numeric",
        }
        or any(
            arm["scheduled"] != 64
            or len(arm["runs"]) != 8
            or any(len(run["rounds"]) != 8 for run in arm["runs"])
            for arm in policies.values()
        )
    ):
        raise ValueError("Incomplete changing-limit comparison")
    for arm in policies.values():
        rows = [row for run in arm["runs"] for row in run["rounds"]]
        correct = seen = previous = wrong_matches = 0
        for row in rows:
            prior = {n for hit in row["recalls"].values() for n in hit["prior_answers"]}
            answer = row["answer"]
            target = min(row["limits"])
            correct += answer == target
            seen += bool(prior)
            previous += any(
                row["round"] - 1 in h["prior_rounds"] for h in row["recalls"].values()
            )
            wrong_matches += answer != target and answer in prior
        if (correct, seen, previous, wrong_matches) != (
            arm["correct"],
            arm["history_seen"],
            arm["previous_round_seen"],
            arm["wrong_matches_history"],
        ):
            raise ValueError("Inconsistent changing-limit scores")
    check_round_lookup(report("experiment", "--round-lookup"))
    sample = "docs/pilot-over-capacity.json"
    replay = report("experiment", "--compare-arbiters", sample)
    if (
        replay["model_requests"] != 0
        or replay["attempts"]
        or replay["recorded_arbiter_measurements"] is not None
        or [item["measurements"] for item in replay["plan"]]
        != [{}, {"support": 12, "servers": 25}]
        or [item["input_chars"] for item in replay["plan"]] != [419, 497]
        or replay["stage_path"]
        != {"proposal_min": "exact", "revision_min": "over", "decision": "over"}
        or (replay["expected"], replay["recorded_answer"]) != (12, 14)
        or replay["recorded_positions"]
        != dict(
            gap_before=8,
            gap_after=3,
            gap_change=-5,
            capacity_delta_before=0,
            capacity_delta_after=2,
            absolute_error_change=2,
        )
    ):
        raise ValueError("Unexpected recorded decision")
    review = report("experiment", "--compare-reviews", sample, "--vary-review")
    plan = review["plan"]
    if (
        review["model_requests"] != 0
        or review["attempts"]
        or review["recorded_positions"] != replay["recorded_positions"]
        or [item["peer_review"] for item in plan] != [11, 16, 16, 11, 14, 19, 19, 14]
        or any(
            len({item["input_chars"] for item in batch}) != 1 for batch in (plan[:4], plan[4:])
        )
        or any(
            review["sensitivity"][actor]["shifted_minus_recorded"] != [None, None]
            for actor in ("support", "servers")
        )
    ):
        raise ValueError("Unexpected offline review plan")
    if report("retrieval_probe")["baseline"]["scores"]["lexical"]["answerable"] != 6:
        raise ValueError("Unexpected retrieval baseline")
    for flags, backend in (([], "lexical"), (["--words"], "words")):
        history = report("retrieval_probe", "--history", *flags)
        if history["backend"] != backend or len(history["cases"]) != 16:
            raise ValueError("Unexpected history comparison")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-sdist", action="store_true", help="Run pytest from the archive")
    args = parser.parse_args()
    DIST.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=DIST) as tmp:
        work = Path(tmp)
        checkout = work / "checkout"
        tracked = stage(checkout)
        if tomllib.loads(tracked["pyproject.toml"].decode())["project"]["version"] != VERSION:
            raise ValueError("The local project version differs from HEAD")
        output = work / "output"
        output.mkdir()
        source = BASE + ".tar.gz"
        run(sys.executable, "-m", "build", "--no-isolation", "--sdist", cwd=checkout)
        unpacked = work / BASE
        expected = normalize(checkout / "dist" / source, output / source, tracked)
        unpack_release(output / source, unpacked, expected)
        run(
            sys.executable,
            "-m",
            "build",
            "--no-isolation",
            "--wheel",
            "--outdir",
            output,
            cwd=unpacked,
        )
        wheel = output / (BASE + "-py3-none-any.whl")
        verify_wheel(wheel, tracked)
        if args.test_sdist:
            run(sys.executable, "-m", "pytest", "-q", cwd=unpacked)
        smoke(wheel, work, check_examples=args.test_sdist)
        for artifact in (wheel, output / source):
            artifact.replace(DIST / artifact.name)
    print("Verified wheel and source distribution for", VERSION)


if __name__ == "__main__":
    main()
