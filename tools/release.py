"""Build from tracked files, normalize source ownership and smoke-test the wheel."""

import argparse
import base64
import csv
import gzip
import hashlib
import io
import os
import shutil
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"
VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf8"))["project"][
    "version"
]
BASE = "meriloop_brainhouse-" + VERSION
EPOCH = 946684800


def run(*args, cwd):
    subprocess.run(
        args,
        cwd=cwd,
        check=True,
        env={
            **os.environ,
            "PYTHONPATH": "",
            "PIP_NO_INDEX": "1",
            "PIP_DISABLE_PIP_VERSION_CHECK": "1",
            "SOURCE_DATE_EPOCH": str(EPOCH),
        },
    )


def stage(target):
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    files = set()
    for name in filter(None, tracked):
        path = ROOT / name
        if name.startswith(".github/") or name == ".gitignore":
            continue
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT):
            raise ValueError("Unexpected source link")
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target / name)
        files.add(name)
    return files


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
            if not member.isfile() or name in seen or name not in tracked | generated:
                raise ValueError("Unexpected or duplicate source member")
            seen.add(name)
            data = archive.extractfile(member).read()
            if name in tracked and data != (ROOT / name).read_bytes():
                raise ValueError("Packaged source differs from checkout")
            clean = tarfile.TarInfo(f"{BASE}/{name}")
            clean.size = len(data)
            clean.mtime = EPOCH
            normalized.addfile(clean, io.BytesIO(data))
    if not tracked <= seen:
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
        for name in expected:
            if (
                name.startswith("brainhouse/")
                and archive.read(name) != (ROOT / name).read_bytes()
            ):
                raise ValueError("Packaged module differs from checkout")
        if archive.read(info + "licenses/LICENSE") != (ROOT / "LICENSE").read_bytes():
            raise ValueError("License mismatch")


def smoke(wheel, folder):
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-sdist", action="store_true", help="Run pytest from the archive")
    args = parser.parse_args()
    DIST.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=DIST) as tmp:
        work = Path(tmp)
        checkout = work / "checkout"
        tracked = stage(checkout)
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
        smoke(wheel, work)
        for artifact in (wheel, output / source):
            artifact.replace(DIST / artifact.name)
    print("Verified wheel and source distribution for", VERSION)


if __name__ == "__main__":
    main()
