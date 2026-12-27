"""Exercise the final source archive reader without a Git checkout."""

import io
import runpy
import tarfile
from pathlib import Path

import pytest

release = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools" / "release.py"))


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
