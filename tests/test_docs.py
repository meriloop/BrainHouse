"""Release-facing links, examples and metadata should match the checkout."""

import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
READMES = sorted(ROOT.glob("README*.md"))
GUIDES = sorted((ROOT / "docs").glob("guide*.md"))
DOCS = [*READMES, *sorted((ROOT / "docs").glob("*.md")), ROOT / "CONTRIBUTING.md"]


def test_translated_entry_points():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf8"))["project"]
    version = project["version"]
    wheel = f"{project['name'].replace('-', '_')}-{version}-py3-none-any.whl"
    assert {p.name for p in READMES} == {
        "README.md",
        "README.es.md",
        "README.zh-CN.md",
    }
    assert {p.name for p in GUIDES} == {p.name.replace("README", "guide") for p in READMES}
    demo = "(https://cdn.jsdelivr.net/gh/meriloop/BrainHouse@v0.2.0/docs/studio.mp4)"
    for path in READMES:
        text = path.read_text(encoding="utf8")
        assert "docs/" + path.name.replace("README", "guide") in text
        assert version in text and "python -m brainhouse.studio" in text
        assert "(docs/studio.gif)" in text and "(docs/mcp.md)" in text
        assert demo in text and "**Play example**" in text
    for path in GUIDES:
        text = path.read_text(encoding="utf8")
        assert version in text
        assert f"python -m pip install --no-index ./{wheel}" in text.splitlines()
        for module in ("studio", "experiment", "retrieval_probe", "pilot"):
            assert f"python -m brainhouse.{module}" in text
        assert demo in text
        assert "**Play example**" in text
        assert "python -m brainhouse.experiment --studio-depth" in text
        assert "python -m brainhouse.experiment --changing-limits" in text
        assert "`joint_accuracy`" in text
        assert "python -m brainhouse.retrieval_probe --history --words" in text
        assert "require_current_sources=True" in text
        assert "inspect_round(" in text


@pytest.mark.parametrize("path", DOCS, ids=[p.name for p in DOCS])
def test_local_links(path):
    text = path.read_text(encoding="utf8")
    for dest in re.findall(r'\]\(([^)]+)\)|href="([^"]+)"', text):
        url = dest[0] or dest[1]
        if url.startswith(("https://", "http://")):
            continue
        name, _, anchor = url.partition("#")
        target = (path.parent / name).resolve() if name else path
        assert target.is_relative_to(ROOT) and target.is_file(), name
        if anchor:
            headings = re.findall(r"^#+ (.+)$", target.read_text(encoding="utf8"), re.M)
            assert anchor in [h.lower().replace(" ", "-") for h in headings]


@pytest.mark.parametrize(
    "name",
    [p.name for p in READMES]
    + ["docs/" + p.name for p in GUIDES]
    + ["docs/council.md", "docs/storage.md"],
)
def test_offline_examples(name, tmp_path):
    text = (ROOT / name).read_text(encoding="utf8")
    snippets = re.findall(r"```python\n(.*?)```", text, re.S)
    checked = 0
    for code in snippets:
        compile(code, name, "exec")
        if "BRAINHOUSE_ENCODER_DIR" in code:
            continue
        result = subprocess.run(
            [
                sys.executable,
                "-I",
                "-c",
                "import sys; sys.path.insert(0, sys.argv[1])\n" + code,
                str(ROOT),
            ],
            cwd=tmp_path,
            check=True,
            timeout=15,
            capture_output=True,
        )
        if name.startswith("docs/guide") and "inspect_round(" in code:
            assert result.stdout.splitlines() == [
                b"Invite 12 users.",
                b"support outdated",
                b"servers current",
            ]
        checked += 1
    assert checked
