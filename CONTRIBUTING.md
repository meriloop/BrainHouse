# Developing BrainHouse

Use Python 3.11 or later in a virtual environment. From the repository root run

```sh
python -m pip install -e ".[dev]"
python -m pytest -q
ruff check brainhouse tests tools
ruff format --check brainhouse tests tools
python -m brainhouse
```

Use synthetic examples and temporary directories. Keep tests offline and deterministic. For changes to recall, include an example query and the expected ordering. For changes to the council, test what each responder receives.

Keep keys, personal prompts, database files and local environment files out of commits and bug reports. Report reproducible issues with the Python version, operating system, steps, expected behavior and observed output.

Use full option names with the packaged commands. For example, only
`--local` enables a local model in the experiment. Shortened options such
as `--l` are rejected. Use `--help` to list the supported arguments.
Parsing errors omit the supplied arguments. The offline demos and retrieval
probe also omit operating system paths and SQLite details on storage errors.
This does not clear shell history or change exceptions raised by library calls.

## Release assets

The mountain house cover was generated with AI. Its published PNG preserves the
original pixels and omits the embedded provenance manifest, which contained
instance identifiers. Do not treat the distributed copy as a signed original.

Check release archives independently from the checkout. Exclude working
databases, caches, logs and private configuration. Verify authors, commit
messages and all reachable historical files before distributing a Git bundle.

## Build and validate locally

After installing the development extras, run `python tools/release.py` from a
BrainHouse Git checkout. The local script reads the file contents from a
single Git snapshot at `HEAD`, skipping the workflow directory and
`.gitignore`. Staged, unstaged and untracked edits stay out of the packaged
sources. Commit the changes you want to distribute first. The build stops
if the local project version differs from the snapshot. Use a clean checkout
so that the build script itself also matches that commit. The build uses
installed tools without fetching packages.

The source distribution includes the translated guides, examples, tests,
studio assets and demo recording. The build strips ownership and local
timestamps from the source archive. It reopens the finished archive, checks
its members and metadata, builds a wheel from the extracted files, verifies
the wheel contents and installs it into a fresh virtual environment without
network access. Each wheel file must appear exactly once in `RECORD`, with
matching SHA-256 and size fields except for the manifest's own empty fields.
The check rejects extra ZIP metadata and comments. It also checks the
generated source and wheel package headers against the committed project
settings and compares the long description with the English README. Extra
contact fields, project links and undeclared dependencies stop the build.
These checks establish internal consistency. They cannot authenticate the
distributor.
Both artifacts appear in `dist/` after
the smoke checks pass. The command replaces existing artifacts of the same
version. It never publishes packages.

Use `python tools/release.py --test-sdist` to run pytest from the unpacked
archive and the setup guide experiment and retrieval commands from the installed
wheel. The release script drops BrainHouse model settings from subprocesses,
including build tools and tests. It retains `BRAINHOUSE_BROWSER` for optional
browser checks. The installed examples run outside the checkout. A regression
test compares the commands exercised with all three translated setup guides.
The CI build uses this option. To check a source distribution
without Git, unpack a trusted archive and enter the directory containing
`pyproject.toml`. With the development dependencies already installed, run

```sh
python -m pytest -q
python -m build --wheel --no-isolation
```

For a byte comparison with the release wheel, set the environment variable
`SOURCE_DATE_EPOCH` to `946684800` before building and use the same Python,
build tools and compression library. Other toolchains may produce different
archive bytes even with identical modules.

See the [browser check](docs/studio.md#browser-regression-check) for optional
Playwright tests. The CI matrix exercises Windows and Linux. A separate
Linux job runs the Chromium checks.
