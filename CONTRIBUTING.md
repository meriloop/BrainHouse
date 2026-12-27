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

## Release assets

The mountain house cover was generated with AI. Its published PNG preserves the
original pixels and omits the embedded provenance manifest, which contained
instance identifiers. Do not treat the distributed copy as a signed original.

Check release archives independently from the checkout. Exclude working
databases, caches, logs and private configuration. Verify authors, commit
messages and all reachable historical files before distributing a Git bundle.

## Build and validate locally

After installing the development extras, run `python tools/release.py` from a
Git checkout. The script stages tracked sources in a temporary directory and
uses the installed build tools without fetching packages. Keep the checkout
clean so the staged file contents match the commit you intend to distribute.

The source distribution includes the translated guides, examples, tests,
studio assets and demo recording. The build strips ownership and local
timestamps from the source archive. It builds a wheel from those same source
files, verifies the wheel contents and installs it into a fresh virtual
environment without network access. Both artifacts appear in `dist/` after
the smoke checks pass. The command replaces existing artifacts of the same
version. It never publishes packages.

See the [browser check](docs/studio.md#browser-regression-check) for optional
Playwright tests. The CI matrix exercises Windows and Linux. A separate
Linux job runs the Chromium checks.
