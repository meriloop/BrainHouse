# Developing BrainHouse

Use Python 3.11 or later in a virtual environment. From the repository root run

```sh
python -m pip install -e ".[dev]"
python -m pytest -q
ruff check brainhouse tests
ruff format --check brainhouse tests
python -m brainhouse
```

Use synthetic examples and temporary directories. Keep tests offline and deterministic. For changes to recall, include an example query and the expected ordering. For changes to the council, test what each responder receives.

Keep keys, personal prompts, database files and local environment files out of commits and bug reports. Report reproducible issues with the Python version, operating system, steps, expected behavior and observed output.
