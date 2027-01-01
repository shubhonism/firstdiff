# Contributing

The most useful things right now:

1. **Run it on a GPU** and open an issue with what happened, even if it just worked.
2. **Send a case it gets wrong.** Two short scripts and the line it should have named. Wrong answers are bugs.

## Setup

```
git clone https://github.com/shubhonism/firstdiff && cd firstdiff
python -m venv .venv && . .venv/bin/activate
pip install torch numpy pytest pytest-xdist ruff && pip install -e .
pytest -n auto
python bench/run.py            # about two minutes on four cores
python bench/run.py mask       # only the cases with "mask" in the name
ruff format . && ruff check .
```

## Where things are

- `recorder.py` runs inside the user's program. It may import only the standard library and torch, and must never change a result or stop the program.
- `compare.py` has no torch code: it works on recordings.
- `report.py` turns a result into words. Say what happened in plain sentences.
- `bench/cases.py` holds the cases. When you fix a wrong answer, add it there or in `tests/`.

Help from AI tools is fine. Please run the tests, read what you send, and say so in the pull request.
