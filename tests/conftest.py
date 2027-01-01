import json
import os
import subprocess
import sys
import textwrap

import pytest


@pytest.fixture
def run(tmp_path):
    """Run firstdiff on small programs given as text and return its answer."""

    def go(before, after=None, *options, files=None):
        for name, text in {"a.py": before, "b.py": after, **(files or {})}.items():
            if text is not None:
                (tmp_path / name).write_text(textwrap.dedent(text))
        command = [sys.executable, "a.py"]
        if after is not None:
            command += ["--vs", sys.executable, "b.py"]
        done = subprocess.run(
            [sys.executable, "-m", "firstdiff", "--json", *options, *command],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            env={**os.environ, "OMP_NUM_THREADS": "1", "FIRSTDIFF_DEBUG": "1"},
        )
        assert done.returncode in (0, 1), done.stderr
        found = json.loads(done.stdout)
        assert found["same"] == (done.returncode == 0)
        return found

    return go


def line(found, side="b"):
    """Source text of the line that was named."""
    spot = found[side] or found["a"] or found["b"]
    return spot["stack"][0]["source"]
