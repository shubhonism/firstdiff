"""The answer for each kind of difference. bench/ has many more cases."""

import subprocess
import sys

from conftest import line

START = """
import torch
torch.manual_seed(0)
x = torch.randn(4, 4)
"""


def test_same_program_twice(run):
    found = run(START + "print((x @ x).sum().item())")
    assert found["same"] and found["tolerance"] == 0


def test_settings(run):
    found = run(
        START + "print(x.softmax(0).max().item())",
        START + "print(x.softmax(1).max().item())",
    )
    assert found["kind"] == "arguments"
    assert "dim: 0 in run A, 1 in run B" in " ".join(found["explanation"])


def test_layout(run):
    found = run(
        START + "y = x.view(2, 8)\nprint((y * y[0]).sum().item())",
        START + "y = x.t().reshape(2, 8)\nprint((y * y[0]).sum().item())",
    )
    assert not found["same"]
    assert "y" in line(found)


def test_wiring(run):
    more = START + "y = torch.randn(4, 4)\n"
    found = run(more + "print((x @ x).sum().item())", more + "print((x @ y).sum().item())")
    assert found["kind"] == "wiring"
    assert "Input 2" in found["explanation"][0]


def test_something_extra(run):
    found = run(
        START + "print(x.sum().item())", START + "x = x * 1.5\nprint(x.sum().item())"
    )
    assert found["kind"] == "extra" and found["a"] is None
    assert line(found) == "x = x * 1.5"


def test_precision(run):
    found = run(
        START + "print((x.double() @ x.double()).sum().item())",
        START + "print((x @ x).double().sum().item())",
        "--tol",
        "0",
    )
    assert not found["same"]


def test_unseeded_numpy(run):
    found = run(
        """
        import numpy, torch
        x = torch.from_numpy(numpy.random.rand(3))
        print(x.sum().item())
        """
    )
    assert found["kind"] == "outside"
    assert "NumPy's random generator" in " ".join(found["explanation"])


def test_extra_random_draw_is_named(run):
    found = run(
        START + "print(torch.rand(3).sum().item())",
        START + "noise = torch.rand(2)\nprint(torch.rand(3).sum().item())",
    )
    assert found["kind"] == "random"
    assert "> noise = torch.rand(2)" in found["explanation"]


def test_different_seeds_are_named(run):
    found = run(START, START.replace("seed(0)", "seed(5)"))
    assert found["kind"] == "random"
    assert "0 in run A and 5 in run B" in " ".join(found["explanation"])


def test_an_operation_that_is_not_repeatable(run):
    """Same input and different output, made here with a custom operation."""
    found = run(
        START
        + """
import time
from torch.library import Library
lib = Library("mine", "DEF")
lib.define("wobble(Tensor x) -> Tensor")
lib.impl("wobble", lambda x: x + time.time_ns() % 1000003, "CPU")
y = torch.ops.mine.wobble(x)
print(y.sum().item())
"""
    )
    assert found["kind"] == "numerics"
    assert line(found) == "y = torch.ops.mine.wobble(x)"


def test_harmless_rewrite_passes(run):
    found = run(
        START + "print((x.exp() / x.exp().sum(-1, keepdim=True)).square().sum().item())",
        START + "print(x.softmax(-1).square().sum().item())",
    )
    assert found["same"] and found["tolerance"] == 1e-5


def test_longer_run(run):
    loop = START + "for _ in range(N):\n    x.mul_(1.1)\nprint(x.sum().item())"
    found = run(loop.replace("N", "3"), loop.replace("N", "5"))
    assert not found["same"]
    assert line(found) == "x.mul_(1.1)"


def test_a_crash_is_reported(run):
    found = run(
        START + "x = x * 2\nx.add_(1)\nx.mul_(3)\n",
        START + "x = x * 2\nraise SystemExit(1)",
    )
    assert found["kind"] == "length" and found["b"] is None
    assert line(found, "a") == "x.add_(1)"


def test_git(tmp_path):
    def git(*args):
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )

    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "layer.py").write_text("def f(x):\n    return x * 2.0\n")
    (tmp_path / "main.py").write_text(
        "import torch\nfrom pkg.layer import f\n"
        "x = torch.load('data.pt')\nprint(f(x).sum().item())\n"
    )
    git("init", "-q")
    git("add", ".")
    git("commit", "-qm", "one")
    make = "import torch; torch.save(torch.ones(5), 'data.pt')"
    subprocess.run([sys.executable, "-c", make], cwd=tmp_path, check=True)

    def compare():
        return subprocess.run(
            [sys.executable, "-m", "firstdiff", "--git", "HEAD", sys.executable, "main.py"],
            cwd=tmp_path,
            capture_output=True,
            text=True,
        )

    done = compare()
    assert done.returncode == 0, done.stdout + done.stderr
    (tmp_path / "pkg" / "layer.py").write_text("def f(x):\n    return x * 2.5\n")
    done = compare()
    assert done.returncode == 1, done.stdout + done.stderr
    assert "return x * 2.0" in done.stdout and "return x * 2.5" in done.stdout


def test_record_and_compare(tmp_path):
    (tmp_path / "p.py").write_text(START + "print(x.sum().item())")
    for name in ("one", "two"):
        subprocess.run(
            [sys.executable, "-m", "firstdiff", "record", name, sys.executable, "p.py"],
            cwd=tmp_path,
            check=True,
        )
    done = subprocess.run(
        [sys.executable, "-m", "firstdiff", "compare", "one", "two"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0 and "bit for bit" in done.stdout


def test_helpful_errors(tmp_path):
    def fails(*args):
        done = subprocess.run(
            [sys.executable, "-m", "firstdiff", *args],
            cwd=tmp_path,
            capture_output=True,
            text=True,
        )
        assert done.returncode == 2
        return done.stderr

    assert "no PyTorch operations" in fails(sys.executable, "-c", "print(1)")
    assert "cannot run nosuchprogram" in fails("nosuchprogram")
    assert "no such folder" in fails("compare", "x", "y")
    assert "firstdiff [options]" in fails()


def test_the_smallest_difference_is_not_called_a_match(run):
    found = run(
        "import torch\nx = torch.zeros(20)\nprint((x + 1).sum().item())",
        "import torch\nx = -torch.zeros(20)\nprint((x + 1).sum().item())",
        "--tol",
        "0",
    )
    assert found["same"]  # minus zero does no harm here: x + 1 is the same
    found = run(
        "import torch\nx = torch.zeros(20).neg_()\n",
        "import torch\nx = torch.zeros(20).mul_(1)\n",
        "--tol",
        "0",
    )
    assert not found["same"]


def test_torch_is_not_needed_where_firstdiff_is_installed():
    code = "import sys; sys.modules['torch'] = None; import firstdiff.cli"
    subprocess.run([sys.executable, "-c", code], check=True)
