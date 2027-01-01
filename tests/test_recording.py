"""What the recorder sees, and that it leaves the program alone."""

import subprocess
import sys

import pytest
import torch
from conftest import line
from torch.utils._python_dispatch import TorchDispatchMode

from firstdiff import cli, trace

MODEL = """
import torch
torch.manual_seed(0)
model = torch.nn.Sequential(torch.nn.Linear(6, 8), torch.nn.Tanh(), torch.nn.Linear(8, 2))
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
for _ in range(3):
    x = torch.randn(5, 6)
    loss = model(x).square().mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    print(loss.item().hex())
"""


def record(tmp_path, text, name="p"):
    path = tmp_path / f"{name}.py"
    path.write_text(text)
    folder = tmp_path / name
    folder.mkdir()
    assert cli.run([sys.executable, str(path)], str(folder)) == 0
    return trace.read_folder(str(folder))


def test_recording_does_not_change_the_numbers(tmp_path):
    path = tmp_path / "m.py"
    path.write_text(MODEL)
    plain = subprocess.run([sys.executable, path], capture_output=True, text=True).stdout
    env = cli.environment(str(tmp_path))
    watched = subprocess.run(
        [sys.executable, path], capture_output=True, text=True, env=env
    ).stdout
    assert plain and plain == watched


def test_no_errors_inside_the_recorder(tmp_path):
    (found,) = record(tmp_path, MODEL)
    assert found.complete
    last = (tmp_path / "p").glob("*.trace")
    assert '"errors": 0' in next(last).read_text().splitlines()[-1]


def test_backward_work_points_at_the_forward_line(tmp_path):
    (found,) = record(tmp_path, MODEL)
    backward = [op for op in found.ops if op.get("b") and op["o"].startswith("mm")]
    assert backward
    for op in backward:
        assert found.stack(op)[0][3] == "loss = model(x).square().mean()"
        assert op["m"] in ("Sequential.0", "Sequential.2")


def test_existing_sitecustomize_still_runs(tmp_path, monkeypatch):
    (tmp_path / "site").mkdir()
    (tmp_path / "site" / "sitecustomize.py").write_text("import os; os.environ['SC'] = '1'")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "site"))
    record(tmp_path, "import os, torch; assert os.environ['SC'] == '1'; torch.ones(2) + 1")


@pytest.mark.skipif(
    not hasattr(TorchDispatchMode, "ignore_compile_internals"),
    reason="this PyTorch never compiles while operations are being recorded",
)
def test_torch_compile_still_compiles(tmp_path):
    record(
        tmp_path,
        """
import torch
from torch._dynamo.testing import CompileCounter
counter = CompileCounter()
f = torch.compile(torch.nn.Linear(4, 4), backend=counter)
f(torch.ones(2, 4))
assert counter.frame_count == 1
""",
    )


def test_unwritten_memory_is_ignored(run):
    found = run(
        """
        import torch
        for n in range(20):
            x = torch.empty(1000)
            x[:500] = 1.0
            x[500:] = 2.0
            torch.empty(1000)
        print(x.sum().item())
        """
    )
    assert found["same"]


def test_reused_addresses_do_not_confuse_it(run):
    found = run(
        """
        import numpy, torch
        total = torch.zeros(3)
        for n in range(300):
            x = torch.from_numpy(numpy.full(3, n, dtype="float32"))
            total += (x * 2).relu()
            del x
        print(total.sum().item())
        """
    )
    assert found["same"]


def test_memory_changed_through_numpy_is_noticed(run):
    text = """
        import numpy, torch
        data = numpy.ones(10, dtype="float32")
        x = torch.from_numpy(data)
        print(x.sum().item())
        data[3] = VALUE
        print((x * 2).sum().item())
        """
    found = run(text.replace("VALUE", "5"), text.replace("VALUE", "6"))
    assert not found["same"]
    assert line(found) == "print((x * 2).sum().item())"


def test_loader_workers(run):
    text = """
        import torch
        class Items(torch.utils.data.Dataset):
            def __len__(self):
                return 16
            def __getitem__(self, i):
                return torch.full((3,), float(i) + OFFSET)
        if __name__ == "__main__":
            torch.manual_seed(0)
            loader = torch.utils.data.DataLoader(Items(), 4, shuffle=True, num_workers=2)
            for batch in loader:
                print((batch * 2).sum().item())
        """
    same = text.replace("OFFSET", "0")
    assert run(same)["same"]
    found = run(same, text.replace("OFFSET", "1"))
    assert found["kind"] == "unseen"
    assert line(found) == "print((batch * 2).sum().item())"


def test_stopping_after_some_operations(tmp_path, run):
    endless = """
        import torch
        torch.manual_seed(0)
        while True:
            torch.randn(4) + 1
        """
    found = run(endless, None, "--ops", "50")
    assert found["same"] and found["operations"]["a"] == 50


def test_inference_mode_and_subclasses(run):
    found = run(
        """
        import torch
        class Mine(torch.Tensor):
            pass
        with torch.inference_mode():
            x = torch.ones(4).as_subclass(Mine)
            print((x + 1).sum().item())
        s = torch.eye(3).to_sparse()
        print(torch.sparse.mm(s, torch.ones(3, 1)).sum().item())
        """
    )
    assert found["same"]


def test_version_string():
    assert torch.__version__
