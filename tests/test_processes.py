"""Training spread over several processes, on the CPU."""

import socket

from conftest import line

PROGRAM = """
import os, torch
import torch.distributed as dist
import torch.multiprocessing as mp

def work(rank, size):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="@PORT@")
    dist.init_process_group("gloo", rank=rank, world_size=size)
    torch.manual_seed(0)
    model = torch.nn.parallel.DistributedDataParallel(torch.nn.Linear(8, 4))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    torch.manual_seed([0, @SEED@][rank])
    for _ in range(3):
        x = torch.randn(4, 8)
        loss = model(x).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    dist.destroy_process_group()

if __name__ == "__main__":
    mp.spawn(work, (2,), 2)
"""


def program(seed):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    return PROGRAM.replace("@PORT@", str(port)).replace("@SEED@", str(seed))


def test_same(run):
    assert run(program(1))["same"]


def test_the_rank_that_differs_first_is_found(run):
    found = run(program(1), program(2))
    assert found["kind"] == "random"
    assert found["rank"] == "1"
    assert line(found) == "x = torch.randn(4, 8)"
