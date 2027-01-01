import pytest
import torch

from firstdiff import compare
from firstdiff import fingerprint as fp
from firstdiff.compare import relative_difference


def exact(t):
    return fp.exact(fp.flatten(t)).item()


def sketch(t):
    return fp.sketch(fp.flatten(t)).tolist()


@pytest.mark.parametrize("size", [1, 7, 16384, 16385, 100_000, 5_000_000])
def test_one_changed_bit_changes_the_exact_fingerprint(size):
    x = torch.randn(size)
    y = x.clone()
    at = size // 2
    y[at] = torch.nextafter(y[at], torch.tensor(float("inf")))
    assert exact(x) != exact(y)
    assert exact(x) == exact(x.clone())


@pytest.mark.parametrize(
    "dtype",
    [torch.float64, torch.float16, torch.bfloat16, torch.int64, torch.int8, torch.bool]
    + [torch.complex64],
)
def test_every_kind_of_number(dtype):
    x = (torch.randn(50) * 5).to(dtype)
    y = x.clone()
    y[3] = ~y[3] if dtype == torch.bool else y[3] + 1
    assert exact(x) != exact(y)


def test_order_matters():
    x = torch.randn(40_000)
    assert exact(x) != exact(x.flip(0))
    assert exact(x) != exact(x.roll(16384))  # whole rows swapped
    assert exact(torch.zeros(5)) != exact(torch.zeros(6))


def test_layout_in_memory_does_not_matter():
    x = torch.randn(30, 40)
    assert exact(x.t()) == exact(x.t().contiguous())


@pytest.mark.parametrize("size", [20, 1000, 50_000, 3_000_000])
@pytest.mark.parametrize("amount", [1e-7, 1e-4, 1e-1])
def test_sketches_measure_a_difference(size, amount):
    torch.manual_seed(size)
    x = torch.randn(size, dtype=torch.float64)
    y = x + amount * torch.randn(size, dtype=torch.float64)
    true = ((x - y).norm() / max(x.norm(), y.norm())).item()
    guess = relative_difference(sketch(x), sketch(y))
    assert true / 3 < guess < true * 3


def test_sketch_error_is_as_documented():
    """With 16 numbers the estimate is usually within a third of the truth."""
    torch.manual_seed(0)
    ratios = []
    for _ in range(300):
        x = torch.randn(200, dtype=torch.float64)
        y = x + 0.01 * torch.randn(200, dtype=torch.float64)
        true = ((x - y).norm() / max(x.norm(), y.norm())).item()
        ratios.append(relative_difference(sketch(x), sketch(y)) / true)
    close = sum(2 / 3 < r < 4 / 3 for r in ratios) / len(ratios)
    assert close > 0.9


def test_nan_is_counted_and_does_not_spoil_the_rest():
    x = torch.randn(100)
    y = x.clone()
    y[5] = float("nan")
    assert exact(y) == exact(y.clone())
    assert relative_difference(sketch(x), sketch(y)) == float("inf")
    assert relative_difference(sketch(y), sketch(y)) == 0.0


def test_the_two_halves_agree_on_the_format():
    assert compare.WIDTH == fp.WIDTH
