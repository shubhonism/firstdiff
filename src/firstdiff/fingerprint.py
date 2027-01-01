"""Two summaries of a tensor: one exact, one that can be subtracted.

``exact`` is a 64-bit number computed from the raw bits. Two tensors with the
same number are, for every practical purpose, bit-for-bit identical.

``sketch`` is 16 numbers, each the sum of all elements under a fixed pattern of
plus and minus signs. Adding signs is linear, so sketch(x) - sketch(y) is the
sketch of (x - y), and its length estimates the length of (x - y). That gives
the size of a difference between two tensors that were never in the same
process, from 128 bytes each. This is the AMS sketch of Alon, Matias and
Szegedy (1996).
"""

import torch

BLOCK = 16384  # elements per row
WIDTH = 16  # numbers in a sketch
CHUNK_ROWS = 256  # rows handled at once, to keep temporary memory small


def _mix(x):
    # splitmix64, written with wrapping int64 arithmetic
    x = x * -7046029254386353131
    x = (x ^ ((x >> 30) & ((1 << 34) - 1))) * -4658895280553007687
    x = (x ^ ((x >> 27) & ((1 << 37) - 1))) * -7723592293110705685
    return x ^ ((x >> 31) & ((1 << 33) - 1))


_tables = {}


def _table(device):
    found = _tables.get(device)
    if found is None:
        weights = _mix(torch.arange(1, BLOCK + 1, dtype=torch.int64)) | 1
        signs = _mix(torch.arange(BLOCK * WIDTH, dtype=torch.int64) + 1_000_003) & 1
        signs = signs.view(BLOCK, WIDTH).double() * 2 - 1
        found = _tables[device] = weights.to(device), signs.to(device)
    return found


def _row_factors(start, stop, device):
    rows = torch.arange(start, stop, dtype=torch.int64, device=device)
    factors = _mix(rows + 77) | 1
    bits = _mix(rows + 5_000_011)
    shifts = torch.arange(WIDTH, dtype=torch.int64, device=device)
    signs = ((bits[:, None] >> shifts) & 1).double() * 2 - 1
    return factors, signs


_INT_VIEW = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def flatten(t):
    """Return the elements in reading order as a plain 1-d real tensor."""
    t = t.detach()
    if t.device.type == "mps":  # no 64-bit floats there
        t = t.cpu()
    t = t.resolve_conj().resolve_neg()
    if t.is_complex():
        t = torch.view_as_real(t)
    return t.reshape(-1)


def _chunks(flat):
    n = flat.numel()
    full = n // BLOCK
    for start in range(0, full, CHUNK_ROWS):
        stop = min(full, start + CHUNK_ROWS)
        yield start, stop, flat[start * BLOCK : stop * BLOCK].view(-1, BLOCK)
    if n % BLOCK:
        yield full, full + 1, flat[full * BLOCK :].view(1, -1)


def exact(flat):
    """64-bit fingerprint of the bits of a 1-d tensor, as a 0-d int64 tensor."""
    weights, _ = _table(flat.device)
    bits = flat.view(_INT_VIEW[flat.element_size()])
    total = torch.full((), _seed(flat.numel()), dtype=torch.int64, device=flat.device)
    for start, stop, rows in _chunks(bits):
        factors, _ = _row_factors(start, stop, flat.device)
        rows = rows.to(torch.int64) * weights[: rows.shape[1]]
        total = total + (rows.sum(1) * factors).sum()
    return total


def _seed(numel):
    return (numel * 0x9E3779B97F4A7C15 + 0x1234567) % (1 << 63)


def sketch(flat):
    """(16 sums, length, count of NaN or infinity) as one float64 tensor."""
    _, signs = _table(flat.device)
    sums = torch.zeros(WIDTH, dtype=torch.float64, device=flat.device)
    square = torch.zeros((), dtype=torch.float64, device=flat.device)
    bad = torch.zeros((), dtype=torch.float64, device=flat.device)
    for start, stop, rows in _chunks(flat):
        rows = rows.double()
        finite = torch.isfinite(rows)
        bad = bad + (~finite).sum()
        rows = torch.where(finite, rows, 0.0)
        _, row_signs = _row_factors(start, stop, flat.device)
        sums = sums + ((rows @ signs[: rows.shape[1]]) * row_signs).sum(0)
        square = square + (rows * rows).sum()
    return torch.cat([sums, square.sqrt()[None], bad[None]])


def relative_difference(a, b):
    """Estimate |x - y| / max(|x|, |y|) from two results of ``sketch``."""
    if a[-1] != b[-1]:
        return float("inf")
    gap = sum((x - y) ** 2 for x, y in zip(a[:WIDTH], b[:WIDTH])) / WIDTH
    size = max(a[WIDTH], b[WIDTH])
    if gap == 0:
        return 0.0
    return gap**0.5 / size if size else float("inf")
