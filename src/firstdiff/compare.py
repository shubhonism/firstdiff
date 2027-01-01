"""Finding the first difference that matters between two recordings.

The steps:

1. Pair up the operations of the two runs, allowing for operations that only
   one of them performed.
2. Mark each operation as matching or not. An operation that only one run
   performed matches if the other run produced the same tensor some other way.
3. Follow the data. A mismatch matters only if it reaches something both runs
   have: a printed number, an updated weight, or a paired operation whose
   result also differs. This is what lets a harmless rewrite pass.
4. Explain the first mismatch that matters.
"""

from dataclasses import dataclass, field

WIDTH = 16  # numbers in a sketch, as in fingerprint.py, which needs torch and this does not
RESYNC = 6  # operations in a row that must agree after a gap
WINDOW = 2000  # how far to look for the place where the runs meet again
NEARBY = 60  # the same, for work done in another order
NOTICEABLE = 1e-3
UNMEASURABLE = 1e-17  # the bits differ by less than a sketch can show, as 0.0 and -0.0
DRIFT_LIMIT = 1e-2  # differences above this are no longer called rounding


@dataclass
class Result:
    same: bool
    pairs: int
    a: object
    b: object
    kind: str = ""  # see _classify; also "drift" and "length"
    index_a: int = None
    index_b: int = None
    difference: float = None
    details: dict = field(default_factory=dict)
    only_a: int = 0
    only_b: int = 0
    first_rounding: tuple = None  # (index_a, index_b, difference) below the limit
    first_noticeable: tuple = None
    drift: tuple = None  # where rounding alone went past the limit
    tolerance: float = 0.0


def relative_difference(a, b):
    """Estimate |x - y| / max(|x|, |y|) from two results of ``sketch``."""
    if a[-1] != b[-1] or float("inf") in (a[WIDTH], b[WIDTH]):
        return float("inf")
    gap = sum((x - y) ** 2 for x, y in zip(a[:WIDTH], b[:WIDTH])) / WIDTH
    size = max(a[WIDTH], b[WIDTH])
    if gap == 0:
        return 0.0
    return gap**0.5 / size if size else float("inf")


def _token(op):
    shapes = tuple(tuple(o[1]) for o in op.get("O", ()))
    return op["o"], shapes


def _exact(op):
    """The results of an operation, down to the last bit."""
    return [o[0] for o in op.get("O", ())], op.get("v")


def _result_key(op):
    return op["o"], tuple(o[0] for o in op.get("O", ())), str(op.get("v"))


def _equal_outputs(a, b):
    return _exact(a) == _exact(b)


def difference(a, b):
    """Largest relative difference between the results of two paired operations.

    0.0 when they are bit-for-bit equal. None when it can't be measured, such
    as for whole numbers that differ.
    """
    worst = 0.0
    for x, y in zip(a.get("O", ()), b.get("O", ())):
        if x[0] == y[0] and x[2] == y[2]:
            continue
        if x[3] is None or y[3] is None:
            return None
        worst = max(worst, relative_difference(x[3], y[3]), UNMEASURABLE)
    if "v" in a or "v" in b:
        x, y = _number(a.get("v")), _number(b.get("v"))
        if a.get("v") != b.get("v"):
            if x is None or y is None:
                return None
            size = max(abs(x), abs(y))
            worst = max(worst, abs(x - y) / size if size else 0.0)
    return worst


def _number(value):
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None  # whole numbers and booleans have no useful distance


def _runs(keys):
    """For each position, a number standing for the next RESYNC keys."""
    return [hash(tuple(keys[k : k + RESYNC])) for k in range(len(keys))]


def align(a, b):
    """Pair operations. Returns a list of (i, j); unpaired ones are left out."""
    left, right = [_token(op) for op in a], [_token(op) for op in b]
    left_runs, right_runs = _runs(left), _runs(right)
    left_exact = _runs([_result_key(op) for op in a])
    right_exact = _runs([_result_key(op) for op in b])
    pairs = []
    i = j = 0
    hopeless = 0  # mismatched values seen since a local repair last worked
    while i < len(a) and j < len(b):
        if left[i] == right[j]:
            if hopeless < 50 and _exact(a[i]) != _exact(b[j]):
                # Perhaps the same work in another order. Look nearby for a
                # stretch with identical results.
                shift = _resync(left_exact, right_exact, i, j, NEARBY)
                if shift:
                    stop_i, stop_j = i + shift[0], j + shift[1]
                    pairs += _pair_up(a, b, left, right, (i, stop_i), (j, stop_j))
                    i, j = stop_i, stop_j
                    hopeless = 0
                    continue
                hopeless += 1
            pairs.append((i, j))
            i += 1
            j += 1
            continue
        shift = _resync(left_runs, right_runs, i, j, WINDOW)
        if shift is None:
            break
        i += shift[0]
        j += shift[1]
    return pairs


def _pair_up(a, b, left, right, span_a, span_b):
    """Pair operations in a short stretch whose order may have changed."""
    free = list(range(*span_b))
    found = {}
    for same in (lambda i, j: _exact(a[i]) == _exact(b[j]), lambda i, j: True):
        for i in range(*span_a):
            if i in found:
                continue
            for j in free:
                if left[i] == right[j] and same(i, j):
                    found[i] = j
                    free.remove(j)
                    break
    return sorted(found.items())


def _resync(left, right, i, j, window):
    """The smallest skip on each side after which the two runs agree again."""
    soonest = {}
    for skip, key in enumerate(right[j : j + window]):
        soonest.setdefault(key, skip)
    best = None
    for skip, key in enumerate(left[i : i + window]):
        if best and skip >= best[0] + best[1]:
            break
        other = soonest.get(key)
        if other is not None and (best is None or skip + other < best[0] + best[1]):
            best = skip, other
    return best


def _moved(a, b, pairs):
    """Pair leftover operations that come from the same line of code.

    This catches a block of code that was moved as a whole.
    """
    paired_a, paired_b = {i for i, _ in pairs}, {j for _, j in pairs}

    def leftovers(trace, paired):
        found = {}
        for index, op in enumerate(trace.ops):
            stack = trace.stack(op)
            if index not in paired and stack and stack[0][3]:
                found.setdefault((_token(op), stack[0][3], "b" in op), []).append(index)
        return found

    left, right = leftovers(a, paired_a), leftovers(b, paired_b)
    return [
        pair
        for key in left.keys() & right.keys()
        if len(left[key]) == len(right[key])  # otherwise it was rewritten, not moved
        for pair in zip(left[key], right[key])
    ]


def _consumers(ops):
    users = [[] for _ in ops]
    for index, op in enumerate(ops):
        for source, *_ in op.get("i", ()):
            if source >= 0:
                users[source].append(index)
        for source, whole in op.get("w", ()):
            if not whole:
                users[source].append(index)
    return users


def _telling(output):
    """Whether finding the same output elsewhere means anything."""
    exact, shape, _, sketch, _ = output
    size = 1
    for n in shape:
        size *= n
    if exact is None or size < 8:
        return False
    return sketch is None or sketch[WIDTH] > 0


def _known_results(ops):
    return {o[0] for op in ops for o in op.get("O", ()) if _telling(o)}


def _matters(ops, matched, known_elsewhere):
    """For each operation: does a mismatch here reach a shared result?

    matched maps index -> True or False for paired operations.
    """
    users = _consumers(ops)
    bad = [False] * len(ops)
    for index in range(len(ops) - 1, -1, -1):
        ok = matched.get(index)
        if ok is None:
            outputs = ops[index].get("O", ())
            if any(o[0] in known_elsewhere for o in outputs if _telling(o)):
                continue
            bad[index] = any(bad[u] for u in users[index])
        elif not ops[index].get("O") and "v" not in ops[index]:
            # Nothing is known about the result, as for an exchange between
            # processes: look at what was done with it.
            bad[index] = any(bad[u] for u in users[index])
        elif not ok:
            followed = users[index]
            unused = not followed and ops[index]["o"] not in ("outside", "unseen")
            bad[index] = unused or any(bad[u] for u in followed)
    return bad


def compare(a, b, tolerance=0.0):
    """Compare two Trace objects and return a Result."""
    pairs = align(a.ops, b.ops)
    pairs = sorted(pairs + _moved(a, b, pairs))
    gaps = {i: difference(a.ops[i], b.ops[j]) for i, j in pairs}
    ok_a = {i: gaps[i] is not None and gaps[i] <= tolerance for i, _ in pairs}
    ok_b = {j: ok_a[i] for i, j in pairs}
    bad_a = _matters(a.ops, ok_a, _known_results(b.ops))
    bad_b = _matters(b.ops, ok_b, _known_results(a.ops))

    result = Result(
        same=True,
        pairs=len(pairs),
        a=a,
        b=b,
        only_a=len(a.ops) - len(pairs),
        only_b=len(b.ops) - len(pairs),
        tolerance=tolerance,
    )
    partner = dict(pairs)
    for i, j in pairs:
        gap = gaps[i]
        if result.first_rounding is None and gap and gap <= tolerance:
            result.first_rounding = i, j, gap
        if result.first_noticeable is None and bad_a[i]:
            if gap is None or gap > NOTICEABLE:
                result.first_noticeable = i, j, gap

    for i, j in _candidates(pairs, bad_a, bad_b):
        kind, details = _classify(result, pairs, partner, gaps, i, j)
        if tolerance and None not in (i, j) and partner.get(i) == j:
            if _is_drift(result, gaps, partner, i, kind, details):
                result.drift = result.drift or (i, j, gaps[i])
                if gaps[i] > DRIFT_LIMIT:
                    break
                continue
        elif tolerance and result.drift:
            if not _sudden(result, gaps, partner, i, j):
                continue
        result.same = False
        result.index_a, result.index_b = i, j
        result.kind, result.details = kind, details
        if i in partner and partner[i] == j:
            result.difference = gaps[i]
        return result

    if result.drift:
        result.same = False
        result.kind = "drift"
        result.index_a, result.index_b, result.difference = result.drift
        result.details["inputs"] = _input_gap(result, gaps, partner, result.index_a)
        return result
    end = _ended_early(a, b, pairs)
    if end is not None:
        result.same = False
        result.kind = "length"
        result.index_a, result.index_b = end
    return result


def _ended_early(a, b, pairs):
    """Did one run go on to change tensors after the other had finished?

    Extra reading at the end, such as more logging, does not count.
    """
    last_a, last_b = pairs[-1] if pairs else (-1, -1)

    def next_change(ops, last):
        for index in range(last + 1, len(ops)):
            if any(writer <= last for writer, _ in ops[index].get("w", ())):
                return index
        return None

    found = next_change(a.ops, last_a), next_change(b.ops, last_b)
    return None if found == (None, None) else found


def _candidates(pairs, bad_a, bad_b):
    """Operations whose mismatch matters, in the order the runs reached them.

    Yields (i, j) for a pair and (i, None) or (None, j) for an operation that
    only one run performed. Where both runs did something of their own between
    the same two pairs, the first of each are yielded together.
    """
    i = j = 0
    paired_a = {x for x, _ in pairs}
    paired_b = {y for _, y in pairs}
    for x, y in [*pairs, (len(bad_a), len(bad_b))]:
        own_a = [k for k in range(i, x) if k not in paired_a and bad_a[k]]
        own_b = [k for k in range(j, y) if k not in paired_b and bad_b[k]]
        if own_a or own_b:
            yield own_a[0] if own_a else None, own_b[0] if own_b else None
        i, j = max(i, x + 1), max(j, y + 1)
        if x < len(bad_a) and (bad_a[x] or bad_b[y]):
            yield x, y


def _input_gap(result, gaps, partner, i):
    """The largest known difference among the inputs of a pair."""
    a, b = result.a.ops[i], result.b.ops[partner[i]]
    sources = [x[0] for x in a.get("i", ())] + [x[0] for x in a.get("w", ())]
    others = [x[0] for x in b.get("i", ())] + [x[0] for x in b.get("w", ())]
    found = [0.0]
    for x, y in zip(sources, others):
        if x >= 0 and partner.get(x) == y and gaps[x] is not None:
            found.append(gaps[x])
        elif x >= 0 and y >= 0 and not _same_content(result, x, y):
            # Made in different ways by the two runs: compare what came out.
            gap = difference(result.a.ops[x], result.b.ops[y])
            found.append(gap if gap is not None else 1.0)
    return max(found)


def _is_drift(result, gaps, partner, i, kind, details):
    """Is this small mismatch only the growth of an earlier, smaller one?"""
    before = _input_gap(result, gaps, partner, i)
    gap = gaps[i]
    if gap is None or not 0 < before < DRIFT_LIMIT or gap > 1000 * before:
        return False
    if kind == "numerics":
        return True
    if kind == "arguments":
        return all(_close(x, y) for x, y in details["changed"].values())
    return False


def _close(x, y):
    """Two settings that differ only as much as drifting numbers would."""
    x, y = _number(x), _number(y)
    return x is not None and y is not None and abs(x - y) <= DRIFT_LIMIT * abs(x)


def _sudden(result, gaps, partner, i, j):
    """After drift has begun: does this one-sided operation make a clear jump?"""
    ops = result.a.ops if i is not None else result.b.ops
    index = i if i is not None else j
    mine = gaps if i is not None else {partner[k]: g for k, g in gaps.items()}
    for user in range(index + 1, min(len(ops), index + WINDOW)):
        if any(x[0] == index for x in ops[user].get("i", ())) and user in mine:
            if mine[user] is None or mine[user] > DRIFT_LIMIT:
                return True
    return False


def _classify(result, pairs, partner, gaps, i, j):
    """Return (kind, details). The kinds:

    extra        one run did something the other did not
    rearranged   one run copied a tensor into an order the other never has
    replaced     the two runs did different things at this point
    arguments    same operation, different settings
    random       random numbers drawn from a generator in another state
    outside      the values came from Python or NumPy and differ
    unseen       the values were made where the recorder can't see
    layout       same numbers, read in a different order
    wiring       the operation was given a different tensor
    precision    same input, different number format
    numerics     same input, different result
    """
    if i is None or j is None:
        trace, index = (result.b, j) if i is None else (result.a, i)
        # A plain copy can only bring in an arrangement the other run lacks.
        return ("rearranged" if trace.ops[index]["o"] == "clone" else "extra"), {}
    a, b = result.a.ops[i], result.b.ops[j]
    if partner.get(i) != j:
        if a["o"] == b["o"] == "clone" and a.get("i") and b.get("i"):
            # Two plain copies of one tensor can only differ in arrangement.
            x, y = a["i"][0], b["i"][0]
            if partner.get(x[0]) == y[0] and gaps[x[0]] == 0:
                views = x[2] or [a["l"], "copy"], y[2] or [b["l"], "copy"]
                return "layout", {"input": 0, "views": views, "layouts": (x[1], y[1])}
        return "replaced", {}
    if a["o"] == "unseen":
        return "unseen", {}
    if a["o"] == "outside":
        ha, hb = a.get("h", {}), b.get("h", {})
        return "outside", {"generators": [k for k in ha if k in hb and ha[k] != hb[k]]}
    args_a, args_b = a.get("a", {}), b.get("a", {})
    changed = {
        k: (args_a.get(k), args_b.get(k))
        for k in sorted({*args_a, *args_b})
        if args_a.get(k) != args_b.get(k)
    }
    random_a, random_b = a.get("r"), b.get("r")
    if random_a and random_b and random_a[0] != random_b[0] and not changed:
        return "random", {
            "seeds": (random_a[1], random_b[1]),
            "earlier": _extra_draw(result, pairs, i, j),
        }
    inputs_a, inputs_b = a.get("i", []), b.get("i", [])
    layout = None
    for n, (x, y) in enumerate(zip(inputs_a, inputs_b)):
        if x[0] < 0 or y[0] < 0:
            continue
        if partner.get(x[0]) == y[0]:
            if x[1] != y[1] and layout is None:
                layout = n
        elif not _same_content(result, x[0], y[0]):
            gap = difference(result.a.ops[x[0]], result.b.ops[y[0]])
            if gap is None or gap > max(result.tolerance, DRIFT_LIMIT):
                return "wiring", {"input": n, "sources": (x[0], y[0])}
    if changed:
        return "arguments", {"changed": changed}
    if layout is not None:
        x, y = inputs_a[layout], inputs_b[layout]
        return "layout", {"input": layout, "views": (x[2], y[2]), "layouts": (x[1], y[1])}
    if [o[2] for o in a.get("O", ())] != [o[2] for o in b.get("O", ())]:
        return "precision", {}
    return "numerics", {}


def _same_content(result, i, j):
    a, b = result.a.ops[i].get("O", ()), result.b.ops[j].get("O", ())
    return bool(a) and bool(b) and a[0][0] is not None and a[0][0] == b[0][0]


def _extra_draw(result, pairs, before_a, before_b):
    """The first random draw that only one run made, ahead of a pair."""
    paired_a = {i for i, _ in pairs}
    paired_b = {j for _, j in pairs}
    for k, op in enumerate(result.a.ops[:before_a]):
        if "r" in op and k not in paired_a:
            return "a", k
    for k, op in enumerate(result.b.ops[:before_b]):
        if "r" in op and k not in paired_b:
            return "b", k
    return None
