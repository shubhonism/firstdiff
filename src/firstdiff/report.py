"""Turning a comparison into something to read."""

import json
import os

NAMES = {
    "_local_scalar_dense": "item",
    "outside": "data entering PyTorch",
    "unseen": "first use of a tensor",
}


class Paint:
    def __init__(self, on):
        self.on = on

    def __call__(self, code, text):
        return f"\x1b[{code}m{text}\x1b[0m" if self.on else text

    def bold(self, text):
        return self("1", text)

    def dim(self, text):
        return self("2", text)

    def red(self, text):
        return self("31", text)

    def green(self, text):
        return self("32", text)

    def yellow(self, text):
        return self("33", text)


def op_name(op):
    name = op["o"].split(".")[0]
    return NAMES.get(name, name)


def size_text(difference):
    if difference is None:
        return "the results are not equal"
    if difference == float("inf"):
        return "one result has NaN or infinity where the other does not"
    if difference < 1e-5:
        return f"{difference:.0e} of the result's size, which is rounding level"
    return f"about {difference:.2g} of the result's size"


def _count(n, word):
    return f"{n:,} {word}" + ("" if n == 1 else "s")


def _frame(trace, op):
    stack = trace.stack(op)
    return stack[0] if stack else ["(no Python code)", 0, "", ""]


def _user_frame(trace, op):
    """The innermost frame that is not in an installed package, if any."""
    for frame in trace.stack(op):
        if "site-packages" not in frame[0] and "dist-packages" not in frame[0]:
            return frame
    return None


def _spot(paint, trace, index, label):
    op = trace.ops[index]
    file, line, function, text = _frame(trace, op)
    where = f"{_short(file)}:{line}"
    notes = []
    if function and function != "<module>":
        notes.append(f"in {function}")
    if op.get("m"):
        notes.append(f"layer {op['m']}")
    if op.get("b"):
        notes.append("backward pass of this line")
    notes.append(f"operation {index + 1:,}: {op_name(op)}")
    lines = [f"  {label}{paint.bold(where)}  {paint.dim(', '.join(notes))}"]
    if text:
        lines.append(f"  {paint.yellow('>')} {text}")
    user = _user_frame(trace, op)
    if user and user[:2] != [file, line]:
        lines.append(paint.dim(f"    called from {user[0]}:{user[1]}  {user[3]}"))
    return lines


def _short(path):
    for marker in ("site-packages", "dist-packages"):
        if marker in path:
            return path.split(marker, 1)[1].lstrip(os.sep)
    return path


def _values(op):
    outputs = op.get("O") or []
    if "v" in op:
        return str(op["v"])
    if outputs and outputs[0][4] is not None:
        return ", ".join(f"{v:.9g}" for v in outputs[0][4])
    return None


def explain(result):
    """Plain sentences for the kind of difference that was found."""
    a = result.a.ops[result.index_a] if result.index_a is not None else None
    b = result.b.ops[result.index_b] if result.index_b is not None else None
    details = result.details
    kind = result.kind
    if kind == "numerics":
        lines = ["Both runs gave this operation the same input and got different results."]
        if "r" in a:
            lines = [
                "The random number generator was in the same state, but this operation "
                "turned it into different numbers."
            ]
        meta_a, meta_b = result.a.meta, result.b.meta
        changed = [
            f"{label} {meta_a.get(key)} and {meta_b.get(key)}"
            for key, label in (
                ("torch", "PyTorch"),
                ("machine", "processor type"),
                ("threads", "thread count"),
                ("cuda", "CUDA"),
            )
            if meta_a.get(key) != meta_b.get(key)
        ]
        if changed:
            lines.append("The runs also differ in: " + "; ".join(changed) + ".")
        else:
            lines.append(
                "The operation itself is not repeatable here. See "
                "torch.use_deterministic_algorithms."
            )
        return lines
    if kind == "random":
        seed_a, seed_b = details["seeds"]
        lines = ["The random number generator was in a different state."]
        if seed_a != seed_b:
            lines.append(f"Its seed was {seed_a} in run A and {seed_b} in run B.")
        elif details.get("earlier"):
            side, index = details["earlier"]
            trace = result.a if side == "a" else result.b
            file, line, _, text = _frame(trace, trace.ops[index])
            lines.append(
                f"The seed was the same, but run {side.upper()} drew extra random "
                f"numbers at {_short(file)}:{line}"
            )
            if text:
                lines.append(f"> {text}")
        else:
            lines.append("The seed was the same, so the state was changed elsewhere.")
        return lines
    if kind == "unseen":
        return [
            "This tensor was already different, and it was made where firstdiff cannot "
            "see:",
            "in compiled code, another process, another thread or a C extension.",
        ]
    if kind == "outside":
        lines = ["These values came from outside PyTorch and were already different."]
        names = {"python": "Python's random module", "numpy": "NumPy's random generator"}
        if details["generators"]:
            which = " and ".join(names[g] for g in details["generators"])
            lines.append(
                f"Not in the same state in both runs: {which}. If these values "
                "depend on it, seed it."
            )
        elif a.get("h"):
            lines.append(
                "Python's and NumPy's global random generators were in the same "
                "state, so look at file order, set order, time, or a generator of "
                "your own."
            )
        return lines
    if kind == "arguments":
        lines = ["Same input, different settings:"]
        for name, (x, y) in details["changed"].items():
            lines.append(f"  {name}: {_show(x)} in run A, {_show(y)} in run B")
        return lines
    if kind == "layout":
        lines = ["The same numbers were read in a different order or shape."]
        for side, trace, view in zip(
            "AB", (result.a, result.b), details.get("views", (None, None))
        ):
            if view:
                stack = trace.locs.get(view[0]) or [["?", 0, "", ""]]
                file, line, _, text = stack[0]
                lines.append(f"  run {side}: {view[1]} at {_short(file)}:{line}  {text}")
        return lines
    if kind == "wiring":
        lines = [f"Input {details['input'] + 1} is a different tensor in each run."]
        for side, trace, source in zip("AB", (result.a, result.b), details["sources"]):
            op = trace.ops[source]
            file, line, _, text = _frame(trace, op)
            lines.append(
                f"  run {side}: result of {op_name(op)} at {_short(file)}:{line}  {text}"
            )
        return lines
    if kind == "precision":
        return [
            "Same input, different number format: "
            f"{a['O'][0][2]} in run A, {b['O'][0][2]} in run B."
        ]
    if kind == "replaced":
        return ["The two runs do different things here, and the results differ."]
    if kind == "rearranged":
        side, other = ("B", "A") if a is None else ("A", "B")
        return [
            f"Run {side} copies a tensor here and changes the order or shape of its "
            "numbers.",
            f"Run {other} never has them in that order, and the result is different.",
        ]
    if kind == "extra":
        side = "B" if a is None else "A"
        other = "A" if a is None else "B"
        lines = [f"Run {side} does this and run {other} does not. It changes the result."]
        if (b or a).get("b"):
            lines.append(
                "It is part of working out gradients: check which tensors need them."
            )
        return lines
    if kind == "drift":
        before = details["inputs"]
        return [
            "No single operation is to blame. Small rounding differences grew: "
            f"{before:.0e} going in, {result.difference:.0e} coming out.",
            "That is normal when the same maths is done in another way. To check "
            "further, allow more with --tol 1e-3.",
        ]
    if kind == "length":
        if a is not None and b is not None:
            return ["The runs match up to here and then do different things."]
        side, other = ("A", "B") if b is None else ("B", "A")
        ended = result.b if b is None else result.a
        lines = [f"The runs match until run {other} stops. Run {side} goes on with this."]
        if ended.ops:
            file, line, _, text = _frame(ended, ended.ops[-1])
            lines.append(f"Run {other} got as far as {_short(file)}:{line}  {text}")
        return lines
    return []


def _show(value):
    return "not given" if value is None else str(value)


def text(result, color=False):
    paint = Paint(color)
    out = []
    total = max(len(result.a.ops), len(result.b.ops))
    if result.same:
        rounding = result.first_rounding
        if rounding is None:
            words = "The runs match bit for bit"
        else:
            words = f"The runs match to within {result.tolerance:g}"
        compared = _count(result.pairs, "shared operation")
        out.append(paint.green(f"{words}: {compared}."))
        if result.only_a or result.only_b:
            out.append(
                f"  {result.only_a:,} operations only in run A and {result.only_b:,} "
                "only in run B made no difference to a shared result."
            )
        if rounding:
            out.append(_rounding_line(result))
        return "\n".join(out)

    at = result.index_a if result.index_a is not None else result.index_b
    if result.kind == "drift":
        out.append(paint.yellow("The runs drift apart through rounding."))
    else:
        out.append(paint.red(f"The runs split at operation {at + 1:,} of {total:,}."))
    out.append("")
    both = result.index_a is not None and result.index_b is not None
    if both:
        spot_a = _spot(paint, result.a, result.index_a, "")
        spot_b = _spot(paint, result.b, result.index_b, "")
        if spot_a == spot_b:
            out += spot_a
        else:
            out += _spot(paint, result.a, result.index_a, "run A  ")
            out += _spot(paint, result.b, result.index_b, "run B  ")
    elif result.index_a is not None:
        out += _spot(paint, result.a, result.index_a, "run A  ")
    else:
        out += _spot(paint, result.b, result.index_b, "run B  ")
    out.append("")
    out += ["  " + line for line in explain(result)]
    if both and result.kind not in ("replaced", "length", "drift"):
        out.append(f"  Size of the difference: {size_text(result.difference)}.")
        x = _values(result.a.ops[result.index_a])
        y = _values(result.b.ops[result.index_b])
        if x is not None and y is not None and x != y and len(x) + len(y) < 120:
            out.append(f"  Values: {x} in run A, {y} in run B.")
    rounding = result.first_rounding
    if rounding and result.index_a is not None and rounding[0] < result.index_a:
        out += ["", _rounding_line(result)]
    later = result.first_noticeable
    small = result.difference is not None and result.difference < 1e-3
    if later and small and later[0] != result.index_a:
        file, line, _, _ = _frame(result.a, result.a.ops[later[0]])
        out += [
            "",
            f"  It grows past 0.1% at operation {later[0] + 1:,} ({_short(file)}:{line}).",
        ]
    return "\n".join(out)


def _rounding_line(result):
    index, _, gap = result.first_rounding
    file, line, _, _ = _frame(result.a, result.a.ops[index])
    return (
        f"  Rounding differences start at operation {index + 1:,} "
        f"({_short(file)}:{line}), {gap:.0e}."
    )


def as_json(result):
    def spot(trace, index):
        if index is None:
            return None
        op = trace.ops[index]
        return {
            "operation": index + 1,
            "name": op_name(op),
            "layer": op.get("m"),
            "backward": bool(op.get("b")),
            "stack": [
                dict(zip(("file", "line", "function", "source"), frame))
                for frame in trace.stack(op)
            ],
        }

    gap = result.difference
    return json.dumps(
        {
            "same": result.same,
            "kind": result.kind or None,
            "explanation": explain(result) if not result.same else [],
            "relative_difference": gap if gap != float("inf") else "inf",
            "tolerance": result.tolerance,
            "rank": result.a.meta.get("rank"),
            "a": spot(result.a, result.index_a),
            "b": spot(result.b, result.index_b),
            "operations": {
                "a": len(result.a.ops),
                "b": len(result.b.ops),
                "shared": result.pairs,
            },
        },
        indent=2,
    )
