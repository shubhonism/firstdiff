"""Run every case and count how often firstdiff points at the right line.

python bench/run.py               all cases
python bench/run.py mask          only cases whose name contains "mask"
python bench/run.py --heldout     the second set of cases, on another program
python bench/run.py --strict      exit status 1 if any answer is wrong
python bench/run.py --builtin     also try PyTorch's DebugMode; writes results.json
"""

import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

if "--heldout" in sys.argv:
    from heldout import BUGS, HARMLESS, RANDOM
else:
    from cases import BUGS, HARMLESS, RANDOM

HERE = os.path.dirname(os.path.abspath(__file__))
HELDOUT = "--heldout" in sys.argv
BASE_FILE = os.path.join(HERE, "heldout_base.py" if HELDOUT else "base.py")
with open(BASE_FILE, encoding="utf-8") as file:
    BASE = file.read()
WITH_BUILTIN = "--builtin" in sys.argv
ENV = {**os.environ, "OMP_NUM_THREADS": "1"}


def write(folder, name, old=None, new=None):
    text = BASE
    if old is not None:
        assert text.count(old) >= 1, f"case does not apply: {old!r}"
        text = text.replace(old, new, 1)
    path = os.path.join(folder, name)
    with open(path, "w", encoding="utf-8") as file:
        file.write(text)
    return path


def firstdiff(*command):
    done = subprocess.run(
        [sys.executable, "-m", "firstdiff", "--json", *command],
        capture_output=True,
        text=True,
        env=ENV,
    )
    if done.returncode == 2 or not done.stdout:
        raise RuntimeError(done.stderr)
    return json.loads(done.stdout)


def builtin(folder, first, second):
    """PyTorch's own DebugMode on the same pair, also in separate processes."""
    script = [sys.executable, os.path.join(HERE, "builtin.py")]
    logs = [os.path.join(folder, name) for name in ("a.json", "b.json")]
    for path, log in zip((first, second), logs):
        subprocess.run([*script, "record", path, log], capture_output=True, env=ENV)
    done = subprocess.run(
        [*script, "check", *logs], capture_output=True, text=True, env=ENV
    )
    return done.stdout.strip() or "error: " + done.stderr.strip().splitlines()[-1]


def lines_of(found):
    return [
        side["stack"][0]["source"]
        for side in (found["a"], found["b"])
        if side and side["stack"]
    ]


def one(case):
    group, name, old, new, blame = case
    with tempfile.TemporaryDirectory() as folder:
        py = sys.executable
        after = write(folder, "after.py", old, new)
        if group == "random":
            found = firstdiff(py, after)
            other = builtin(folder, after, after) if WITH_BUILTIN else None
        else:
            before = write(folder, "before.py")
            found = firstdiff(py, before, "--vs", py, after)
            other = builtin(folder, before, after) if WITH_BUILTIN else None
    if group == "harmless":
        right = found["same"] or found["kind"] == "drift"
    else:
        blame = [blame] if isinstance(blame, str) else blame
        lines = lines_of(found)
        right = not found["same"] and any(b in line for b in blame for line in lines)
    return {
        "group": group, "name": name, "right": right, "kind": found["kind"],
        "lines": lines_of(found), "builtin": other,
    }  # fmt: skip


def safely(case):
    try:
        return one(case)
    except Exception as error:
        last = str(error).strip().splitlines()[-1]
        return {"group": case[0], "name": case[1], "right": False, "kind": "crash",
                "lines": [last], "builtin": None}  # fmt: skip


def main():
    words = [a for a in sys.argv[1:] if not a.startswith("--")]
    wanted = words[0] if words else ""
    cases = [("bug", *c) for c in BUGS]
    cases += [("harmless", *c, None) for c in HARMLESS]
    cases += [("random", *c) for c in RANDOM]
    cases = [c for c in cases if wanted in c[1]]
    with ThreadPoolExecutor(os.cpu_count() or 2) as pool:
        results = list(pool.map(safely, cases))
    for r in results:
        mark = "ok  " if r["right"] else "MISS"
        line = r["lines"][-1] if r["lines"] else ""
        print(
            f"{mark} {r['group']:<8} {r['name']:<36} {r['kind'] or 'same':<10} {line[:80]}"
        )
    for group in ("bug", "harmless", "random"):
        rows = [r for r in results if r["group"] == group]
        if rows:
            print(f"{group}: {sum(r['right'] for r in rows)} of {len(rows)}")
    if WITH_BUILTIN:
        for group in ("bug", "harmless", "random"):
            said = [r["builtin"].split(":")[0] for r in results if r["group"] == group]
            counts = ", ".join(f"{said.count(w)} {w}" for w in sorted(set(said)))
            print(f"DebugMode on {group}: {counts}")
        with open(
            os.path.join(HERE, "heldout-results.json" if HELDOUT else "results.json"),
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(results, file, indent=1)
            file.write("\n")

    if "--strict" in sys.argv and not all(r["right"] for r in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
