"""Command line."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile

from firstdiff import __version__, compare, gitrev, report, trace

USAGE = """
firstdiff [options] python train.py ...                   run it twice and compare
firstdiff [options] python old.py --vs python new.py      compare two commands
firstdiff --git REV [options] python train.py             compare REV with your files
firstdiff record FOLDER python train.py                   keep a recording
firstdiff compare FOLDER FOLDER                           compare two recordings
"""

BOOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_boot")


class Problem(Exception):
    """Something to tell the user without a traceback."""


def _parser():
    parser = argparse.ArgumentParser(
        prog="firstdiff",
        usage=USAGE,
        description="Find the first operation where two PyTorch runs stop matching.",
        epilog="Exit status: 0 the runs match, 1 they differ, 2 something went wrong.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument(
        "--tol",
        type=float,
        metavar="X",
        help="ignore relative differences up to X (default: 0 for one command, "
        "1e-5 when comparing two commands or versions)",
    )
    parser.add_argument(
        "--ops",
        type=int,
        default=0,
        metavar="N",
        help="stop each run after N operations; use it for long training runs",
    )
    parser.add_argument("--git", metavar="REV", help="compare this commit with your files")
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    parser.add_argument(
        "--show-output", action="store_true", help="let the programs print as usual"
    )
    parser.add_argument("command", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
    return parser


def environment(folder, ops=0):
    env = dict(os.environ)
    env["FIRSTDIFF_OUT"] = os.path.abspath(folder)
    env["FIRSTDIFF_MAX_OPS"] = str(ops)
    rest = env.get("PYTHONPATH")
    env["PYTHONPATH"] = BOOT + (os.pathsep + rest if rest else "")
    return env


def run(command, folder, *, ops=0, show=False, cwd=None, extra_path=()):
    """Run a command with the recorder switched on. Returns its exit status."""
    env = environment(folder, ops)
    if extra_path:
        env["PYTHONPATH"] = os.pathsep.join([env["PYTHONPATH"], *extra_path])
    # The programs' own output goes to stderr so that stdout holds the result.
    sink = sys.stderr if show else subprocess.PIPE
    try:
        done = subprocess.run(
            command, env=env, cwd=cwd, stdout=sink, stderr=subprocess.STDOUT
        )
    except OSError as error:
        raise Problem(f"cannot run {command[0]}: {error.strerror}") from None
    if done.returncode and not show:
        tail = done.stdout.decode(errors="replace").splitlines()[-15:]
        print(
            f"firstdiff: this program ended with status {done.returncode}:", file=sys.stderr
        )
        print("\n".join("  " + line for line in tail), file=sys.stderr)
    return done.returncode


def load(folder):
    if not os.path.isdir(folder):
        raise Problem(f"no such folder: {folder}")
    traces = trace.read_folder(folder)
    if not traces:
        raise Problem(
            "no PyTorch operations were recorded. The program must import torch in a "
            "Python that reads PYTHONPATH (not python -I or -E)."
        )
    return traces


def _identity(item, seen):
    key = item.meta.get("rank"), item.meta.get("process")
    seen[key] = seen.get(key, 0) + 1
    return (*key, seen[key])


def compare_folders(folder_a, folder_b, tolerance):
    """Compare process by process and return the results, the first split first."""
    seen_a, seen_b = {}, {}
    left = {_identity(t, seen_a): t for t in load(folder_a)}
    right = {_identity(t, seen_b): t for t in load(folder_b)}
    shared = [key for key in left if key in right]
    if not shared or len(left) != len(right):
        print(
            f"firstdiff: {len(left)} processes used PyTorch in run A and "
            f"{len(right)} in run B; comparing the {len(shared)} that pair up",
            file=sys.stderr,
        )
    if not shared:
        raise Problem("no processes to compare")
    results = [(key, compare.compare(left[key], right[key], tolerance)) for key in shared]

    def place(item):
        found = item[1]
        places = [n for n in (found.index_a, found.index_b) if n is not None]
        return found.same, min(places, default=0)

    return sorted(results, key=place)


def show(results, as_json, note=None):
    key, first = results[0]
    if as_json:
        print(report.as_json(first))
    else:
        if len(results) > 1:
            differing = sum(not r.same for _, r in results)
            print(f"{len(results)} processes compared, {differing} differ.", end="")
            print(f" The earliest split is in rank {key[0]}, {key[1]}." * (differing > 0))
        color = sys.stdout.isatty() and "NO_COLOR" not in os.environ
        print(report.text(first, color or "FORCE_COLOR" in os.environ))
        if note and not first.same:
            print(f"\n  {note}")
        if first.a.errors or first.b.errors:
            print(
                f"  {first.a.errors + first.b.errors} operations could not be recorded, so "
                "the answer may be incomplete. Please open an issue."
            )
        if not (first.a.complete and first.b.complete):
            print("  A program was stopped early, so its recording may be cut short.")
    return 0 if first.same else 1


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    command = args.command
    if command[:1] == ["--"]:
        command = command[1:]
    if not command:
        parser.print_usage(sys.stderr)
        return 2
    try:
        if command[0] == "record":
            return _record(args, command[1:])
        if command[0] == "compare":
            return _compare(args, command[1:])
        return _run_both(args, command)
    except (Problem, trace.TraceError, gitrev.GitError) as error:
        print(f"firstdiff: {error}", file=sys.stderr)
        return 2


def _record(args, rest):
    if len(rest) < 2:
        raise Problem("usage: firstdiff record FOLDER python train.py")
    folder, *command = rest
    if os.path.isdir(folder) and os.listdir(folder):
        raise Problem(f"{folder} is not empty")
    os.makedirs(folder, exist_ok=True)
    run(command, folder, ops=args.ops, show=True)
    count = sum(len(t.ops) for t in load(folder))
    print(f"firstdiff: recorded {count:,} operations in {folder}", file=sys.stderr)
    return 0


def _compare(args, rest):
    if len(rest) != 2:
        raise Problem("usage: firstdiff compare FOLDER FOLDER")
    tolerance = 1e-5 if args.tol is None else args.tol
    return show(compare_folders(*rest, tolerance), args.json)


def _run_both(args, command):
    if "--vs" in command:
        split = command.index("--vs")
        first, second = command[:split], command[split + 1 :]
        if not first or not second:
            raise Problem("--vs needs a command on each side")
    else:
        first = second = command
    if args.git and first is not second:
        raise Problem("use either --git or --vs, not both")
    tolerance = args.tol
    if tolerance is None:
        tolerance = 0.0 if first == second and not args.git else 1e-5
    work = tempfile.mkdtemp(prefix="firstdiff-")
    try:
        folders = [os.path.join(work, side) for side in "ab"]
        for folder in folders:
            os.mkdir(folder)
        options = {"ops": args.ops, "show": args.show_output}
        if args.git:
            old = gitrev.checkout(args.git, os.path.join(work, "old"))
            run(first, folders[0], cwd=old.cwd, extra_path=old.python_path, **options)
            run(second, folders[1], **options)
            gitrev.warn_if_mixed(old, folders[0])
        else:
            run(first, folders[0], **options)
            run(second, folders[1], **options)
        note = f"Run A is {args.git}, run B is your files." if args.git else None
        return show(compare_folders(*folders, tolerance), args.json, note)
    finally:
        shutil.rmtree(work, ignore_errors=True)
