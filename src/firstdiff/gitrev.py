"""Running an older version of a project next to the current one."""

import os
import subprocess
import sys
import tarfile
from dataclasses import dataclass


class GitError(Exception):
    pass


@dataclass
class OldVersion:
    root: str  # where the old files are
    cwd: str  # the folder in it that matches the current one
    python_path: list
    original: str  # the real project


def _git(*args, cwd=None):
    done = subprocess.run(["git", *args], cwd=cwd, capture_output=True)
    if done.returncode:
        message = done.stderr.decode(errors="replace").strip()
        raise GitError(message or "git failed")
    return done.stdout


def checkout(revision, target):
    """Write the files of a commit to target.

    The repository itself is not touched. Files that git does not track, such
    as data, are linked so that the old version finds them too.
    """
    original = _git("rev-parse", "--show-toplevel").decode().strip()
    commit = _git("rev-parse", "--verify", "--end-of-options", revision + "^{commit}")
    os.mkdir(target)
    archive = target + ".tar"
    _git("archive", "--format=tar", "-o", archive, commit.decode().strip(), cwd=original)
    with tarfile.open(archive) as files:
        files.extractall(target, filter="data")
    os.remove(archive)
    untracked = _git(
        "ls-files", "--others", "--directory", "--no-empty-directory", "-z", cwd=original
    )
    for name in filter(None, untracked.decode().split("\0")):
        name = name.rstrip("/")
        link = os.path.join(target, name)
        if os.path.basename(name) == "__pycache__" or os.path.lexists(link):
            continue
        os.makedirs(os.path.dirname(link), exist_ok=True)
        os.symlink(os.path.join(original, name), link)
    inside = os.path.relpath(os.getcwd(), original)
    cwd = os.path.normpath(os.path.join(target, inside))
    if not os.path.isdir(cwd):
        raise GitError(f"the folder {inside} does not exist in {revision}")
    paths = [p for p in (os.path.join(target, "src"), target) if os.path.isdir(p)]
    return OldVersion(target, cwd, paths, original)


def warn_if_mixed(old, folder):
    """Say so if the old run used Python files from the current version."""
    from firstdiff import trace

    tracked = set(_git("ls-files", "-z", cwd=old.original).decode().split("\0"))
    for recorded in trace.read_folder(folder):
        for stack in recorded.locs.values():
            for file, *_ in stack:
                path = os.path.normpath(os.path.join(old.cwd, file))
                inside = os.path.relpath(path, old.original)
                if inside in tracked:
                    print(
                        f"firstdiff: the old version ran your current {inside}, "
                        "probably because the project is installed in editable mode. "
                        "The comparison may miss changes.",
                        file=sys.stderr,
                    )
                    return
