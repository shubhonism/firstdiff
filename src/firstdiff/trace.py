"""Reading recorded runs back."""

import json
import os
from dataclasses import dataclass, field


class TraceError(Exception):
    pass


@dataclass
class Trace:
    meta: dict
    ops: list = field(default_factory=list)
    locs: dict = field(default_factory=dict)
    complete: bool = False
    errors: int = 0  # operations the recorder failed to describe
    path: str = ""

    def stack(self, op):
        return self.locs.get(op["l"], [])


def read(path):
    trace = None
    with open(path, encoding="utf-8") as lines:
        for line in lines:
            try:
                kind, *rest = json.loads(line)
            except ValueError:
                break  # the program was killed while writing this line
            if kind == "meta":
                trace = Trace(rest[0], path=path)
                if rest[0].get("format") != 1:
                    raise TraceError(f"{path}: made by another version of firstdiff")
            elif trace is None:
                raise TraceError(f"{path}: not a firstdiff recording")
            elif kind == "loc":
                trace.locs[rest[0]] = rest[1]
            elif kind == "op":
                trace.ops.append(rest[0])
            elif kind == "end":
                trace.complete = True
                trace.errors = rest[0].get("errors", 0)
    if trace is None:
        raise TraceError(f"{path}: empty recording")
    return trace


def read_folder(folder):
    """All recordings in a folder, in the order the processes started."""
    names = sorted(n for n in os.listdir(folder) if n.endswith(".trace"))
    return [read(os.path.join(folder, n)) for n in names]
