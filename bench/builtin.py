"""The same comparison with what PyTorch ships: DebugMode and its checker.

Prints the first mismatch it reports, or the error it stops with. DebugMode
hashes with a norm by default; hash_tensor is stricter and is used here.
"""

import contextlib
import io
import runpy
import sys
import warnings

from torch.utils._debug_mode import DebugMode


def record(path, output):
    mode = DebugMode(record_stack_trace=True)
    with (
        contextlib.redirect_stdout(io.StringIO()),
        mode,
        mode.log_tensor_hashes(hash_fn="hash_tensor"),
    ):
        runpy.run_path(path, run_name="__main__")
    DebugMode.save_logs(mode.logs, output)


def check(first, second):
    try:
        found = DebugMode.check_hash_mismatches(
            DebugMode.load_logs(first), DebugMode.load_logs(second)
        )
    except Exception as error:
        return f"stopped: {type(error).__name__}: {error}"
    return f"mismatch: {found[0]['call']}" if found else "no mismatch"


warnings.simplefilter("ignore")
if sys.argv[1] == "record":
    record(*sys.argv[2:])
else:
    print(check(*sys.argv[2:]))
