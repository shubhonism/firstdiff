"""Loaded by Python at start-up inside the program being recorded.

It waits for the program to import torch and then switches the recorder on.
It must stay small and import nothing beyond the standard library, because it
may run under a different Python from the one firstdiff is installed in.
"""

import importlib.util
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))


def _run_hidden_sitecustomize():
    # Our directory comes first on the path, so a sitecustomize that the
    # environment already had would be skipped. Run it as Python would have.
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != _HERE]
    me = sys.modules.pop("sitecustomize", None)
    try:
        import sitecustomize  # noqa: F401
    except ImportError as error:
        if error.name != "sitecustomize":
            raise
        if me is not None:
            sys.modules["sitecustomize"] = me


class _TorchWatcher:
    """A meta path finder that starts the recorder once torch has loaded."""

    def find_spec(self, name, path=None, target=None):
        if name != "torch":
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec("torch")
        if spec is None or spec.loader is None:
            return spec
        load = spec.loader.exec_module

        def exec_module(module):
            load(module)
            _start_recorder()

        spec.loader.exec_module = exec_module
        return spec


def _start_recorder():
    path = os.path.join(os.path.dirname(_HERE), "recorder.py")
    spec = importlib.util.spec_from_file_location("_firstdiff_recorder", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["_firstdiff_recorder"] = module
    spec.loader.exec_module(module)
    module.start(os.environ["FIRSTDIFF_OUT"])


_run_hidden_sitecustomize()
if os.environ.get("FIRSTDIFF_OUT"):
    sys.meta_path.insert(0, _TorchWatcher())
