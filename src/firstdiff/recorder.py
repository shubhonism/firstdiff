"""Writes down every tensor operation a program performs.

This file runs inside the program being recorded, next to whichever version of
PyTorch that program uses. It imports only the standard library and torch.

Trace format: one JSON list per line.
  ["meta", {...}]                     first line
  ["loc", id, [[file, line, function, source], ...]]
  ["op", {...}]                       keys described in Recorder.record
  ["end", {...}]
"""

import atexit
import hashlib
import importlib.util
import json
import linecache
import os
import platform
import sys
import time

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

_HERE = os.path.dirname(os.path.abspath(__file__))
_TORCH = os.path.dirname(os.path.abspath(torch.__file__)) + os.sep


def _load_fingerprint():
    spec = importlib.util.spec_from_file_location(
        "_firstdiff_fingerprint", os.path.join(_HERE, "fingerprint.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fp = _load_fingerprint()

# Operations that return memory nobody has written to yet.
_UNINITIALISED = {
    "empty", "empty_like", "new_empty", "empty_strided", "new_empty_strided",
}  # fmt: skip
# Operations that change what a tensor points at, not the numbers in it.
_REPOINT = {"set_", "resize_", "resize_as_"}
# In-place operations that ignore what was in the tensor before.
_OVERWRITE = {
    "copy_", "fill_", "zero_", "normal_", "uniform_", "bernoulli_", "random_",
    "exponential_", "geometric_", "cauchy_", "log_normal_", "eye_", "set_",
    "_foreach_copy_", "_foreach_zero_",
}  # fmt: skip
# Operations that update some inputs without saying so in their schema.
_HIDDEN_WRITES = {
    name: {"running_mean", "running_var"}
    for name in ("native_batch_norm", "cudnn_batch_norm", "miopen_batch_norm")
}
_SKIP_NAMESPACES = {"profiler", "prim"}
_SKIP_ARGUMENTS = {
    "device", "generator", "memory_format", "non_blocking", "pin_memory", "layout",
}  # fmt: skip
_NOBODY = -1
SMALL = 4  # tensors up to this size have their values written out


class _OpInfo:
    """What the schema of an operation says, worked out once per operation."""

    def __init__(self, func):
        schema = func._schema
        self.namespace, _, name = schema.name.partition("::")
        self.name = name
        self.full = name + ("." + schema.overload_name if schema.overload_name else "")
        self.arguments = [a.name for a in schema.arguments]
        self.writes = {
            a.name for a in schema.arguments if a.alias_info and a.alias_info.is_write
        }
        self.hidden = _HIDDEN_WRITES.get(name, set())
        self.outs = {a.name for a in schema.arguments if a.is_out}
        aliased = any(r.alias_info is not None for r in schema.returns)
        self.is_view = aliased and not self.writes
        self.random = torch.Tag.nondeterministic_seeded in func.tags
        self.skip = self.namespace in _SKIP_NAMESPACES
        self.collective = self.namespace == "c10d"
        self.overwrites = name in _OVERWRITE


class _Memory:
    """What is known about one block of tensor memory."""

    __slots__ = ("weak", "writer", "unwritten", "shared", "origin", "views")

    def __init__(self, weak, writer, unwritten=0, shared=False):
        self.weak = weak  # keeps the address from being reused
        self.writer = writer  # index of the last operation that wrote here
        self.unwritten = unwritten  # bytes nobody has written yet
        self.shared = shared  # may change without PyTorch noticing
        self.origin = None  # for shared memory: how it was first seen
        self.views = {}  # layout -> (location, operation) that produced it


class Recorder(TorchDispatchMode):
    def __init__(self, folder):
        super().__init__()
        self.folder = folder
        self.limit = int(os.environ.get("FIRSTDIFF_MAX_OPS", "0"))
        self.infos = {}
        self.locs = {}
        self.cwd = os.getcwd()
        self.names = {}
        self.forward_locs = {}
        self._reset()

    def _reset(self):
        self.pid = os.getpid()
        self.count = 0
        self.file = None
        self.pending = []
        self.pending_values = []
        self.memory = {}
        self.sweep_at = 4096
        self.errors = 0
        self.closed = False
        self.rank = None
        self.locs_written = 0
        self.started = time.time()

    # torch.compile should compile as usual instead of falling back to eager.
    @classmethod
    def ignore_compile_internals(cls):
        return True

    # ---- the hook ------------------------------------------------------

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        info = self.infos.get(func)
        if info is None:
            info = self.infos[func] = _OpInfo(func)
        if info.skip or self.closed or self._in_loader_worker():
            return func(*args, **kwargs)
        before = None
        try:
            before = self.before(info, args, kwargs)
        except Exception:
            self.errors += 1
        result = func(*args, **kwargs)
        if before is not None:
            try:
                self.after(info, before, result)
            except Exception:
                self.errors += 1
                if os.environ.get("FIRSTDIFF_DEBUG"):
                    raise
            if self.limit and self.count >= self.limit:
                self.stop_program()
        return result

    def _in_loader_worker(self):
        if torch.utils.data.get_worker_info() is not None:
            self.closed = True  # what workers make is seen when it is used
            self.file = None
            return True
        if os.getpid() == self.pid:
            return False
        # A forked training process: give it a trace of its own.
        self._reset()
        return False

    def before(self, info, args, kwargs):
        named = dict(zip(info.arguments, args))
        named.update(kwargs)
        where = self.location()
        if info.collective and self.rank is None:
            self.rank = _rank()
        if info.name == "lift_fresh":
            return where, *[None] * 6
        inputs, written, hidden, plain = [], [], [], {}
        for name, value in named.items():
            leaves = value if isinstance(value, (list, tuple)) else (value,)
            tensors = [t for t in leaves if isinstance(t, torch.Tensor)]
            if not tensors:
                if name not in _SKIP_ARGUMENTS:
                    plain[name] = _plain(value)
                continue
            if name in info.writes:
                written.extend(tensors)
            elif name in info.hidden and named.get("training", True):
                hidden.extend(tensors)
            if name in info.outs or (name in info.writes and info.overwrites):
                continue
            for t in tensors:
                inputs.append(self.source(t, where))
        random = self.random_state(named, kwargs) if info.random else None
        # A write to part of a tensor keeps the rest of what was there.
        kept = []
        for t in written + hidden:
            entry = self.lookup(t)
            if entry and entry.writer >= 0:
                whole = t.numel() * t.element_size() >= t.untyped_storage().nbytes()
                kept.append([entry.writer, int(whole)])
        return where, inputs, written, plain, random, kept, hidden

    def after(self, info, before, result):
        where, inputs, written, plain, random, kept, hidden = before
        if info.is_view:
            leaves = tree_flatten(result)[0]
            if info.name == "lift_fresh":
                self.enter(leaves[0], where, seen=True)
            else:
                self.note_view(leaves, where, info.name)
            return
        if info.name in _REPOINT:
            for t in written:
                self.note_repoint(t, info.name)
            return
        outputs = written or [
            t for t in tree_flatten(result)[0] if isinstance(t, torch.Tensor)
        ]
        if info.name in _UNINITIALISED:
            for t in outputs:
                self.remember(t, _NOBODY, unwritten=t.untyped_storage().nbytes())
            return
        event = {"o": info.full, "l": where[0]}
        if where[1]:
            event["b"] = 1
        if where[2]:
            event["m"] = where[2]
        if plain:
            event["a"] = plain
        if inputs:
            event["i"] = inputs
        if random:
            event["r"] = random
        if kept:
            event["w"] = kept
        if not outputs and not isinstance(result, torch.Tensor):
            event["v"] = _plain(result)  # a tensor turned into a Python number
        index = self.record(event, outputs + hidden if not info.collective else [])
        for t in outputs:
            self.wrote(t, index, fresh=not written, shared=info.collective)
        for t in hidden:
            self.wrote(t, index, fresh=False, shared=False)

    # ---- memory bookkeeping -------------------------------------------

    def lookup(self, t):
        return self.memory.get(t.untyped_storage()._cdata)

    def remember(self, t, writer, unwritten=0, shared=False):
        storage = t.untyped_storage()
        key = storage._cdata
        if key not in self.memory and len(self.memory) >= self.sweep_at:
            self.sweep()
        entry = _Memory(storage._weak_ref(), writer, unwritten, shared)
        old = self.memory.get(key)
        self.memory[key] = entry
        if old is not None:
            _free(old.weak)
        return entry

    def sweep(self):
        expired = torch.UntypedStorage._expired
        for key in [k for k, m in self.memory.items() if expired(m.weak)]:
            _free(self.memory.pop(key).weak)
        self.sweep_at = max(4096, 2 * len(self.memory))

    def wrote(self, t, index, fresh, shared):
        entry = self.lookup(t)
        if entry is None or (fresh and not entry.shared):
            if entry is None or entry.writer != index:
                self.remember(t, index, shared=shared)
            return
        entry.writer = index
        entry.origin = None
        entry.shared = entry.shared or shared
        if entry.unwritten:
            size = t.numel() * t.element_size()
            entry.unwritten = max(0, entry.unwritten - size)

    def note_view(self, leaves, where, name):
        for t in leaves:
            entry = isinstance(t, torch.Tensor) and self.lookup(t)
            if entry and name not in ("detach", "alias"):
                entry.views[_shape_key(t)] = [where[0], name]

    def note_repoint(self, t, name):
        entry = self.lookup(t)
        if entry is None:
            if name == "set_":
                return  # contents unknown: looked at when first used
            self.remember(t, _NOBODY, unwritten=t.untyped_storage().nbytes())
        elif name != "set_":
            entry.unwritten = max(
                entry.unwritten,
                t.untyped_storage().nbytes() if entry.writer == _NOBODY else 0,
            )

    def source(self, t, where):
        """Describe an input: who wrote it last, and how it is laid out."""
        if type(t) not in (torch.Tensor, torch.nn.Parameter):
            return [_NOBODY, None, None]
        entry = self.lookup(t)
        if entry is None:
            entry = self.enter(t, where)
        elif entry.shared and not self.unchanged(t, entry):
            entry = self.enter(t, where)
        view = entry.views.get(_shape_key(t))
        layout = [list(t.shape), list(t.stride()), t.storage_offset()]
        return [entry.writer, layout, view]

    def enter(self, t, where, seen=False):
        """A tensor whose contents did not come from a recorded operation.

        seen: PyTorch itself announced it, as for torch.tensor and from_numpy.
        """
        if type(t) not in (torch.Tensor, torch.nn.Parameter):
            return self.remember(t, _NOBODY)
        event = {"o": "outside" if seen else "unseen", "l": where[0]}
        if seen:
            event["h"] = _host_random_state()
        old = self.lookup(t)
        if old is not None and old.writer >= 0 and not seen:
            event["i"] = [[old.writer, None, None]]
        index = self.record(event, [t])
        entry = self.remember(t, index, shared=True)
        entry.origin = t.dtype, *_shape_key(t), fp.exact(fp.flatten(t)).item()
        return entry

    def unchanged(self, t, entry):
        """Does shared memory still hold what was there when it was recorded?"""
        if entry.origin is None:
            return False
        dtype, shape, stride, offset, seen = entry.origin
        first = torch.empty(0, dtype=dtype, device=t.device)
        first.set_(t.untyped_storage(), offset, shape, stride)
        return t.numel() <= first.numel() and fp.exact(fp.flatten(first)).item() == seen

    # ---- where in the code --------------------------------------------

    def location(self):
        """(location id, whether this is the backward pass, layer name)."""
        node = torch._C._current_autograd_node()
        if node is not None:
            found = self.forward_locs.get(node._sequence_nr())
            if found is not None:
                return found[0], True, found[1]
        stack, key, layers = [], [], []
        frame = sys._getframe(3)
        while frame is not None:
            code = frame.f_code
            name = code.co_filename
            if code.co_name == "_call_impl" and name.endswith("nn/modules/module.py"):
                layers.append(frame.f_locals.get("self"))
            elif len(stack) < 6 and not (
                name.startswith((_TORCH, _HERE, "<")) or "importlib" in name
            ):
                stack.append((name, frame.f_lineno, code.co_name))
                key.append((code, frame.f_lineno))
            frame = frame.f_back
        key = tuple(key)
        loc = self.locs.get(key)
        if loc is None:
            loc = self.locs[key] = len(self.locs), stack
        layer = self.layer_name(layers) if layers else None
        if node is None and torch.is_grad_enabled():
            # The newest autograd node was made for this operation, unless an
            # earlier operation already claimed it.
            number = torch.autograd._get_sequence_nr() - 1
            self.forward_locs.setdefault(number, (loc[0], layer))
        return loc[0], node is not None, layer

    def layer_name(self, layers):
        """A name such as Model.blocks.3.attn, from the modules being called.

        Hooks would be simpler, but they stop torch.compile from working as usual.
        """
        inner, outer = layers[0], layers[-1]
        name = self.names.get((id(outer), id(inner)))
        if name is None:
            top = type(outer).__name__
            for n, m in outer.named_modules(remove_duplicate=False):
                self.names.setdefault((id(outer), id(m)), f"{top}.{n}" if n else top)
            name = self.names.setdefault((id(outer), id(inner)), type(inner).__name__)
        return name

    def write_locations(self):
        for index, stack in list(self.locs.values())[self.locs_written :]:
            frames = []
            for name, line, function in stack:
                text = linecache.getline(name, line).strip()
                shown = os.path.relpath(name, self.cwd)
                if shown.startswith(".."):
                    shown = name
                frames.append([shown, line, function, text[:200]])
            self.file.write(json.dumps(["loc", index, frames]) + "\n")
        self.locs_written = len(self.locs)

    # ---- random numbers -----------------------------------------------

    def random_state(self, named, kwargs):
        generator = named.get("generator")
        if generator is None:
            device = next(
                (v.device for v in named.values() if isinstance(v, torch.Tensor)),
                torch.device(kwargs.get("device") or "cpu"),
            )
            if device.type == "cuda":
                number = device.index
                if number is None:
                    number = torch.cuda.current_device()
                generator = torch.cuda.default_generators[number]
            else:
                generator = torch.default_generator
        state = fp.exact(generator.get_state()).item()
        return [state, generator.initial_seed()]

    # ---- writing -------------------------------------------------------

    def record(self, event, outputs):
        """Number an event and queue it. Keys used in an event:

        o operation, l location, b backward pass, m module, a plain arguments,
        i inputs, w [last writer, whole] of written memory, r random state,
        h Python and NumPy random state, v value,
        O outputs: [exact, shape, dtype, sketch or None, values or None].
        """
        index = self.count
        self.count += 1
        described = []
        for t in outputs:
            entry = [None, list(t.shape), str(t.dtype)[6:], None, None]
            described.append(entry)
            if type(t) not in (torch.Tensor, torch.nn.Parameter):
                continue
            if t.layout != torch.strided or t.is_quantized or not t.numel():
                continue
            flat = fp.flatten(t)
            self.pending_values.append((entry, 0, fp.exact(flat)))
            if flat.is_floating_point():
                self.pending_values.append((entry, 3, fp.sketch(flat)))
            if flat.numel() <= SMALL:
                self.pending_values.append((entry, 4, flat.clone()))
        if described:
            event["O"] = described
        self.pending.append(event)
        if len(self.pending) >= 512:
            self.flush()
        return index

    def flush(self):
        # Results are read back in groups, so a GPU is not made to wait for
        # every single operation.
        groups = {}
        for item in self.pending_values:
            value = item[2]
            groups.setdefault((value.dtype, value.device, value.shape), []).append(item)
        for items in groups.values():
            rows = torch.stack([value for _, _, value in items]).tolist()
            for (entry, slot, _), row in zip(items, rows):
                entry[slot] = row
        self.pending_values = []
        if self.file is None:
            self.open()
        self.write_locations()
        for event in self.pending:
            self.file.write(json.dumps(["op", event]) + "\n")
        self.pending = []
        self.file.flush()
        if len(self.forward_locs) > 200_000:
            self.forward_locs = dict(list(self.forward_locs.items())[-100_000:])

    def open(self):
        name = f"{self.started:.6f}-{os.getpid()}.trace"
        self.file = open(os.path.join(self.folder, name), "w", encoding="utf-8")
        import multiprocessing

        meta = {
            "format": 1,
            "argv": [os.path.basename(sys.argv[0] or "python"), *sys.argv[1:]],
            "process": multiprocessing.current_process().name,
            "rank": self.rank or _rank(),
            "torch": torch.__version__,
            "python": platform.python_version(),
            "machine": platform.machine(),
            "threads": torch.get_num_threads(),
            "cuda": torch.version.cuda if torch.cuda.is_available() else None,
            "hashseed": os.environ.get("PYTHONHASHSEED"),
        }
        self.file.write(json.dumps(["meta", meta]) + "\n")

    def close(self):
        if self.closed or os.getpid() != self.pid or not self.count:
            return
        with torch.utils._python_dispatch._disable_current_modes():
            self.flush()
        self.closed = True
        end = {"ops": self.count, "errors": self.errors}
        self.file.write(json.dumps(["end", end]) + "\n")
        self.file.close()

    def stop_program(self):
        self.close()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


def _rank():
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return str(torch.distributed.get_rank())
    return os.environ.get("RANK", "0")


def _free(weak):
    torch.UntypedStorage._free_weak_ref(weak)


def _shape_key(t):
    return tuple(t.shape), tuple(t.stride()), t.storage_offset()


def _digest(raw):
    return hashlib.blake2b(raw, digest_size=8).hexdigest()


def _plain(value):
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return str(value)


def _host_random_state():
    """Short digests of Python's and NumPy's global random generators."""
    found = {}
    if "random" in sys.modules:
        state = sys.modules["random"].getstate()
        found["python"] = _digest(repr(state).encode())
    numpy = sys.modules.get("numpy")
    if numpy is not None and "numpy.random" in sys.modules:
        state = numpy.random.get_state(legacy=True)
        found["numpy"] = _digest(state[1].tobytes() + repr(state[2:]).encode())
    return found


def start(folder):
    recorder = Recorder(folder)
    atexit.register(recorder.close)
    recorder.__enter__()
    return recorder
