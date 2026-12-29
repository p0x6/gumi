"""Model files on this Mac: where they are, whether they are complete, how big each layer is.

Nothing here loads weights.  Per-layer sizes come from the safetensors headers (a few kB read
per file), so the planner can cut the model by real bytes; when no header can be read the
layers are taken to be equal and the layout says so (exact=False).
"""
import glob
import hashlib
import json
import os
import re
import struct

from . import home

MARKER = ".download-complete"          # written by `./swarm get-model` after the last file arrived
_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


class Layout:
    """n_layers, bytes per layer, and the two parts that belong to the ends of the chain:
    `embed` (first slice) and `head` (last slice: final norm + output matrix)."""

    def __init__(self, layer_bytes, embed=0, head=0, exact=True, source=""):
        self.layer_bytes = [int(x) for x in layer_bytes]
        self.n_layers = len(self.layer_bytes)
        self.embed, self.head = int(embed), int(head)
        self.exact, self.source = bool(exact), source
        self.total = sum(self.layer_bytes) + self.embed + self.head

    def slice_bytes(self, a, b):
        b = self.n_layers if b is None else b
        return sum(self.layer_bytes[a:b]) + (self.embed if a == 0 else 0) + (self.head if b == self.n_layers else 0)

    def as_dict(self):
        return dict(layer_bytes=self.layer_bytes, embed=self.embed, head=self.head, exact=self.exact,
                    source=self.source)

    @classmethod
    def from_dict(cls, d):
        return cls(d["layer_bytes"], d.get("embed", 0), d.get("head", 0), d.get("exact", True), d.get("source", ""))


def is_standin(name):
    return str(name or "").startswith("standin")


def _standin_spec(spec):
    home.add_paths()
    from swarmchain.engine import _parse_spec
    return _parse_spec(spec)


def read_safetensors_header(path):
    """{tensor name: nbytes} and the file size the header implies (None if unreadable)."""
    try:
        with open(path, "rb") as f:
            raw = f.read(8)
            if len(raw) < 8:
                return None, None
            (n,) = struct.unpack("<Q", raw)
            if n <= 0 or n > 256 * 1024 * 1024:
                return None, None
            hdr = json.loads(f.read(n))
    except (OSError, ValueError):
        return None, None
    sizes, end = {}, 0
    for name, t in hdr.items():
        if name == "__metadata__" or not isinstance(t, dict):
            continue
        a, b = t.get("data_offsets", (0, 0))
        sizes[name] = int(b) - int(a)
        end = max(end, int(b))
    return sizes, 8 + n + end


def _shards(model_dir):
    return sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))


def layout(model):
    """Layout for a stand-in spec or a model folder."""
    if is_standin(model):
        s = _standin_spec(model)
        d, mlp, vocab = s["d"], s["mlp"], s["vocab"]
        per = int(s.get("lb") or (7 * d * d + 2 * d * mlp + mlp) * 8)       # lb=N: test knob, bytes per layer
        ends = 0 if s.get("lb") else vocab * d * 8
        return Layout([per] * s["layers"], ends, ends, exact=True, source="stand-in")
    cfg = _config(model)
    text = cfg.get("text_config", cfg)
    n = int(text.get("num_hidden_layers") or 0)
    per = {}
    embed = head = other = 0
    seen_head = False
    ok = bool(_shards(model))
    for p in _shards(model):
        sizes, _ = read_safetensors_header(p)
        if sizes is None:
            ok = False
            continue
        for name, nb in sizes.items():
            m = _LAYER_RE.search(name)
            if m and ("vision" not in name and "visual" not in name):
                per[int(m.group(1))] = per.get(int(m.group(1)), 0) + nb
            elif "embed_tokens" in name or "wte" in name:
                embed += nb
            elif "lm_head" in name:
                head += nb
                seen_head = True
            elif "vision" in name or "visual" in name:
                pass                                        # a vision tower is not loaded by the text slices
            else:
                other += nb                                 # final norm and anything else small: last slice
    if ok and per and (not n or len(per) == n) and sorted(per) == list(range(len(per))):
        if not seen_head:
            head = embed                                    # tied embeddings: the last slice needs the matrix too
        return Layout([per[i] for i in range(len(per))], embed, head + other, exact=True,
                      source="safetensors headers")
    if not n:
        raise ValueError("cannot tell how many layers %s has (no num_hidden_layers in config.json)" % model)
    total = sum(os.path.getsize(p) for p in _shards(model)) or n * (1 << 20)
    return Layout([total // n] * n, 0, 0, exact=False, source="equal layers (no readable safetensors header)")


def _config(model_dir):
    try:
        with open(os.path.join(model_dir, "config.json")) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def complete(model_dir):
    """(True, "") if the folder holds the whole model, else (False, why).
    The marker from `./swarm get-model` is trusted; without it every weight file must have
    exactly the size its own header announces (a partial download fails that)."""
    if not os.path.isfile(os.path.join(model_dir, "config.json")):
        return False, "no config.json"
    if os.path.isfile(os.path.join(model_dir, MARKER)):
        return True, ""
    if os.environ.get("SWARM_FAKE_MLX") == "1" and not _shards(model_dir):
        return True, ""                                     # TEST ONLY: fake-mlx models have no weight files
    shards = _shards(model_dir)
    if not shards:
        return False, "no weight files"
    idx = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.isfile(idx):
        try:
            with open(idx) as f:
                want = set(json.load(f).get("weight_map", {}).values())
        except (OSError, ValueError):
            return False, "unreadable model.safetensors.index.json"
        missing = sorted(w for w in want if not os.path.isfile(os.path.join(model_dir, w)))
        if missing:
            return False, "%d weight file(s) missing" % len(missing)
    for p in shards:
        _, size = read_safetensors_header(p)
        if size is None or os.path.getsize(p) != size:
            return False, "%s is incomplete" % os.path.basename(p)
    return True, ""


def find(name):
    """What the user (or models.env, or the invite) calls the model -> what this Mac has.

    Returns dict(name, kind 'standin'|'mlx', path, complete, why, id, fp).  `id` is the short
    name shown to people; `fp` identifies the exact files so that two Macs with different
    builds of "the same" model are not chained together."""
    name = str(name or "")
    if is_standin(name):
        fp = hashlib.sha256(("standin|" + _canon_spec(name)).encode()).hexdigest()[:12]
        return dict(name=name, kind="standin", path=name, complete=True, why="", id=name.split(",lb=")[0], fp=fp)
    base = os.path.basename(name.rstrip("/"))
    out = dict(name=name, kind="mlx", path=None, complete=False, why="not downloaded", id=base, fp=None)
    cands = [os.path.expanduser(name), os.path.join(home.BUNDLE, name), os.path.join(home.BUNDLE, "models", base)]
    path = next((os.path.abspath(c) for c in cands if os.path.isfile(os.path.join(c, "config.json"))), None)
    if path is None:
        try:
            home.add_paths()
            from swarmchain.text import resolve_model_dir
            path = resolve_model_dir(name)
        except Exception:
            path = None
    if path is None:
        if any(os.path.isdir(c) for c in cands):
            out["why"] = "download not finished"
        return out
    ok, why = complete(path)
    out.update(path=path, complete=ok, why=why, fp=fingerprint(path))
    return out


def _canon_spec(spec):
    s = _standin_spec(spec)
    return ",".join("%s=%s" % (k, s[k]) for k in sorted(s) if k not in ("lb",))


def fingerprint(model_dir):
    h = hashlib.sha256()
    try:
        with open(os.path.join(model_dir, "config.json"), "rb") as f:
            h.update(f.read())
    except OSError:
        pass
    for p in _shards(model_dir):
        h.update(("%s:%d|" % (os.path.basename(p), os.path.getsize(p))).encode())
    return h.hexdigest()[:12]


def engine_args(info):
    """Worker command-line options that select the engine for this model."""
    if info["kind"] == "standin":
        return ["--engine", "standin", "--model", info["path"]]
    return ["--engine", "mlx", "--engine-module", "engines.mlx_engine", "--model", info["path"]]


def default_model_name():
    """TARGET_MODEL: from the launcher's environment, else read from models.env."""
    v = os.environ.get("SWARM_DEFAULT_MODEL")
    if v:
        return v
    try:
        with open(os.path.join(home.BUNDLE, "models.env")) as f:
            for line in f:
                m = re.match(r'\s*TARGET_MODEL=["\']?([^"\'#\s]+)', line)
                if m:
                    return m.group(1)
    except OSError:
        pass
    return None
