"""Model files on this Mac: where they are, which of them are here, how big each layer is.

Nothing here loads weights.  Per-layer sizes come from the safetensors headers (a few kB read
per file), so the planner can cut the model by real bytes; when no header can be read the
layers are taken to be equal and the layout says so (exact=False).

A model is a set of weight files ("shards": model-0000N-of-0000M.safetensors, with
model.safetensors.index.json naming the shard of every tensor) plus small files (config,
tokenizer).  A Mac needs only the shards that contain its slice's layers, so:

  manifest   which shard holds how many bytes of which layer, of the embedding, of the head and
             final norm, and of tensors no text slice loads (a vision tower, an extra head).
             Built from the headers of the files on the Mac, or (get-model --for-layers) from
             headers fetched with ranged requests; saved as .gumi-manifest.json in the folder.
  have       which layers this Mac can load now: those whose shards are all here, whole.
  record     .gumi-files.json: every file get-model fetched, with the size and (where the hub
             gave one) the SHA-256 it was checked against.  .download-complete (the older
             marker for "the whole model is here") is still written and still honoured.

Tensors are told apart by NAME PREFIX (classify): `<text prefix>layers.N.` is layer N, where
the text prefix is the one whose layers number 0..n-1 without gaps; embed_tokens, the final
norm and lm_head are found under the same prefix (lm_head also one level up).  Everything
else is "not loaded": counted nowhere in a slice's size, and listed (Layout.not_loaded).
"""
import glob
import hashlib
import json
import os
import re
import struct

from . import home

MARKER = ".download-complete"          # written by `gumi get-model` after the last file of the WHOLE model arrived
MANIFEST = ".gumi-manifest.json"
RECORD = ".gumi-files.json"
INDEX = "model.safetensors.index.json"
# where a text model's layers may sit in a checkpoint's tensor names
TEXT_PREFIXES = ("", "model.", "language_model.", "language_model.model.", "model.language_model.",
                 "model.language_model.model.", "transformer.", "backbone.", "model.model.")
_LAYER_AT = re.compile(r"^(.*?)layers\.(\d+)\.")
_EMBED = ("embed_tokens.", "wte.", "tok_embeddings.")
_NORM = ("norm.", "final_norm.", "ln_f.", "final_layernorm.", "final_layer_norm.")


class Layout:
    """n_layers, bytes per layer, and the two parts that belong to the ends of the chain:
    `embed` (first slice) and `head` (last slice: final norm + output matrix)."""

    def __init__(self, layer_bytes, embed=0, head=0, exact=True, source="", not_loaded=None):
        self.not_loaded = dict(not_loaded or {})     # tensor-name prefix -> bytes no text slice loads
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
                    source=self.source, not_loaded=self.not_loaded)

    @classmethod
    def from_dict(cls, d):
        return cls(d["layer_bytes"], d.get("embed", 0), d.get("head", 0), d.get("exact", True), d.get("source", ""),
                   d.get("not_loaded"))


def is_standin(name):
    return str(name or "").startswith("standin")


def _standin_spec(spec):
    home.add_paths()
    from gumichain.engine import _parse_spec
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
    man = local_manifest(model)
    if man is not None and (not n or man["n_layers"] == n):
        return layout_of(man)
    if not n:
        raise ValueError("cannot tell how many layers %s has (no num_hidden_layers in config.json)" % model)
    total = sum(os.path.getsize(p) for p in _shards(model)) or n * (1 << 20)
    return Layout([total // n] * n, 0, 0, exact=False, source="equal layers (no readable safetensors header)")


# --------------------------------------------------------------------------- the manifest
def text_prefix(names, n_cfg=0):
    """names: iterable of (tensor name, nbytes).  -> the prefix under which the text model's
    layers 0..n-1 sit, or None.  With several candidates the one holding the most bytes."""
    by = {}
    for name, nb in names:
        m = _LAYER_AT.match(name)
        if m and m.group(1) in TEXT_PREFIXES:
            d = by.setdefault(m.group(1), {})
            d[int(m.group(2))] = d.get(int(m.group(2)), 0) + nb
    ok = [(sum(d.values()), p) for p, d in by.items()
          if sorted(d) == list(range(len(d))) and (not n_cfg or len(d) == n_cfg)]
    return max(ok)[1] if ok else None


def classify(name, prefix):
    """What a tensor is to a text slice: ("layer", i) | ("embed", None) | ("norm", None) |
    ("head", None) | ("skip", None).  By name prefix only."""
    m = _LAYER_AT.match(name)
    if m and m.group(1) == prefix:
        return "layer", int(m.group(2))
    if name.startswith(prefix):
        rest = name[len(prefix):]
        if rest.startswith(_EMBED):
            return "embed", None
        if rest.startswith(_NORM):
            return "norm", None
    for hp in {"", prefix, prefix[:-len("model.")] if prefix.endswith("model.") else prefix}:
        if name.startswith(hp + "lm_head."):
            return "head", None
    return "skip", None


def manifest_from_headers(headers, n_cfg=0, hashes=None, other_files=None):
    """headers: {shard file name: ({tensor name: nbytes}, file size)} -> manifest dict, or None
    when the tensor names do not show a text model's layers."""
    prefix = text_prefix(((n, b) for sizes, _ in headers.values() for n, b in sizes.items()), n_cfg)
    if prefix is None:
        return None
    shards, skipped, n = [], {}, 0
    for f in sorted(headers):
        sizes, fsize = headers[f]
        e = dict(file=f, size=int(fsize), sha256=(hashes or {}).get(f), layers={}, embed=0, head=0, norm=0, not_loaded=0)
        for name, nb in sizes.items():
            kind, i = classify(name, prefix)
            if kind == "layer":
                e["layers"][str(i)] = e["layers"].get(str(i), 0) + nb
                n = max(n, i + 1)
            elif kind == "skip":
                e["not_loaded"] += nb
                key = ".".join(name.split(".")[:2])
                skipped[key] = skipped.get(key, 0) + nb
            else:
                e[kind] += nb
        shards.append(e)
    return dict(v=1, n_layers=n, text_prefix=prefix, tied=not any(e["head"] for e in shards), shards=shards,
                not_loaded=skipped, other_files=list(other_files or []))


def layout_of(man, source="safetensors headers"):
    per = [0] * man["n_layers"]
    embed = head = 0
    for e in man["shards"]:
        for i, nb in e["layers"].items():
            per[int(i)] += nb
        embed += e["embed"]
        head += e["head"] + e["norm"]
    if man.get("tied"):
        head += embed                                       # tied embeddings: the last slice needs the matrix too
    return Layout(per, embed, head, exact=True, source=man.get("source") or source, not_loaded=man.get("not_loaded"))


def need_files(man, a, b, coordinator=False):
    """The shard files a Mac must have to hold layers [a, b).  coordinator=True: also the
    embedding and the head (the coordinator's Mac starts and ends every token)."""
    n = man["n_layers"]
    out = []
    for e in man["shards"]:
        want = any(a <= int(i) < b for i in e["layers"])
        want = want or ((a == 0 or coordinator) and e["embed"] > 0)
        want = want or (b == n and (e["norm"] > 0 or e["head"] > 0 or (man.get("tied") and e["embed"] > 0)))
        want = want or (coordinator and e["head"] > 0)
        if want:
            out.append(e["file"])
    return out


def slice_cost(man, a, b, coordinator=False):
    """What holding [a, b) costs in files: the bytes of the shards needed against the bytes of
    the tensors the slice really loads (the difference is what sharding that does not follow
    the layers makes a Mac download and keep for nothing)."""
    files = need_files(man, a, b, coordinator)
    by = {e["file"]: e for e in man["shards"]}
    lay = layout_of(man)
    needed = lay.slice_bytes(a, b)
    if coordinator:
        needed += (lay.embed if a != 0 else 0) + (sum(e["head"] for e in man["shards"]) if b != man["n_layers"] else 0)
    dl = sum(by[f]["size"] for f in files)
    return dict(layers=[a, b], files=files, download_bytes=dl, needed_bytes=needed, overhead_bytes=max(0, dl - needed),
                whole_model_bytes=sum(e["size"] for e in man["shards"]))


def present(model_dir, man):
    """The manifest's shard files that are on this Mac, whole (the size the manifest names)."""
    out = set()
    for e in man["shards"]:
        try:
            if os.path.getsize(os.path.join(model_dir, e["file"])) == e["size"]:
                out.add(e["file"])
        except OSError:
            pass
    return out


def have(model_dir, man):
    """Which layers this Mac can load now -> {"ranges": [[a, b], ...], "embed", "head", "files", "bytes"}."""
    here = present(model_dir, man)
    n = man["n_layers"]
    ok = [True] * n
    embed = head = True
    for e in man["shards"]:
        if e["file"] in here:
            continue
        for i in e["layers"]:
            ok[int(i)] = False
        if e["embed"] > 0:
            embed = False
            if man.get("tied"):
                head = False
        if e["head"] > 0 or e["norm"] > 0:
            head = False
    ranges, i = [], 0
    while i < n:
        if ok[i]:
            j = i
            while j < n and ok[j]:
                j += 1
            ranges.append([i, j])
            i = j
        else:
            i += 1
    by = {e["file"]: e["size"] for e in man["shards"]}
    return dict(ranges=ranges, embed=embed, head=head, files=len(here), of_files=len(man["shards"]), present=sorted(here),
                bytes=sum(by[f] for f in here), all=len(here) == len(man["shards"]))


def _read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def saved_manifest(model_dir):
    m = _read_json(os.path.join(model_dir, MANIFEST))
    return m if isinstance(m, dict) and m.get("v") == 1 and m.get("shards") else None


def index_files(model_dir):
    """The shard files model.safetensors.index.json names, or None without a readable index."""
    idx = _read_json(os.path.join(model_dir, INDEX))
    if not isinstance(idx, dict) or not isinstance(idx.get("weight_map"), dict):
        return None
    return sorted(set(idx["weight_map"].values()))


def local_manifest(model_dir):
    """The manifest for a model folder: from the headers of its own shard files when all of
    them are here (the index says which exist), else the one get-model saved, else None."""
    saved = saved_manifest(model_dir)
    listed = index_files(model_dir)
    local = [os.path.basename(p) for p in _shards(model_dir)]
    if saved is not None and (listed is None or sorted(e["file"] for e in saved["shards"]) == listed) \
            and set(local) != {e["file"] for e in saved["shards"]}:
        return saved                                        # a partial folder: what was fetched from the headers
    if listed is not None and not set(listed) <= set(local):
        return saved                                        # shards missing and nothing saved: layout unknown
    headers = {}
    for name in (listed if listed is not None else local):
        sizes, size = read_safetensors_header(os.path.join(model_dir, name))
        if sizes is None:
            return saved
        headers[name] = (sizes, size)
    if not headers:
        return saved
    cfg = _config(model_dir)
    n = int(cfg.get("text_config", cfg).get("num_hidden_layers") or 0)
    hashes = {e["file"]: e.get("sha256") for e in saved["shards"]} if saved else None
    man = manifest_from_headers(headers, n, hashes)
    if man is None and n:
        man = manifest_from_headers(headers, 0, hashes)
    return man if man is not None else saved


def record(model_dir):
    r = _read_json(os.path.join(model_dir, RECORD))
    return r if isinstance(r, dict) else {}


def _config(model_dir):
    try:
        with open(os.path.join(model_dir, "config.json")) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def complete(model_dir):
    """(True, "") if the folder holds the whole model, else (False, why).
    The marker from `gumi get-model` is trusted; without it every weight file must have
    exactly the size its own header announces (a partial download fails that)."""
    if not os.path.isfile(os.path.join(model_dir, "config.json")):
        return False, "no config.json"
    if os.path.isfile(os.path.join(model_dir, MARKER)):
        return True, ""
    if os.environ.get("GUMI_FAKE_MLX") == "1" and not _shards(model_dir) and saved_manifest(model_dir) is None \
            and index_files(model_dir) is None:
        return True, ""                                     # TEST ONLY: fake-mlx models have no weight files
    shards = _shards(model_dir)
    saved = saved_manifest(model_dir)
    if not shards:
        return False, "no weight files" if saved is None else "0 of %d weight files are here" % len(saved["shards"])
    if saved is not None:                                   # get-model fetched part of it: all of it must be here
        missing = [e["file"] for e in saved["shards"] if e["file"] not in present(model_dir, saved)]
        if missing:
            return False, "%d of %d weight files are here" % (len(saved["shards"]) - len(missing), len(saved["shards"]))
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

    Returns dict(name, kind 'standin'|'mlx', path, complete, why, id, fp, usable, have).
    complete: the WHOLE model is here.  usable: this Mac can hold at least some layers (it has
    the small files, knows the layout, and has whole shards for some layers); `have` then says
    which (None when complete: all of them).  `id` is the short
    name shown to people; `fp` identifies the exact files so that two Macs with different
    builds of "the same" model are not chained together."""
    name = str(name or "")
    if is_standin(name):
        fp = hashlib.sha256(("standin|" + _canon_spec(name)).encode()).hexdigest()[:12]
        return dict(name=name, kind="standin", path=name, complete=True, why="", id=name.split(",lb=")[0], fp=fp,
                    usable=True, have=None)
    base = os.path.basename(name.rstrip("/"))
    out = dict(name=name, kind="mlx", path=None, complete=False, why="not downloaded", id=base, fp=None,
               usable=False, have=None)
    cands = [os.path.expanduser(name)] + [os.path.join(d, base) for d in home.models_dirs()]
    if home.SOURCE:
        cands.insert(1, os.path.join(home.SOURCE, name))
    path = next((os.path.abspath(c) for c in cands if os.path.isfile(os.path.join(c, "config.json"))), None)
    if path is None:
        try:
            home.add_paths()
            from gumichain.text import resolve_model_dir
            path = resolve_model_dir(name)
        except Exception:
            path = None
    if path is None:
        if any(os.path.isdir(c) for c in cands):
            out["why"] = "download not finished"
        return out
    ok, why = complete(path)
    man = None
    try:
        man = local_manifest(path)
    except Exception:
        man = None
    out.update(path=path, complete=ok, why=why, fp=fingerprint(path, man), usable=ok)
    if not ok and man is not None:
        h = have(path, man)
        out["have"] = h
        if h["ranges"]:
            out["usable"] = True
            out["why"] = "only the files for layers %s are here" % ", ".join("%d–%d" % (a, b) for a, b in h["ranges"])
    return out


def _canon_spec(spec):
    s = _standin_spec(spec)
    return ",".join("%s=%s" % (k, s[k]) for k in sorted(s) if k not in ("lb",))


def fingerprint(model_dir, man=None):
    """config.json + the name and size of every weight shard of the model.  With a manifest
    the shards are the model's (whether or not they are on this Mac), so a Mac holding some
    of the files and a Mac holding all of them get the same fingerprint."""
    h = hashlib.sha256()
    try:
        with open(os.path.join(model_dir, "config.json"), "rb") as f:
            h.update(f.read())
    except OSError:
        pass
    if man is not None:
        for e in sorted(man["shards"], key=lambda e: e["file"]):
            h.update(("%s:%d|" % (e["file"], e["size"])).encode())
    else:
        for p in _shards(model_dir):
            h.update(("%s:%d|" % (os.path.basename(p), os.path.getsize(p))).encode())
    return h.hexdigest()[:12]


def engine_args(info):
    """Worker command-line options that select the engine for this model."""
    if info["kind"] == "standin":
        return ["--engine", "standin", "--model", info["path"]]
    return ["--engine", "mlx", "--engine-module", "kit.mlx_engine", "--model", info["path"]]


def default_model_name():
    """GUMI_DEFAULT_MODEL, else TARGET_MODEL in a clone's models.env, else the built-in choice."""
    v = os.environ.get("GUMI_DEFAULT_MODEL")
    if v:
        return v
    try:
        with open(os.path.join(home.SOURCE or "/nonexistent", "models.env")) as f:
            for line in f:
                m = re.match(r'\s*TARGET_MODEL=["\']?([^"\'#\s]+)', line)
                if m:
                    return m.group(1)
    except OSError:
        pass
    return home.DEFAULT_MODEL
