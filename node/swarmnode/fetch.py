"""Getting model files: the whole model, or only the shards a Mac's layers are in.

    ./swarm get-model                      the whole model named in models.env
    ./swarm get-model --for-layers 21:40   only the shards holding layers 21..39 (+ the small files)
    ./swarm get-model --for-plan           what the coordinator's plan would give this Mac
    ./swarm get-model ... --dry-run        say what would be fetched, fetch nothing

Nothing is ever downloaded without being asked: every form prints what it will fetch and how
many bytes, and (unless --yes) waits for "y".  Downloads resume (huggingface_hub keeps the
partial file under <folder>/.cache and continues it); every file's size is checked against
what the hub lists and, where the hub gives a SHA-256 (LFS files: all weight shards), the
hash; each checked file is entered in .swarm-files.json.

The hub is reached through `huggingface_hub` (HfApi.model_info, hf_hub_download, hf_hub_url),
including the ranged requests that read just the header of each shard to learn which layers it
holds.  Tested against a local stand-in hub (tests/fakehub.py, HF_ENDPOINT); NOT tested
against huggingface.co, which the test machine cannot reach.
"""
import hashlib
import json
import os
import struct
import time
import urllib.request

from . import home, model as M

SMALL_MAX = 64 * 1024 * 1024       # a non-weight file larger than this is not fetched unless asked (whole model)


class FetchError(Exception):
    pass


class Hub:
    """The few things needed from a model repository, through huggingface_hub."""

    def __init__(self, repo, revision=None):
        self.repo, self.revision = repo, revision
        try:
            import huggingface_hub as H
        except ImportError:
            raise FetchError("huggingface_hub is not installed in this Python (run ./setup.sh)")
        self.H = H

    def files(self):
        """[{"name", "size", "sha256" or None}] for every file of the repository."""
        try:
            info = self.H.HfApi().model_info(self.repo, revision=self.revision, files_metadata=True)
        except Exception as e:
            raise FetchError("cannot list the files of %s: %s" % (self.repo, str(e).strip().splitlines()[0] if str(e).strip() else type(e).__name__))
        out = []
        for s in info.siblings or []:
            lfs = getattr(s, "lfs", None)
            sha = getattr(lfs, "sha256", None) if lfs is not None else None
            if sha is None and isinstance(lfs, dict):
                sha = lfs.get("sha256")
            out.append(dict(name=s.rfilename, size=s.size, sha256=sha))
        return out

    def read_range(self, name, start, length):
        """Bytes [start, start+length) of one file, without fetching the rest."""
        url = self.H.hf_hub_url(self.repo, name, revision=self.revision)
        try:
            headers = dict(self.H.utils.build_hf_headers())
        except Exception:
            headers = {}
        headers["Range"] = "bytes=%d-%d" % (start, start + length - 1)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
                data = r.read(length + 1)
        except Exception as e:
            raise FetchError("cannot read the header of %s: %s" % (name, e))
        return data[:length]

    def fetch(self, name, dest):
        """Download one file into dest (resuming a partial one).  -> its path."""
        return self.H.hf_hub_download(self.repo, name, revision=self.revision, local_dir=dest)


def shard_header(hub, name, size=None):
    """({tensor name: nbytes}, file size the header implies) of a remote safetensors file, by
    two ranged requests: 8 bytes for the header's length, then the header (typically 50-300 kB)."""
    first = hub.read_range(name, 0, 8)                      # the header's length
    if len(first) < 8:
        raise FetchError("%s: too short to be a safetensors file" % name)
    (n,) = struct.unpack("<Q", first[:8])
    if n <= 0 or n > 256 * 1024 * 1024:
        raise FetchError("%s: not a safetensors header" % name)
    raw = hub.read_range(name, 8, n)                        # the header itself: tensor names, shapes, offsets
    if len(raw) < n:
        raise FetchError("%s: the header could not be read whole" % name)
    try:
        hdr = json.loads(raw[:n])
    except ValueError:
        raise FetchError("%s: unreadable safetensors header" % name)
    sizes, end = {}, 0
    for k, t in hdr.items():
        if k == "__metadata__" or not isinstance(t, dict):
            continue
        a, b = t.get("data_offsets", (0, 0))
        sizes[k] = int(b) - int(a)
        end = max(end, int(b))
    return sizes, 8 + n + end


def is_shard(name):
    return "/" not in name and name.endswith(".safetensors")


def remote_manifest(hub, files=None, n_cfg=0, say=None):
    """The manifest of a model that is not (all) here, from the hub: the file list and every
    top-level shard's header.  Costs a few hundred kB however large the model is."""
    files = files if files is not None else hub.files()
    headers, hashes = {}, {}
    for f in files:
        if not is_shard(f["name"]):
            continue
        sizes, implied = shard_header(hub, f["name"], f.get("size"))
        if f.get("size") is not None and implied != f["size"]:
            raise FetchError("%s: its header describes %d bytes but the hub lists %d" % (f["name"], implied, f["size"]))
        headers[f["name"]] = (sizes, implied)
        hashes[f["name"]] = f.get("sha256")
    if not headers:
        raise FetchError("the repository has no model*.safetensors weight files")
    other = [dict(file=f["name"], size=f.get("size")) for f in files
             if f["name"].endswith(".safetensors") and not is_shard(f["name"])]
    man = M.manifest_from_headers(headers, n_cfg, hashes, other) or M.manifest_from_headers(headers, 0, hashes, other)
    if man is None:
        raise FetchError("the weight files' tensor names do not show a text model's layers (run ./swarm model-layout "
                         "on a Mac that has the whole model and send us the output)")
    return man


def small_files(files, whole=False):
    """Everything that is not a weight file: config, tokenizer, chat template.  A large stray
    file is only fetched with the whole model."""
    out = []
    for f in files:
        n = f["name"]
        if n.endswith(".safetensors") or n.startswith("."):
            continue
        if not whole and (f.get("size") or 0) > SMALL_MAX:
            continue
        out.append(n)
    return out


def selection(man, files, layers=None, coordinator=False):
    """What to fetch -> dict(shards, small, skipped, bytes, cost).  layers=None: the whole model
    (every top-level shard; weight files in sub-folders, which no text slice loads, are fetched
    too so that the folder is the complete repository as before)."""
    by = {f["name"]: f for f in files}
    if layers is None:
        shards = [e["file"] for e in man["shards"]]
        extra = [f["name"] for f in files if f["name"].endswith(".safetensors") and not is_shard(f["name"])]
        small = small_files(files, whole=True)
        cost = None
    else:
        cost = M.slice_cost(man, layers[0], layers[1], coordinator)
        shards, extra = cost["files"], []
        small = small_files(files)
    names = small + shards + extra
    skipped = [f["name"] for f in files if f["name"] not in names]
    return dict(shards=shards, small=small, extra=extra, skipped=skipped, names=names, cost=cost,
                bytes=sum((by[n].get("size") or 0) for n in names if n in by))


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(4 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def missing(dest, sel, files):
    """The selected files that are not here whole (by the size the hub lists)."""
    by = {f["name"]: f for f in files}
    out = []
    for n in sel["names"]:
        try:
            if os.path.getsize(os.path.join(dest, n)) == by[n].get("size"):
                continue
        except OSError:
            pass
        out.append(n)
    return out


def download(hub, dest, names, files, say=print, check_hash=True):
    """Fetch `names` into dest, one after the other, checking each.  -> bytes fetched now.
    Raises FetchError naming the file that failed; everything fetched before it stays."""
    by = {f["name"]: f for f in files}
    os.makedirs(dest, exist_ok=True)
    rec = M.record(dest)
    got = 0
    for i, n in enumerate(names):
        want = by[n]
        path = os.path.join(dest, n)
        size = want.get("size")
        r = rec.get(n) or {}
        if os.path.isfile(path) and size is not None and os.path.getsize(path) == size and r.get("size") == size:
            continue                                        # here and checked earlier
        if not (os.path.isfile(path) and size is not None and os.path.getsize(path) == size):
            say("  %d/%d  %s (%s)" % (i + 1, len(names), n, home.fmt_gb(size) if size and size > 1e6 else "%s bytes" % size))
            last = None
            for attempt in range(4):                        # a dropped connection: go on from where it stopped
                try:
                    hub.fetch(n, dest)
                    last = None
                    break
                except Exception as e:
                    last = e
                    time.sleep(0.2 + attempt)
            if last is not None:
                raise FetchError("%s could not be downloaded: %s" % (n, str(last).strip().splitlines()[0] if str(last).strip() else type(last).__name__))
            got += os.path.getsize(path) if os.path.isfile(path) else 0
        if not os.path.isfile(path):
            raise FetchError("%s did not arrive" % n)
        if size is not None and os.path.getsize(path) != size:
            raise FetchError("%s has %d bytes here, the hub lists %d" % (n, os.path.getsize(path), size))
        how = "size"
        if check_hash and want.get("sha256"):
            if _sha256(path) != want["sha256"]:
                os.replace(path, path + ".corrupt")
                raise FetchError("%s does not have the SHA-256 the hub lists (kept as %s.corrupt); run the command "
                                 "again to fetch it anew" % (n, n))
            how = "sha256"
        rec[n] = dict(size=os.path.getsize(path), sha256=want.get("sha256"), checked=how, at=int(time.time()))
        _write_json(os.path.join(dest, M.RECORD), rec)
    return got


def _write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def get(repo, dest, layers=None, coordinator=False, say=print, ask=None, check_hash=True, dry_run=False, hub=None):
    """The whole of `./swarm get-model`.  ask(question) -> bool is called once, with what is
    about to be fetched, unless nothing is missing.  -> dict(fetched bytes, selection, ...)"""
    hub = hub or Hub(repo)
    files = hub.files()
    cfg_n = 0
    cfg_path = os.path.join(dest, "config.json")
    man = M.saved_manifest(dest) if os.path.isdir(dest) else None
    if man is None:
        cfg = M._config(dest)                               # (nothing is fetched before the owner said yes:
        cfg_n = int(cfg.get("text_config", cfg).get("num_hidden_layers") or 0)     # without it the tensor names say it)
        man = remote_manifest(hub, files, cfg_n)
    n = man["n_layers"]
    if layers is not None:
        a, b = layers
        if not 0 <= a < b <= n:
            raise FetchError("layers %d:%d are not within this model's 0:%d" % (a, b, n))
    sel = selection(man, files, layers, coordinator)
    need = missing(dest, sel, files)
    by = {f["name"]: f for f in files}
    need_bytes = sum((by[x].get("size") or 0) for x in need)
    whole = sum(e["size"] for e in man["shards"])
    out = dict(selection=sel, missing=need, missing_bytes=need_bytes, whole_bytes=whole, fetched=0, n_layers=n, done=False)
    if layers is None:
        say("The whole model %s: %d weight files, %s." % (repo, len(sel["shards"]), home.fmt_gb(whole)))
    else:
        c = sel["cost"]
        say("Layers %d–%d of %d%s need %d of the model's %d weight files: %s of %s (%.0f%%)." % (
            layers[0], layers[1], n, " (and the coordinator's embedding and head)" if coordinator else "",
            len(sel["shards"]), len(man["shards"]), home.fmt_gb(c["download_bytes"]), home.fmt_gb(whole),
            100.0 * c["download_bytes"] / max(1, whole)))
        say("  the layers themselves are %s; %s more comes along because the files are not cut at these layers." % (
            home.fmt_gb(c["needed_bytes"]), home.fmt_gb(c["overhead_bytes"])))
        say("  files: %s" % ", ".join(sel["shards"]))
    if not need:
        say("Everything needed is already in %s." % dest)
    else:
        say("To download now: %d file%s, %s, into %s" % (len(need), "" if len(need) == 1 else "s", home.fmt_gb(need_bytes), dest))
    if os.environ.get("SWARM_FETCH_TOTAL"):                 # for the control server's progress bar
        print("TOTAL %d" % sel["bytes"], flush=True)
    if dry_run:
        return out
    if need:
        if ask is not None and not ask("Download %s now? [y/N] " % home.fmt_gb(need_bytes)):
            say("Nothing was downloaded.")
            return out
        os.makedirs(dest, exist_ok=True)
        _write_json(os.path.join(dest, M.MANIFEST), man)   # before the files: a folder with some shards knows its layout
        out["fetched"] = download(hub, dest, sel["names"], files, say, check_hash)
    elif not os.path.isfile(os.path.join(dest, M.MANIFEST)) and os.path.isdir(dest):
        _write_json(os.path.join(dest, M.MANIFEST), man)
    out["done"] = True
    if set(e["file"] for e in man["shards"]) <= M.present(dest, man) and os.path.isfile(cfg_path):
        open(os.path.join(dest, M.MARKER), "w").close()     # the whole model is here (the older marker, still used)
        say("The whole model is in %s." % dest)
    else:
        h = M.have(dest, man)
        say("In %s now: the files for layers %s (%s of %s)." % (
            dest, ", ".join("%d–%d" % (x, y) for x, y in h["ranges"]) or "none", home.fmt_gb(h["bytes"]), home.fmt_gb(whole)))
    return out
