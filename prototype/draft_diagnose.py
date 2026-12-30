#!/usr/bin/env python3
"""What is in the model folder that a draft for pipelined speculation could use?

    python3 draft_diagnose.py --model <model folder or org/name>     # or TARGET_MODEL in the environment

Reads file names, sizes, .safetensors HEADERS and the small .json files.  Loads no weights,
needs no MLX, takes a second or two.  Prints a summary and writes one file,
~/swarm-results/draft-diagnose-<time>.json, to send back.  That file holds names, shapes
and numbers only: no weights, no text, nothing about you or the machine but its platform.

What it answers:
  * every group of tensors in every .safetensors file, with counts and bytes (so one can see
    whether tensors named mtp / multi_token / draft exist, and what the optiq/ folder holds);
  * the config.json keys that matter for the multi-token-prediction head and the layer layout;
  * the key names of the other .json files (kv_config.json, optiq_metadata.json, ...);
  * which drafts engines/mlx_engine.py could therefore offer on this folder.
"""
import argparse
import json
import os
import platform
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "engines"))

WORDS = re.compile(r"mtp|multi_?token|draft|next_?n|eagle|dflash|dspark|speculat", re.I)
TEXT_KEYS = ("model_type", "hidden_size", "num_hidden_layers", "vocab_size", "tie_word_embeddings",
             "full_attention_interval", "num_attention_heads", "num_key_value_heads", "head_dim", "num_experts",
             "num_experts_per_tok", "moe_intermediate_size", "shared_expert_intermediate_size", "intermediate_size",
             "rms_norm_eps", "linear_num_value_heads", "linear_num_key_heads", "linear_key_head_dim",
             "linear_value_head_dim", "linear_conv_kernel_dim", "max_position_embeddings", "torch_dtype", "dtype")


def results_dir():
    d = os.environ.get("SWARM_RESULTS_DIR") or os.path.expanduser("~/swarm-results")
    os.makedirs(d, exist_ok=True)
    return d


def group_of(name):
    """A tensor name -> its group: the path with layer / expert numbers replaced by '*', cut
    after the component that follows the numbered one."""
    parts = name.split(".")
    out = []
    for i, p in enumerate(parts[:-1]):
        if p.isdigit():
            out.append("*")
            if i + 1 < len(parts) - 1:
                out.append(parts[i + 1])
            break
        out.append(p)
        if len(out) >= 4:
            break
    return ".".join(out) or parts[0]


def summarize(v, depth=0):
    """Names and numbers only: scalars as they are (strings cut to 80 characters), containers
    as their keys / length, two levels deep."""
    if isinstance(v, (bool, int, float)) or v is None:
        return v
    if isinstance(v, str):
        return v if len(v) <= 80 else v[:77] + "..."
    if isinstance(v, list):
        if len(v) <= 8 and all(isinstance(x, (bool, int, float, str)) or x is None for x in v):
            return [summarize(x) for x in v]
        return {"list_of": len(v), "first": summarize(v[0], depth + 1) if v and depth < 1 else None}
    if isinstance(v, dict):
        if depth >= 2:
            return {"keys": len(v)}
        if len(v) > 40:
            return {"keys": len(v), "first_keys": sorted(map(str, v))[:12]}
        return {str(k): summarize(x, depth + 1) for k, x in v.items()}
    return str(type(v).__name__)


def find_words(v, path="", out=None):
    out = [] if out is None else out
    if isinstance(v, dict):
        for k, x in v.items():
            p = "%s.%s" % (path, k) if path else str(k)
            if WORDS.search(str(k)) and len(out) < 200:
                out.append({"key": p, "value": summarize(x, 1)})
            find_words(x, p, out)
    elif isinstance(v, list):
        for i, x in enumerate(v[:50]):
            find_words(x, "%s[%d]" % (path, i), out)
    return out


def diagnose(model_dir):
    from mlx_engine import safetensors_header, mtp_probe
    rep = {"kind": "draft-diagnose", "time": time.strftime("%Y%m%d-%H%M%S"), "platform": platform.platform(),
           "machine": platform.machine(), "folder_name": os.path.basename(os.path.normpath(model_dir))}
    files = []
    for root, dirs, names in os.walk(model_dir):
        rel = os.path.relpath(root, model_dir)
        if rel.count(os.sep) >= 2:
            dirs[:] = []
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for n in sorted(names):
            p = os.path.join(root, n)
            try:
                files.append({"file": os.path.normpath(os.path.join(rel, n)), "bytes": os.path.getsize(p)})
            except OSError:
                pass
    rep["files"] = sorted(files, key=lambda f: f["file"])
    rep["total_bytes"] = sum(f["bytes"] for f in files)

    st, word_hits = [], []
    for f in rep["files"]:
        if not f["file"].endswith(".safetensors"):
            continue
        e = {"file": f["file"], "bytes": f["bytes"]}
        try:
            hdr = safetensors_header(os.path.join(model_dir, f["file"]))
        except Exception as ex:
            e["error"] = repr(ex)
            st.append(e)
            continue
        groups = {}
        for name, t in hdr.items():
            g = groups.setdefault(group_of(name), {"tensors": 0, "bytes": 0, "dtypes": {}, "kinds": {}})
            g["tensors"] += 1
            g["bytes"] += t["nbytes"]
            g["dtypes"][t["dtype"]] = g["dtypes"].get(t["dtype"], 0) + 1
            kind = name.rsplit(".", 1)[-1]
            g["kinds"][kind] = g["kinds"].get(kind, 0) + 1
            if WORDS.search(name):
                word_hits.append({"file": f["file"], "name": name, "dtype": t["dtype"], "shape": t["shape"],
                                  "bytes": t["nbytes"]})
        top = {}
        for name, t in hdr.items():
            k = name.split(".")[0]
            top.setdefault(k, [0, 0])
            top[k][0] += 1
            top[k][1] += t["nbytes"]
        e.update(tensors=len(hdr), tensor_bytes=sum(t["nbytes"] for t in hdr.values()),
                 top_level={k: {"tensors": v[0], "bytes": v[1]} for k, v in sorted(top.items())}, groups=groups)
        st.append(e)
    rep["safetensors"] = st
    rep["names_like_a_draft"] = word_hits[:400]
    rep["names_like_a_draft_count"] = len(word_hits)

    cfgs = {}
    for f in rep["files"]:
        if not f["file"].endswith(".json") or f["bytes"] > 8 * 1024 * 1024 or "tokenizer" in f["file"] \
                or f["file"].endswith(("vocab.json", "added_tokens.json")):
            continue
        try:
            with open(os.path.join(model_dir, f["file"]), encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception as ex:
            cfgs[f["file"]] = {"error": repr(ex)}
            continue
        e = {"bytes": f["bytes"], "draft_like_keys": find_words(data)}
        if f["file"] == "config.json":
            text = data.get("text_config", data) if isinstance(data, dict) else {}
            e["top_level_keys"] = sorted(map(str, data))
            e["model_type"] = data.get("model_type")
            e["architectures"] = summarize(data.get("architectures"))
            e["text_config"] = {k: summarize(text.get(k)) for k in TEXT_KEYS if k in text}
            e["text_config_keys"] = sorted(map(str, text)) if isinstance(text, dict) else None
            e["layer_types_count"] = None
            lt = text.get("layer_types") or text.get("layers_block_type")
            if isinstance(lt, list):
                kinds = {}
                for x in lt:
                    kinds[str(x)] = kinds.get(str(x), 0) + 1
                e["layer_types_count"] = kinds
            q = data.get("quantization") or data.get("quantization_config") or text.get("quantization_config")
            if isinstance(q, dict):
                per = {k: v for k, v in q.items() if isinstance(v, dict)}
                hist = {}
                for v in per.values():
                    key = "bits=%s group=%s%s" % (v.get("bits"), v.get("group_size"),
                                                  " mode=%s" % v["mode"] if v.get("mode") else "")
                    hist[key] = hist.get(key, 0) + 1
                e["quantization"] = {"global": {k: v for k, v in q.items() if not isinstance(v, dict)},
                                     "per_module_entries": len(per), "per_module_histogram": hist,
                                     "interesting": {k: v for k, v in per.items()
                                                     if WORDS.search(k) or "lm_head" in k or "embed_tokens" in k}}
        else:
            e["content"] = summarize(data)
        cfgs[f["file"]] = e
    rep["json_files"] = cfgs

    probe = mtp_probe(model_dir)
    rep["mtp_probe"] = probe
    text = {}
    try:
        with open(os.path.join(model_dir, "config.json")) as fh:
            c = json.load(fh)
        text = c.get("text_config", c)
    except Exception:
        pass
    H = text.get("hidden_size")
    verdict = {"mtp_tensors_on_disk": probe["found"], "mtp_files": probe["files"], "mtp_tensors": probe["tensors"],
               "mtp_bytes": probe["nbytes"], "mtp_quantized": probe["quantized"],
               "config_mtp_num_hidden_layers": text.get("mtp_num_hidden_layers"),
               "config_mtp_use_dedicated_embeddings": text.get("mtp_use_dedicated_embeddings")}
    if probe["found"]:
        fc = probe["fc_shape"]
        verdict["fc_shape_as_expected"] = bool(H and fc and fc[0] == H and fc[-1] in (2 * H, 2 * H * 4 // 32, 2 * H * 8 // 32))
        need = ("fc.weight", "pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight", "norm.weight")
        verdict["expected_names_missing"] = [n for n in need if n not in probe["names"]]
        verdict["head_layers"] = probe["layers"]
    rep["verdict"] = verdict
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default=os.environ.get("TARGET_MODEL"), help="model folder or org/name (default $TARGET_MODEL)")
    ap.add_argument("--out", default=None, help="where to write the json (default ~/swarm-results)")
    a = ap.parse_args()
    if not a.model:
        ap.error("no model: pass --model <folder>, or set TARGET_MODEL (./swarm does)")
    model_dir = a.model
    if not os.path.isdir(model_dir):
        from swarmchain.text import resolve_model_dir
        model_dir = resolve_model_dir(a.model)
    rep = diagnose(model_dir)
    path = a.out or os.path.join(results_dir(), "draft-diagnose-%s.json" % rep["time"])
    with open(path, "w") as f:
        json.dump(rep, f, indent=1)

    def gb(n):
        return "%.2f GB" % (n / 1e9) if n >= 1e8 else "%.1f MB" % (n / 1e6)
    print("model folder: %s  (%d files, %s)" % (rep["folder_name"], len(rep["files"]), gb(rep["total_bytes"])))
    print("\n.safetensors files (headers only):")
    for e in rep["safetensors"]:
        if "error" in e:
            print("  %-44s UNREADABLE: %s" % (e["file"], e["error"]))
            continue
        print("  %-44s %6d tensors  %10s" % (e["file"], e["tensors"], gb(e["tensor_bytes"])))
    merged = {}
    for e in rep["safetensors"]:
        for g, v in (e.get("groups") or {}).items():
            m = merged.setdefault(g, [0, 0])
            m[0] += v["tensors"]
            m[1] += v["bytes"]
    print("\ntensor groups over all files (%d groups; numbers replaced by *):" % len(merged))
    for g, (n, b) in sorted(merged.items(), key=lambda kv: -kv[1][1])[:40]:
        print("  %-64s %6d tensors  %10s" % (g[:64], n, gb(b)))
    if len(merged) > 40:
        print("  ... %d more groups in the file" % (len(merged) - 40))
    c = rep["json_files"].get("config.json") or {}
    print("\nconfig.json: model_type %s; text_config: %s" % (c.get("model_type"), json.dumps(c.get("text_config"))))
    for fname, e in rep["json_files"].items():
        for hit in e.get("draft_like_keys") or []:
            print("  %s: %s = %s" % (fname, hit["key"], json.dumps(hit["value"])[:120]))
    others = [k for k in rep["json_files"] if k != "config.json"]
    for k in others:
        e = rep["json_files"][k]
        keys = list(e.get("content").keys())[:14] if isinstance(e.get("content"), dict) else e.get("content")
        print("  %s (%d bytes): %s" % (k, e.get("bytes", 0), json.dumps(keys)[:200]))
    print("\ntensor names that look like a draft (mtp / multi_token / draft / ...): %d" % rep["names_like_a_draft_count"])
    for h in rep["names_like_a_draft"][:24]:
        print("  %-28s %-58s %-5s %s" % (h["file"][:28], h["name"][-58:], h["dtype"], h["shape"]))
    v = rep["verdict"]
    print("\nVERDICT")
    if v["mtp_tensors_on_disk"]:
        print("  multi-token-prediction head: ON DISK in %s (%d tensors, %s%s)." % (
            ", ".join(v["mtp_files"]), v["mtp_tensors"], gb(v["mtp_bytes"]), ", quantised" if v["mtp_quantized"] else ""))
        if v.get("expected_names_missing"):
            print("  BUT these expected names are missing: %s (the loader will refuse; send this file)" % v["expected_names_missing"])
        elif not v.get("fc_shape_as_expected"):
            print("  fc shape %s is not [hidden, 2 x hidden] (or its packed form): send this file" % rep["mtp_probe"]["fc_shape"])
        else:
            print("  names and the fc shape are what engines/mlx_engine.py expects: try draft_measure.py next.")
    else:
        print("  multi-token-prediction head: NOT in this folder (no tensor name with 'mtp.' in any .safetensors).")
        print("  config.json says mtp_num_hidden_layers = %s." % v["config_mtp_num_hidden_layers"])
        print("  The early-exit draft (--spec-draft lens) needs no extra weights and can be measured now.")
    print("\nwrote %s  (names, shapes and numbers only)" % path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
