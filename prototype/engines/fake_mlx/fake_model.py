"""Write a fake model folder for the numpy mlx stand-in (TEST ONLY): a config.json and,
if a real tokenizer folder is given, copies of its tokenizer files."""
import json
import os
import shutil

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json",
                   "special_tokens_map.json")


def write_safetensors(path, tensors):
    """{name: numpy array} -> a .safetensors file (header + raw data), numpy only."""
    import struct
    import numpy as np
    names = {"float16": "F16", "float32": "F32", "float64": "F64", "int32": "I32", "int64": "I64", "uint32": "U32"}
    hdr, blobs, at = {}, [], 0
    for k, v in tensors.items():
        b = np.ascontiguousarray(v).tobytes()
        hdr[k] = {"dtype": names[str(v.dtype)], "shape": list(v.shape), "data_offsets": [at, at + len(b)]}
        blobs.append(b)
        at += len(b)
    raw = json.dumps(hdr).encode()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)) + raw + b"".join(blobs))


def fake_mtp_tensors(hidden, seed=1, prefix="mtp."):
    """A multi-token head for the fake hybrid model, in the publisher's layout: names under
    'mtp.', norm weights ZERO-CENTRED (a loader must add 1.0).  One toy attention block."""
    import zlib
    import numpy as np
    d = hidden
    shapes = {"fc.weight": (d, 2 * d), "pre_fc_norm_embedding.weight": (d,), "pre_fc_norm_hidden.weight": (d,),
              "norm.weight": (d,), "layers.0.input_layernorm.weight": (d,),
              "layers.0.post_attention_layernorm.weight": (d,), "layers.0.mlp.gate_proj.weight": (2 * d, d),
              "layers.0.mlp.down_proj.weight": (d, 2 * d)}
    for p in "qkvo":
        shapes["layers.0.self_attn.%s_proj.weight" % p] = (d, d)
    out = {}
    for name, shape in shapes.items():
        r = np.random.default_rng([seed, 77, zlib.crc32(name.encode())])
        w = 0.1 * r.standard_normal(shape) if name.endswith("norm.weight") else \
            r.standard_normal(shape) * (1.2 / np.sqrt(d))
        out[prefix + name] = w.astype(np.float32)
    return out


def make_fake_model(dest, family="plain", layers=None, hidden=32, tokenizer_from=None, seed=1, mtp=False):
    os.makedirs(dest, exist_ok=True)
    vocab, eos = 512, 256
    if tokenizer_from and os.path.isfile(os.path.join(tokenizer_from, "tokenizer.json")):
        for f in TOKENIZER_FILES:
            if os.path.isfile(os.path.join(tokenizer_from, f)):
                shutil.copy(os.path.join(tokenizer_from, f), os.path.join(dest, f))
        from tokenizers import Tokenizer
        tk = Tokenizer.from_file(os.path.join(dest, "tokenizer.json"))
        vocab = tk.get_vocab_size(with_added_tokens=True)
        eos = tk.token_to_id("<|im_end|>") or 0
    if family == "plain":
        cfg = dict(model_type="qwen2", hidden_size=hidden, num_hidden_layers=layers or 6, vocab_size=vocab,
                   tie_word_embeddings=True, eos_token_id=eos, fake_dtype="float16", fake_seed=seed)
    else:
        cfg = dict(model_type="qwen3_5_moe", eos_token_id=eos, fake_dtype="float32", fake_seed=seed,
                   text_config=dict(hidden_size=hidden, num_hidden_layers=layers or 8, vocab_size=vocab,
                                    full_attention_interval=4, tie_word_embeddings=False))
    if mtp and family != "plain":
        cfg["text_config"]["mtp_num_hidden_layers"] = 1
        write_safetensors(os.path.join(dest, "optiq", "mtp.safetensors"), fake_mtp_tensors(hidden, seed))
    with open(os.path.join(dest, "config.json"), "w") as f:
        json.dump(cfg, f)
    return dest
