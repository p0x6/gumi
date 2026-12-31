"""Real text in, real text out: everything between a prompt string and token ids.

No MLX is needed (or imported) here.  Needs the `tokenizers` and `jinja2` packages, which
mlx-lm already installs on a Mac (via transformers); neither is needed for the stand-in
byte tokenizer used by `chat.py --selftest` when no tokenizer files are around.

    resolve_model_dir(name)    model name / path -> local folder (no network unless asked)
    ChatTokenizer(model_dir)   tokenizer.json + the model's own chat template (jinja)
    StreamDecoder              incremental detokenisation, safe across multi-byte characters
    pick_token(logits, ...)    THE sampler: greedy, or temperature/top-p keyed by (seed, position)
    top_k_of / pick_token_top_k   the same sampler over the k most likely tokens only, so the last
                               slice can send k ids + logits instead of the whole vocabulary
    make_sampling_coordinator  Coordinator subclass that samples in the coordinator
    generate_text(co, ...)     drive Coordinator.generate() token by token with stop ids

Where sampling happens, and why (see also engines/MLX_NOTES.md, "Sampling"):
  The chain's invariant is "the token stream is the same whichever replica answers".  With
  greedy decoding that holds because every replica computes the same argmax.  With random
  sampling it holds only if the random choice is made ONCE, in a place every replica's
  inputs derive from, with randomness that does not depend on which replica answered or on
  how many times a step was retried.  That place is the coordinator: it is already the
  single writer of the token list.  The last slice returns logits, the coordinator draws
  the token with a uniform number that is a pure function of (seed, position).  A hedged
  standby that answers first, a promoted standby, a replay after a crash and a rewind all
  land on the same number for the same position.
"""
import hashlib
import json
import os
import time

import numpy as np

__all__ = ["resolve_model_dir", "ChatTokenizer", "ByteTokenizer", "StreamDecoder", "pick_token",
           "top_k_of", "pick_token_top_k",
           "make_sampling_coordinator", "generate_text", "load_tokenizer", "detect_family"]

BUNDLE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# model_type (config.json) -> family the slice engine understands
HYBRID_TYPES = ("qwen3_5", "qwen3_5_moe", "qwen3_next", "prism_hadamard_qwen35")
PLAIN_TYPES = ("qwen2", "qwen3")


# --------------------------------------------------------------------------- model folders
def _is_model_dir(p):
    return os.path.isdir(p) and (os.path.isfile(os.path.join(p, "config.json"))
                                 or os.path.isfile(os.path.join(p, "tokenizer.json")))


def _hf_cache_dirs():
    out = []
    for base in (os.environ.get("HF_HUB_CACHE"),
                 os.path.join(os.environ["HF_HOME"], "hub") if os.environ.get("HF_HOME") else None,
                 os.path.join(BUNDLE_ROOT, "models", "hf", "hub"),
                 os.path.expanduser("~/.cache/huggingface/hub")):
        if base and base not in out and os.path.isdir(base):
            out.append(base)
    return out


def resolve_model_dir(name, allow_download=False):
    """Turn what the user typed (folder, or org/name) into a local folder.  Looks at, in order:
    the path itself, $GUMI_MODELS/<basename>, <bundle>/<name>, <bundle>/models/<basename>, the Hugging Face cache
    ($HF_HUB_CACHE, $HF_HOME/hub, <bundle>/models/hf/hub, ~/.cache/huggingface/hub).
    Only with allow_download=True does it call huggingface_hub (network).  Stand-in specs
    ('standin', 'standin:...') and None pass through untouched."""
    if name is None or str(name).startswith("standin"):
        return name
    name = str(name)
    base = os.path.basename(name.rstrip("/"))
    mine = [os.path.join(os.environ["GUMI_MODELS"], base)] if os.environ.get("GUMI_MODELS") else []
    cands = [os.path.expanduser(name)] + mine + [os.path.join(BUNDLE_ROOT, name),
             os.path.join(BUNDLE_ROOT, "models", os.path.basename(name.rstrip("/")))]
    for c in cands:
        if _is_model_dir(c):
            return os.path.abspath(c)
    if name.count("/") == 1:
        folder = "models--" + name.replace("/", "--")
        best = None
        for base in _hf_cache_dirs():
            snaps = os.path.join(base, folder, "snapshots")
            if not os.path.isdir(snaps):
                continue
            for s in os.listdir(snaps):
                p = os.path.join(snaps, s)
                if _is_model_dir(p) and (best is None or os.path.getmtime(p) > os.path.getmtime(best)):
                    best = p
        if best:
            return best
        if allow_download:
            from huggingface_hub import snapshot_download
            return snapshot_download(name)
    raise FileNotFoundError(
        "model %r is not a local folder and is not in the Hugging Face cache (looked in %s and %s). "
        "Download it first (gumi get-model %s) or pass a folder." % (
            name, cands, _hf_cache_dirs(), name))


def read_config(model_dir):
    p = os.path.join(str(model_dir), "config.json")
    if not os.path.isfile(p):
        return {}
    with open(p) as f:
        return json.load(f)


def detect_family(model_dir):
    """('hybrid' | 'plain' | 'unknown', model_type, text_config) from config.json alone."""
    cfg = read_config(model_dir)
    mt = str(cfg.get("model_type", "")).lower().replace("-", "_")
    text = cfg.get("text_config", cfg)
    if mt in HYBRID_TYPES:
        fam = "hybrid"
    elif mt in PLAIN_TYPES:
        fam = "plain"
    else:
        fam = "unknown"
    return fam, mt, text


# --------------------------------------------------------------------------- tokenizers
class ByteTokenizer:
    """Stand-in when there are no tokenizer files: one token per UTF-8 byte (ids 0..255),
    id 256 = end of turn.  Random stand-in tokens above 256 are shown as '?'."""
    name = "bytes"
    has_template = False
    has_thinking_switch = False

    def __init__(self, vocab_size=512):
        self.vocab_size = vocab_size
        self.eos_ids = {256} if vocab_size > 256 else set()

    def encode(self, text):
        return list(text.encode("utf-8"))

    def decode(self, ids, skip_special=True):
        return bytes(i if i < 256 else 63 for i in ids if not (skip_special and i == 256)).decode("utf-8", "replace")

    def chat_ids(self, user, system=None, thinking=False):
        return self.encode((system + "\n" if system else "") + user + "\n")

    def stream_decoder(self):
        return StreamDecoder(self)


class ChatTokenizer:
    """tokenizer.json through the `tokenizers` package + the model's own chat template through
    jinja2 (the same two pieces transformers.AutoTokenizer.apply_chat_template uses)."""
    name = "tokenizers+jinja2"

    def __init__(self, model_dir):
        from tokenizers import Tokenizer
        self.model_dir = str(model_dir)
        tj = os.path.join(self.model_dir, "tokenizer.json")
        if not os.path.isfile(tj):
            raise FileNotFoundError("no tokenizer.json in %s" % self.model_dir)
        self.tk = Tokenizer.from_file(tj)
        self.tk.no_padding()
        self.tk.no_truncation()
        self.vocab_size = self.tk.get_vocab_size(with_added_tokens=True)
        self.tok_cfg = self._json("tokenizer_config.json")
        self.template = self._find_template()
        self.has_template = self.template is not None
        self.has_thinking_switch = bool(self.template and "enable_thinking" in self.template)
        self.eos_ids = self._find_eos()
        self._compiled = None

    # ---- files ----
    def _json(self, fname):
        p = os.path.join(self.model_dir, fname)
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as f:
                return json.load(f)
        return {}

    def _find_template(self):
        p = os.path.join(self.model_dir, "chat_template.jinja")
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as f:
                return f.read()
        t = self.tok_cfg.get("chat_template") or self._json("chat_template.json").get("chat_template")
        if isinstance(t, list):                     # [{name, template}, ...]: take "default"
            named = {d.get("name"): d.get("template") for d in t if isinstance(d, dict)}
            t = named.get("default") or next(iter(named.values()), None)
        return t if isinstance(t, str) and t.strip() else None

    def _tok_str(self, v):
        if isinstance(v, dict):
            v = v.get("content")
        return v if isinstance(v, str) else None

    def _find_eos(self):
        """Every id that ends an assistant turn: eos from generation_config.json / config.json /
        tokenizer_config.json, plus the ChatML end markers if the vocabulary has them."""
        ids = set()
        for fname in ("generation_config.json", "config.json"):
            v = self._json(fname).get("eos_token_id")
            for x in (v if isinstance(v, list) else [v]):
                if isinstance(x, int):
                    ids.add(x)
        names = [self._tok_str(self.tok_cfg.get("eos_token")), "<|im_end|>", "<|endoftext|>", "<|eot_id|>"]
        for n in names:
            if n:
                i = self.tk.token_to_id(n)
                if i is not None:
                    ids.add(i)
        return ids

    # ---- text <-> ids ----
    def encode(self, text):
        return self.tk.encode(text, add_special_tokens=False).ids

    def decode(self, ids, skip_special=True):
        return self.tk.decode([int(i) for i in ids], skip_special_tokens=skip_special)

    def render(self, messages, add_generation_prompt=True, thinking=False, **extra):
        """The prompt STRING the model's template produces.  `enable_thinking` is always passed
        (templates without the switch ignore it)."""
        if self.template is None:
            if self.tk.token_to_id("<|im_start|>") is None:      # no template, no ChatML: raw text
                return "\n".join(m["content"] for m in messages) + "\n"
            s = "".join("<|im_start|>%s\n%s<|im_end|>\n" % (m["role"], m["content"]) for m in messages)
            return s + ("<|im_start|>assistant\n" if add_generation_prompt else "")
        if self._compiled is None:
            import jinja2
            from jinja2.sandbox import ImmutableSandboxedEnvironment

            def raise_exception(msg):
                raise jinja2.exceptions.TemplateError(msg)

            def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
                return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators,
                                  sort_keys=sort_keys)

            from jinja2.ext import Extension

            class GenerationTag(Extension):
                """`{% generation %} ... {% endgeneration %}`: Hugging Face templates use it to
                mark the assistant's part for training masks.  For rendering it means nothing,
                so the body is emitted unchanged (what transformers does too)."""
                tags = {"generation"}

                def parse(self, parser):
                    lineno = next(parser.stream).lineno
                    body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
                    return jinja2.nodes.CallBlock(self.call_method("_passthrough"), [], [], body).set_lineno(lineno)

                def _passthrough(self, caller):
                    return caller()

            env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                                extensions=["jinja2.ext.loopcontrols", GenerationTag])
            env.filters["tojson"] = tojson
            env.globals["raise_exception"] = raise_exception
            env.globals["strftime_now"] = lambda fmt: time.strftime(fmt)
            self._compiled = env.from_string(self.template)
        return self._compiled.render(
            messages=messages, add_generation_prompt=add_generation_prompt, tools=None,
            enable_thinking=bool(thinking),
            bos_token=self._tok_str(self.tok_cfg.get("bos_token")) or "",
            eos_token=self._tok_str(self.tok_cfg.get("eos_token")) or "",
            pad_token=self._tok_str(self.tok_cfg.get("pad_token")) or "",
            unk_token=self._tok_str(self.tok_cfg.get("unk_token")) or "", **extra)

    def chat_ids(self, user, system=None, thinking=False):
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        return self.encode(self.render(msgs, add_generation_prompt=True, thinking=thinking))

    def stream_decoder(self):
        return StreamDecoder(self)


def load_tokenizer(model, vocab_size=None):
    """ChatTokenizer for a real model folder; ByteTokenizer for stand-in specs or folders
    without tokenizer.json."""
    if model and not str(model).startswith("standin") and os.path.isfile(os.path.join(str(model), "tokenizer.json")):
        return ChatTokenizer(model)
    return ByteTokenizer(vocab_size or 512)


class StreamDecoder:
    """Incremental detokenisation.  push(id) returns the text that became final with this
    token ('' while a character is still incomplete: a multi-byte UTF-8 character split over
    several tokens decodes to U+FFFD until its last byte arrives).  finish() returns whatever
    is still held.  ''.join(all pieces) == tokenizer.decode(all ids)."""

    def __init__(self, tok, skip_special=True):
        self.tok, self.skip = tok, skip_special
        self.ids = []
        self.prefix = 0          # ids[prefix:read] were already emitted but are re-decoded as context
        self.read = 0
        self.text = ""

    def push(self, token_id):
        self.ids.append(int(token_id))
        before = self.tok.decode(self.ids[self.prefix:self.read], self.skip)
        now = self.tok.decode(self.ids[self.prefix:], self.skip)
        if now.endswith("\ufffd") or len(now) <= len(before):
            return ""
        piece = now[len(before):]
        self.prefix, self.read = self.read, len(self.ids)
        self.text += piece
        return piece

    def finish(self):
        before = self.tok.decode(self.ids[self.prefix:self.read], self.skip)
        now = self.tok.decode(self.ids[self.prefix:], self.skip)
        piece = now[len(before):]
        self.prefix = self.read = len(self.ids)
        self.text += piece
        return piece


# --------------------------------------------------------------------------- sampling
def _uniform(seed, position):
    """53-bit uniform in [0, 1): a pure function of (seed, position).  blake2b, so it is the
    same number on every machine and every numpy version."""
    h = hashlib.blake2b(b"gumi-sample:%d:%d" % (int(seed), int(position)), digest_size=8).digest()
    return (int.from_bytes(h, "big") >> 11) / float(1 << 53)


def pick_token(logits, temperature=0.0, top_p=1.0, seed=0, position=0):
    """Choose the token at `position` (its index in the whole sequence, prompt included) from
    the logits row that predicts it.

    temperature <= 0: greedy, np.argmax (first maximum), exactly what the worker's "argmax"
    reply and plain mlx-lm do.  Otherwise: softmax(logits / temperature) in float64, keep the
    smallest set of most likely tokens whose mass reaches top_p (ties broken by token id),
    renormalise, and take the inverse CDF at _uniform(seed, position)."""
    x = np.asarray(logits).reshape(-1)
    if temperature is None or temperature <= 0:
        return int(np.argmax(x))
    z = x.astype(np.float64) / float(temperature)
    z -= z.max()
    p = np.exp(z)
    p /= p.sum()
    order = np.argsort(-p, kind="stable")               # most likely first, ties by lower id
    ps = p[order]
    if top_p is not None and 0 < top_p < 1:
        keep = int(np.searchsorted(np.cumsum(ps), top_p, side="left")) + 1
        order, ps = order[:keep], ps[:keep]
    cdf = np.cumsum(ps)
    u = _uniform(seed, position) * cdf[-1]
    return int(order[min(int(np.searchsorted(cdf, u, side="right")), len(order) - 1)])


def top_k_of(logits, k):
    """The k most likely tokens of one logits row: (ids int64 [k], logits float32 [k]), most
    likely first, ties by lower token id.  The row is taken as float32 first, so the last
    slice (which sends this) and a reference that holds the full row select the same set."""
    x = np.asarray(logits).reshape(-1).astype(np.float32)
    k = int(min(max(1, k), x.size))
    part = np.argpartition(-x, k - 1)[:k] if k < x.size else np.arange(x.size)
    kth = x[part].min()
    cand = np.flatnonzero(x >= kth)                      # everything tied with the k-th comes along ...
    order = cand[np.lexsort((cand, -x[cand]))][:k]       # ... and the tie is cut by token id
    return order.astype(np.int64), x[order]


def pick_token_top_k(ids, logits, temperature=0.0, top_p=1.0, seed=0, position=0):
    """pick_token() over a top-k list (see top_k_of): the same rule, applied to the k
    candidates only.  Equal to pick_token on the full row with every other token removed."""
    ids = np.asarray(ids).reshape(-1)
    return int(ids[pick_token(np.asarray(logits, dtype=np.float32), temperature, top_p, seed, position)])


def make_sampling_coordinator(temperature, top_p=1.0, seed=0):
    """A Coordinator class that samples in the coordinator (see module docstring).

    It asks the last slice for logits instead of argmax and replaces them by the sampled
    token id before the stock code sees the reply, so the rest of the coordinator (log,
    replay, hedging, promotion) is untouched.

    DEPENDS ON TWO PRIVATE HOOKS of gumichain.coordinator.Coordinator as of Dec 2026:
        _want(self, slice) -> "argmax" | "hidden"       (what to ask a slice for)
        _accept(self, slice, replica, header, payload)  (a slice's reply was accepted)
    and on the worker answering want="logits" with unembed() of the rows.  If either hook
    is gone this raises NotImplementedError rather than silently decoding greedily."""
    from . import wire
    from .coordinator import Coordinator
    if not (callable(getattr(Coordinator, "_want", None)) and callable(getattr(Coordinator, "_accept", None))):
        raise NotImplementedError(
            "sampling needs Coordinator._want/_accept (or a public equivalent: a `choose(logits_row, "
            "position) -> token` callback on Coordinator); they are not there in this version.")

    class SamplingCoordinator(Coordinator):
        sample_cfg = (float(temperature), float(top_p), int(seed))

        def _want(self, s):
            return "logits" if s.idx == len(self.slices) - 1 else "hidden"

        def _accept(self, s, rep, h, payload):
            if s.idx == len(self.slices) - 1 and h.get("want") == "logits":
                t, p, sd = self.sample_cfg
                row = wire.unpack(h, payload)[-1]
                # accept_pos: the index this output predicts (equal to len(self.tokens) on the
                # last slice, which only ever runs released positions; see coordinator.py)
                tok = pick_token(row, t, p, sd, position=getattr(self, "accept_pos", len(self.tokens)))
                meta, payload = wire.pack(np.asarray([tok], dtype=np.int64))
                h = dict(h, want="argmax", **meta)
            return super()._accept(s, rep, h, payload)

        def _draft_pick(self, position, ids, logits):
            """Speculation: feed what the sampler would draw at this position from the draft's
            candidates (same uniform number as the real draw), not merely the most likely."""
            t, p, sd = self.sample_cfg
            return pick_token_top_k(ids, logits, t, p, sd, position)

    return SamplingCoordinator


# --------------------------------------------------------------------------- generation loop
def generate_text(co, tok, prompt_ids, max_tokens, on_piece=None, on_token=None, stop_ids=None):
    """co: a connected Coordinator.  Feeds the prompt, then asks for one token at a time through
    the public generate() until max_tokens or a stop id.  Returns a dict with the generated ids
    (stop id excluded), the text, why it stopped and per-token wall-clock stamps."""
    stop = set(tok.eos_ids if stop_ids is None else stop_ids)
    dec = tok.stream_decoder()
    co.start([int(t) for t in prompt_ids])
    if getattr(co.cfg, "spec", 0):
        # speculation never runs past the end of the answer: not behind a stop token, and not
        # behind the last token max_tokens allows
        co.spec_stop = set(stop)
        co.spec_until = len(prompt_ids) + int(max_tokens)
    ids, stamps, why = [], [], "max_tokens"
    t0 = time.time()
    for i in range(int(max_tokens)):
        t = int(co.generate(1)[0])
        now = time.time()
        stamps.append(now - t0)
        if on_token:
            on_token(t, i, now)
        if t in stop:
            why = "stop:%d" % t
            break
        ids.append(t)
        piece = dec.push(t)
        if piece and on_piece:
            on_piece(piece)
    piece = dec.finish()
    if piece and on_piece:
        on_piece(piece)
    return {"ids": ids, "text": dec.text, "stopped": why, "stamps": stamps, "n_prompt": len(prompt_ids)}


def rates(stamps):
    """(seconds to first token, tokens/s after the first token) from generate_text stamps."""
    if not stamps:
        return None, None
    first = stamps[0]
    rest = (len(stamps) - 1) / (stamps[-1] - first) if len(stamps) > 1 and stamps[-1] > first else None
    return first, rest
