"""From chat messages to token ids, and re-use of what the chain has already computed.

Two ways to turn a conversation into ids:

  build(messages)     the whole conversation through the model's own chat template
  extend(last, ...)   when the new conversation is the previous one plus the answer the chain
                      itself produced plus new messages: keep the ids the chain already holds
                      (prompt + generated tokens, exactly as they were) and tokenise only what
                      was added.  Re-tokenising an answer does not always give back the tokens
                      that were generated; this way the chain's state is an exact prefix and
                      only the new turn is computed.

Either way the service then feeds only what follows the longest common prefix with the
chain's token list (and rolls the chain back to that prefix if it has to).

Nothing here is written to disk.  `Last` (the previous conversation: text and ids) lives in
the coordinator's memory only, for as long as the service runs or until /reset.
"""


class Last:
    """The previous request, kept in memory for prefix re-use."""

    def __init__(self, messages, thinking, prompt_text, ids, answer_text):
        self.messages = [dict(m) for m in messages]
        self.thinking = thinking
        self.prompt_text = prompt_text      # rendered prompt (None for the byte stand-in)
        self.ids = list(ids)                # prompt ids + generated ids (no stop token)
        self.answer_text = answer_text


def _norm(messages):
    out = []
    for m in messages:
        role = str(m.get("role", "user"))
        c = m.get("content", "")
        if isinstance(c, list):             # OpenAI "content parts": keep the text parts
            c = "".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") in (None, "text"))
        out.append({"role": role, "content": "" if c is None else str(c)})
    return out


class Prompter:
    def __init__(self, tok):
        self.tok = tok
        self.is_bytes = not hasattr(tok, "render")

    # ---- byte stand-in (no chat template): user/system text + newline; an assistant turn ends with id 256
    def _bytes_part(self, m):
        ids = self.tok.encode(m["content"])
        return ids + ([256] if m["role"] == "assistant" else self.tok.encode("\n"))

    def build(self, messages, thinking=False):
        """-> (ids, rendered prompt text or None)"""
        messages = _norm(messages)
        if self.is_bytes:
            ids = []
            for m in messages:
                ids += self._bytes_part(m)
            return ids, None
        text = self.tok.render(messages, add_generation_prompt=True, thinking=thinking)
        return self.tok.encode(text), text

    def extend(self, last, messages, thinking=False):
        """ids for `messages` that begin with last.ids, or None if this is not a continuation
        of the previous conversation (then use build())."""
        messages = _norm(messages)
        if last is None or last.thinking != thinking:
            return None
        n = len(last.messages)
        if len(messages) < n + 2 or messages[:n] != last.messages:
            return None
        a = messages[n]
        if a["role"] != "assistant" or a["content"].strip() != (last.answer_text or "").strip():
            return None
        if self.is_bytes:
            ids = list(last.ids) + [256]
            for m in messages[n + 1:]:
                ids += self._bytes_part(m)
            return ids, None
        try:
            closed = self.tok.render(messages[:n + 1], add_generation_prompt=False, thinking=thinking)
            full = self.tok.render(messages, add_generation_prompt=True, thinking=thinking)
        except Exception:
            return None
        head = last.prompt_text + last.answer_text
        if last.prompt_text is None or not closed.startswith(head) or not full.startswith(closed):
            return None                     # the template rewrites history (for example it strips thinking)
        return list(last.ids) + self.tok.encode(closed[len(head):] + full[len(closed):]), full


def common_prefix(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


class StopFilter:
    """Streams text but holds back anything that could be the start of a stop string.
    push(piece) -> (text safe to show, stopped?)."""

    def __init__(self, stops):
        self.stops = [s for s in (stops or []) if s]
        self.hold = max((len(s) for s in self.stops), default=1) - 1
        self.buf = ""
        self.done = False

    def push(self, piece):
        if self.done:
            return "", True
        self.buf += piece
        cut = min((i for i in (self.buf.find(s) for s in self.stops) if i >= 0), default=-1)
        if cut >= 0:
            out, self.buf, self.done = self.buf[:cut], "", True
            return out, True
        if not self.stops:
            out, self.buf = self.buf, ""
            return out, False
        keep = 0
        for k in range(min(self.hold, len(self.buf)), 0, -1):      # longest tail that starts a stop string
            if any(s.startswith(self.buf[-k:]) for s in self.stops):
                keep = k
                break
        out, self.buf = self.buf[:len(self.buf) - keep], self.buf[len(self.buf) - keep:]
        return out, False

    def finish(self):
        out, self.buf = ("" if self.done else self.buf), ""
        return out
