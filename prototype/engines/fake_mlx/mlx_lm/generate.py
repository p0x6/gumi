"""numpy stand-in for mlx_lm.generate.stream_generate (TEST ONLY).  Keeps the stock
order of operations: prompt[:-1] as ONE batch, then the last prompt token alone, then one
token at a time; greedy; stops on tokenizer.eos_token_ids."""
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
from .models.cache import make_prompt_cache


@dataclass
class GenerationResponse:
    text: str
    token: int
    prompt_tokens: int
    prompt_tps: float
    generation_tokens: int
    generation_tps: float
    peak_memory: float
    finish_reason: Optional[str] = None


def stream_generate(model, tokenizer, prompt, max_tokens=256, **kwargs):
    prompt = np.asarray(prompt, dtype=np.int32)
    cache = make_prompt_cache(model)
    tic = time.perf_counter()
    if prompt.size > 1:
        model(prompt[None, :-1], cache=cache)
    y = int(np.argmax(model(prompt[None, -1:], cache=cache)[0, -1]))
    prompt_tps = prompt.size / max(time.perf_counter() - tic, 1e-9)
    tic = time.perf_counter()
    n = 0
    while True:
        token = y
        stop = token in tokenizer.eos_token_ids
        last = stop or (n + 1) == max_tokens
        r = GenerationResponse("", token, int(prompt.size), prompt_tps, n + 1,
                               (n + 1) / max(time.perf_counter() - tic, 1e-9), 0.0,
                               ("stop" if stop else "length") if last else None)
        yield r
        if last:
            return
        y = int(np.argmax(model(np.array([[token]], np.int32), cache=cache)[0, -1]))
        n += 1
