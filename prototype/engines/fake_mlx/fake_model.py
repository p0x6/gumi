"""Write a fake model folder for the numpy mlx stand-in (TEST ONLY): a config.json and,
if a real tokenizer folder is given, copies of its tokenizer files."""
import json
import os
import shutil

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json",
                   "special_tokens_map.json")


def make_fake_model(dest, family="plain", layers=None, hidden=32, tokenizer_from=None, seed=1):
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
    with open(os.path.join(dest, "config.json"), "w") as f:
        json.dump(cfg, f)
    return dest
