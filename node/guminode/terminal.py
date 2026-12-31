"""Text that did not come from this program must not be able to control the Terminal it is shown in.

A model's answer, or a name or message from another Mac, can contain control characters. A Terminal acts
on those: they can move the cursor and overwrite earlier lines, hide text, change the window title, and in
some Terminal apps write to the clipboard. Everything is shown through clean() instead."""
import builtins
import re

# every control character except newline and tab; and the characters that reverse the order text is shown in
_BAD = re.compile("[\x00-\x08\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")


def clean(text):
    """Safe to show. Works on any piece of a stream: each character is judged by itself."""
    return _BAD.sub(lambda m: "\u241b" if m.group() == "\x1b" else "", text)     # ESC stays visible, as a symbol


def print(*args, **kw):
    builtins.print(*(clean(a) if isinstance(a, str) else a for a in args), **kw)
