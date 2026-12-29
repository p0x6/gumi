"""numpy stand-in for mlx.utils (TEST ONLY)."""
import numpy as np


def tree_flatten(tree, prefix="", is_leaf=None):
    out = []
    if isinstance(tree, (list, tuple)):
        for i, v in enumerate(tree):
            out.extend(tree_flatten(v, f"{prefix}.{i}" if prefix else str(i)))
    elif isinstance(tree, dict):
        for k, v in tree.items():
            out.extend(tree_flatten(v, f"{prefix}.{k}" if prefix else k))
    else:
        out.append((prefix, tree))
    return out
