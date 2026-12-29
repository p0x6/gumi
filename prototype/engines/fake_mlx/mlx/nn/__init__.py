"""numpy stand-in for mlx.nn (TEST ONLY).  Module mirrors mlx's dict-backed semantics
(python/mlx/nn/layers/base.py: __getattr__/__setattr__/__delattr__, parameters())."""
import numpy as np


class Module(dict):
    def __init__(self):
        object.__setattr__(self, "_training", True)

    def __getattr__(self, key):
        if (value := self.get(key, None)) is not None:
            return value
        else:
            super(Module, self).__getattribute__(key)

    def __setattr__(self, key, val):
        if isinstance(val, (np.ndarray, dict, list, tuple)):
            if hasattr(self, key) and key not in self:
                delattr(self, key)
            self[key] = val
        else:
            super(Module, self).__setattr__(key, val)
            self.pop(key, None)

    def __delattr__(self, name):
        if self.get(name, None) is not None:
            del self[name]
        else:
            super().__delattr__(name)

    # dict equality would compare arrays; identity is what the real class has
    __hash__ = object.__hash__

    def __eq__(self, other):
        return self is other

    @property
    def training(self):
        return self._training

    def eval(self):
        object.__setattr__(self, "_training", False)
        for v in self.values():
            for m in (v if isinstance(v, list) else [v]):
                if isinstance(m, Module):
                    m.eval()
        return self

    def parameters(self):
        def unwrap(v):
            if isinstance(v, Module):
                return v.parameters()
            if isinstance(v, dict):
                return {k: unwrap(x) for k, x in v.items() if not k.startswith("_") and valid(x)}
            if isinstance(v, (list, tuple)):
                return [unwrap(x) if valid(x) else {} for x in v]
            return v

        def valid(x):
            return isinstance(x, (dict, list, tuple, np.ndarray))

        return {k: unwrap(v) for k, v in self.items() if not k.startswith("_") and valid(v)}

    def load_weights(self, file_or_weights, strict=True):
        from mlx.utils import tree_flatten
        have = dict(tree_flatten(self.parameters()))
        new = dict(file_or_weights)
        if strict:
            if extras := (new.keys() - have.keys()):
                raise ValueError("Received parameters not in model: " + ", ".join(sorted(extras)[:5]))
            if missing := (have.keys() - new.keys()):
                raise ValueError("Missing %d parameters: %s" % (len(missing), ", ".join(sorted(missing)[:5])))
        for name, arr in new.items():
            if name not in have:
                continue
            if have[name].shape != arr.shape:
                raise ValueError("shape mismatch for " + name)
            obj = self
            parts = name.split(".")
            for p in parts[:-1]:
                obj = obj[int(p)] if isinstance(obj, list) else obj[p]
            obj[parts[-1]] = arr
        return self


def _rand(shape, scale=0.02):
    return (np.random.standard_normal(shape) * scale).astype(np.float32)   # "lazy random init"


def _rowwise(w, x):
    """y[..., :] = w @ x[..., :] one row at a time, so a position's result does not depend
    on how many positions were in the call (BLAS matmul rounding does)."""
    w = w.astype(np.float32)
    x = np.asarray(x, np.float32)
    rows = x.reshape(-1, x.shape[-1])
    return np.stack([w @ r for r in rows]).reshape(x.shape[:-1] + (w.shape[0],))


class Linear(Module):
    def __init__(self, din, dout, bias=False):
        super().__init__()
        self.weight = _rand((dout, din))

    def __call__(self, x):
        return _rowwise(self.weight, x)


class Embedding(Module):
    def __init__(self, n, d):
        super().__init__()
        self.weight = _rand((n, d))

    def __call__(self, ids):
        return self.weight[np.asarray(ids)]

    def as_linear(self, x):
        return _rowwise(self.weight, x)


class RMSNorm(Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = np.ones(d, np.float32)
        self.eps = eps

    def __call__(self, x):
        x32 = x.astype(np.float32)
        y = x32 / np.sqrt((x32 * x32).mean(-1, keepdims=True) + self.eps) * self.weight.astype(np.float32)
        return y.astype(self.weight.dtype)
