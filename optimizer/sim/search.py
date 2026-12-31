"""Finding the fastest arrangement for given speeds.  Used by NaiveGreedy (on measured speeds) and Oracle
(on the true ones).  Independent of optimizer/engine.py on purpose."""
import itertools

from .chain import bound_rate


def rate(services, z, c, wake=None):
    """Tokens/s with nearly constant service times.  services, z in seconds.  wake = (most, tau, (doze...))
    adds the slower step after idling, spread evenly."""
    if c <= 0:
        return 0.0
    c = max(1.0, c)
    x = bound_rate(services, z, c)
    if wake:
        from math import exp
        most, tau, doze = wake
        for _ in range(6):
            s = [v + (most * (1 - exp(-max(0.0, 1 / x - v) / tau)) if d else 0.0) for v, d in zip(services, doze)]
            x = 0.5 * x + 0.5 * bound_rate(s, z, c)
    return x


def cuts(n, ms, caps, have=None):
    """Contiguous cut of n layers over Macs in this order minimising the slowest slice.  ms: per layer,
    caps: most layers each can hold, have: per Mac None or ((a, b), ...).  -> [b1, b2, ..., n] or None"""
    k = len(ms)
    if any(c < 1 for c in caps) or sum(caps) < n or k > n:
        return None
    INF = float("inf")
    f = {0: (0.0, ())}
    for i in range(k):
        g = {}
        for m, (v, path) in f.items():
            for j in range(m + 1, min(n, m + caps[i]) + 1):
                if n - j > sum(caps[i + 1:]) or n - j < k - 1 - i or (i == k - 1 and j != n):
                    continue
                if have and have[i] is not None and not any(a <= m and j <= b for a, b in have[i]):
                    continue
                w = max(v, (j - m) * ms[i])
                if w < g.get(j, (INF,))[0]:
                    g[j] = (w, path + (j,))
        f = g
    return list(f[n][1]) if n in f else None


def plans(n, macs, c, over=0.0, most=3, pool=6):
    """macs: [(id, local, ms, cap, have, rtt_s, doze)].  -> [(rate, ((id, a, b), ...))] best first, one per
    set and order of Macs worth trying.  The coordinator's own Mac comes first when it is used."""
    macs = sorted(macs, key=lambda m: (not m[1], m[2]))[:pool]
    out = []
    for k in range(1, min(most, len(macs)) + 1):
        for combo in itertools.combinations(macs, k):
            orders = [combo]
            if any(m[4] is not None for m in combo):
                orders = [p for p in itertools.permutations(combo) if not any(m[1] for m in p[1:])]
            for o in orders:
                b = cuts(n, [m[2] for m in o], [m[3] for m in o], [m[4] for m in o] if len(orders) > 1 or o[0][4] else None)
                if b is None:
                    continue
                a = [0] + b[:-1]
                s = [(y - x) * m[2] / 1e3 + over for m, x, y in zip(o, a, b)]
                out.append((rate(s, sum(m[5] for m in o), c), tuple((m[0], x, y) for m, x, y in zip(o, a, b))))
    return sorted(out, key=lambda x: (-x[0], x[1]))
