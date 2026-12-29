#!/usr/bin/env python3
"""Cost of mutual TLS per hop, isolated from the model: one worker process, one client, localhost.

    python3 measure_tls.py

A "hop" here is one frame carrying a hidden-state payload to the worker and a tiny reply coming
back (ping/pong on the worker's ordinary connection handler).  Plain TCP and TLS are measured in
alternating batches and the best batch median is kept, so that other load on the machine hurts
both alike.  Also: the time to open a connection (TCP connect, against TCP + TLS 1.3 handshake
with certificates checked on both sides and the revocation list consulted).
"""
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from swarmchain import wire                                   # noqa: E402
from swarmchain.harness import Fleet                          # noqa: E402
from swarmchain.secure import TestNet                         # noqa: E402

SIZES = [(512, "64 x float64 (stand-in model)"), (32768, "4096 x float64 (a 4096-wide model, one token)"),
         (1 << 20, "1 MB (a 128-token batch of those)")]


def rt(sock, payload, n):
    out = []
    for _ in range(n):
        t = time.perf_counter()
        wire.send_msg(sock, {"t": "ping"}, payload)
        wire.recv_msg(sock)
        out.append((time.perf_counter() - t) * 1e6)
    return statistics.median(out)


def main():
    tn = TestNet()
    plain, secure = Fleet(), Fleet(testnet=tn)
    lines = []
    try:
        sec = tn.identity("client")
        pw, sw = plain.spawn((0, 4)), secure.spawn((0, 4))
        ps, ss = wire.connect(pw.addr), sec.connect(sw.addr)
        lines.append("| payload | plain TCP round trip | mutual TLS round trip | extra per hop |")
        lines.append("|---|---|---|---|")
        for size, label in SIZES:
            payload = os.urandom(size)
            n = 300 if size < 1 << 20 else 60
            best = [1e18, 1e18]
            for _ in range(7):
                best[0] = min(best[0], rt(ps, payload, n))
                best[1] = min(best[1], rt(ss, payload, n))
            lines.append("| %s | %.0f us | %.0f us | %.0f us |" % (label, best[0], best[1], best[1] - best[0]))
        hs = [[], []]
        for _ in range(30):
            t = time.perf_counter()
            wire.connect(pw.addr).close()
            hs[0].append((time.perf_counter() - t) * 1e3)
            t = time.perf_counter()
            sec.connect(sw.addr).close()
            hs[1].append((time.perf_counter() - t) * 1e3)
        lines.append("")
        lines.append("Opening a connection: plain TCP %.2f ms, mutual TLS %.2f ms (median of 30; best %.2f / %.2f)." % (
            statistics.median(hs[0]), statistics.median(hs[1]), min(hs[0]), min(hs[1])))
        lines.append("1-minute load average while measuring: %.1f on %d cores." % (os.getloadavg()[0], os.cpu_count()))
    finally:
        plain.close(), secure.close(), tn.close()
    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
    open(os.path.join(HERE, "out", "measure_tls.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
