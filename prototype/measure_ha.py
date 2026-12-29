#!/usr/bin/env python3
"""Pause seen by the client when the primary coordinator is lost mid-answer.

    python3 measure_ha.py            # about 2 minutes

3 slices + 3 warm standbys, primary coordinator, backup coordinator, client; all on localhost.
"pause" = the longest wait for a token after the fault (the normal gap is not subtracted; it is
listed).  kill = kill -9 (the backup sees the replication connection close at once).
freeze = SIGSTOP (no close: the backup waits --takeover-ms, the client waits its own silence
timer before it tries the other coordinator; both are settings, shown in the table).
"""
import os
import random
import signal
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tests"))
import test_ha as T                                           # noqa: E402
from swarmchain.engine import reference_generate              # noqa: E402

TAKEOVER_MS, SILENCE_S, RUNS, N = 300, 0.5, 5, 30


def main():
    rng = random.Random(3)
    lines = ["| data path | context | fault | pause median | pause worst | normal gap | runs | tokens correct |",
             "|---|---|---|---|---|---|---|---|"]
    for ctx in (20, 1000):
        prompt = [rng.randrange(512) for _ in range(ctx)]
        want = reference_generate(prompt, N)
        for direct in (False, True):
            for fault in ("kill", "freeze"):
                pauses, gaps, ok = [], [], 0
                for run in range(RUNS):
                    c = T.Cluster(direct=direct, takeover_ms=TAKEOVER_MS)
                    c.client.silence = SILENCE_S
                    try:
                        old = c.fleet.by_addr(c.primary.addr)
                        f = (lambda: c.fleet.kill(old)) if fault == "kill" else (lambda: c.fleet.signal(old, signal.SIGSTOP))
                        at = rng.randrange(8, 20)
                        out, pause = T.run_with_fault(c, prompt, N, at, f)
                        st = c.client.stamps
                        gaps.append(statistics.median([(b - a) * 1e3 for a, b in zip(st[1:at], st[2:at + 1])]))
                        pauses.append(pause)
                        ok += out == want
                    finally:
                        c.close()
                line = "| %s | %d | %s | %.0f ms | %.0f ms | %.1f ms | %d | %d/%d |" % (
                    "direct" if direct else "relayed", ctx, fault, statistics.median(pauses), max(pauses),
                    statistics.median(gaps), RUNS, ok, RUNS)
                print(line, flush=True)
                lines.append(line)
    lines.append("")
    lines.append("Settings: backup take-over timer %d ms, client silence timer %.0f ms (both only matter for freeze); "
                 "load average %.1f on %d cores." % (TAKEOVER_MS, SILENCE_S * 1e3, os.getloadavg()[0], os.cpu_count()))
    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
    open(os.path.join(HERE, "out", "measure_ha.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines[-2:]))


if __name__ == "__main__":
    main()
