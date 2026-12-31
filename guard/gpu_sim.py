"""A pretend GPU shared by Gumi and the owner's programs, to test gpu.py and pace.py anywhere.

A MODEL, not a measurement. One number in it is measured: the owner's training made our steps
about 1.5 times slower, so while both want the GPU we progress at 1/1.5 and the owner gets the
remaining third. Everything else (10 ms steps, chain gaps, the clock dropping when we work in
bursts, counter noise) is an assumption, stated here, and varied in the tests.
"""
import random
from collections import namedtuple

from .config import GuardConfig
from .gpu import Raw
from .pace import Pacer

OWN_PID, OWNER_PID = 111, 222
STEP_S = 0.010              # one slice step with the GPU to ourselves (measured bench: 9.5 to 10.5 ms)
Row = namedtuple("Row", "t share demand steps owner_want owner_got queued take_work source reason")


# ---- owner loads.  Two kinds, because "slowed down" means different things:
#   flat out   wants the whole GPU while it runs (training, export). What it does not get is lost speed.
#   in pieces  a fixed amount of work every period (video frames). Nothing is lost while the GPU
#              has room, but each piece is finished later.
class Load:
    def __init__(self, flat_out=None, piece_s=0.0, period_s=1.0, a=0.0, b=1e9):
        self.flat_out, self.piece_s, self.period_s, self.a, self.b = flat_out, piece_s, period_s, a, b

    def between(self, a, b=1e9):
        return Load(self.flat_out, self.piece_s, self.period_s, a, b)


none = Load()
video_call = Load(piece_s=0.0033, period_s=1 / 30.0)                    # 10%: 3.3 ms every frame
training = Load(flat_out=lambda t: t % 0.5 >= 0.02)                     # a short gap between batches


def steady(level, fps=60.0):
    return Load(piece_s=level / fps, period_s=1 / fps)


def bursty(on, off):
    return Load(flat_out=lambda t: t % (on + off) < on)


class SimGPU:
    """Also the reader: read() returns what the IORegistry would show.
    counters: 'exclusive' (GPU time really used) or 'wall' (waiting included, totals overlap)."""

    def __init__(self, load, sensors="clients", counters="exclusive", gap_s=0.010, slow=0.5, burst=0.25,
                 other_slow=None, noise=0.03, seed=1):
        self.load, self.sensors, self.counters, self.gap_s = load, sensors, counters, gap_s
        self.slow, self.burst, self.noise = slow, burst, noise
        self.other_slow = other_slow or (lambda t: 1.0)     # slowness that is nobody's GPU work (heat, long context)
        self.rnd = random.Random(seed)
        self.t = 0.0
        self.own_ns = self.owner_ns = 5e9
        self.busy = []                                      # last second, for the device percentage
        self.want = self.got = 0.0
        self.queue = self.queued = 0.0                      # owner's pieces waiting; its integral over time
        self.next_piece = 0.0

    def read(self):
        if self.sensors in ("none", "broken"):
            return None
        f = 1.0 + self.rnd.uniform(-self.noise, self.noise)
        dev = int(max(0, min(100, 100 * f * sum(self.busy) / max(1, len(self.busy)))))
        if self.sensors == "device":
            return Raw(None, dev, None, None)
        scale = 24 / 1000.0 if self.sensors == "wrong_unit" else 1.0
        return Raw({1: (OWN_PID, int(self.own_ns * scale), 1), 2: (OWNER_PID, int(self.owner_ns * scale), 1)},
                   dev, None, None)

    def tick(self, dt, stepping):
        """Advance; returns how much of a step was done (in undisturbed seconds)."""
        ld, on = self.load, self.load.a <= self.t < self.load.b
        if ld.piece_s and on and self.t >= self.next_piece:
            self.queue += ld.piece_s
            self.want += ld.piece_s
            self.next_piece = max(self.next_piece, self.t - dt) + ld.period_s
        flat = bool(ld.flat_out and on and ld.flat_out(self.t))
        d = 1.0 if flat else min(1.0, self.queue / dt)
        ours = 1.0 / (1.0 + self.slow * d) if stepping else 0.0
        owner = min(d, 1.0 - ours)
        if flat:
            self.want += dt
        else:
            self.queue = max(0.0, self.queue - owner * dt)
            self.queued += self.queue * dt
        self.got += owner * dt
        wall = self.counters == "wall"
        self.own_ns += 1e9 * dt * ((1.0 if stepping else 0.0) if wall else ours)
        self.owner_ns += 1e9 * dt * (d if wall else owner)
        self.busy.append(min(1.0, ours + owner))
        if len(self.busy) > 1000:
            del self.busy[:200]
        self.t += dt
        return ours * dt / self.other_slow(self.t)


def run(load, seconds, cfg=None, paced=True, active=None, dt=0.001, covered=False, layers=20, moves=(), fixed_s=0.0,
        look=None, exact=False, **kw):
    """-> list of Row, one per 0.5 s. active(t) False: no conversation at that time.
    moves: [(t, number of layers from then on)]; a step takes STEP_S with `layers` layers, of which
    fixed_s does not depend on how many there are. look(pacer, t): called after every reading.
    exact: step times to better than one tick, needed once steps are only a few ticks long."""
    gpu = SimGPU(load, **kw)
    p = Pacer(cfg or GuardConfig(), own_pids=lambda: {OWN_PID}, reader=None if gpu.sensors == "none" else gpu,
              clock=lambda: gpu.t, covered=covered)
    p.slice_changed(layers)
    step_s, moves = STEP_S, sorted(moves)
    rows, steps, next_row = [], 0, 0.5
    left, begun, ready, idle_from = 0.0, 0.0, 0.0, 0.0
    waiting = None
    while gpu.t < seconds:
        if moves and left <= 0 and gpu.t >= moves[0][0]:
            n = moves.pop(0)[1]
            step_s = fixed_s + (STEP_S - fixed_s) * n / layers
            p.slice_changed(n)
        if left > 0:
            left -= gpu.tick(dt, True)
            if left <= 0:
                p.after_step(gpu.t - begun + (left if exact else 0.0))
                steps += 1
                idle_from, ready, waiting = gpu.t, gpu.t + gpu.gap_s * gpu.rnd.uniform(0.8, 1.2), None
        else:
            if gpu.t >= ready and (active is None or active(gpu.t)):
                if waiting is None:
                    waiting = gpu.t + (p.before_step() if paced else 0.0)
                if gpu.t >= waiting:
                    begun = gpu.t
                    cold = gpu.burst if begun - idle_from > 0.02 else 0.0
                    left = step_s * (1 + cold) * gpu.rnd.uniform(0.95, 1.05)
                    continue
            gpu.tick(dt, False)
        if gpu.t >= next_row:
            p.tick()
            d = p.last.demand if p.last else None
            rows.append(Row(round(gpu.t, 2), p.share, d, steps, gpu.want, gpu.got, gpu.queued, p.take_work,
                            p.last.source if p.last else "none", p.reason))
            if look:
                look(p, gpu.t)
            next_row += 0.5
    return rows


def _two(rows, a, b):
    return min(rows, key=lambda r: abs(r.t - a)), min(rows, key=lambda r: abs(r.t - b))


def speed(rows, a, b):
    """Our steps per second between two times."""
    x, y = _two(rows, a, b)
    return (y.steps - x.steps) / (y.t - x.t)


def owner_loss(rows, a, b):
    """Share of the GPU time the owner's programs wanted and did not get."""
    x, y = _two(rows, a, b)
    want = y.owner_want - x.owner_want
    return max(0.0, 1.0 - (y.owner_got - x.owner_got) / want) if want > 1e-9 else 0.0


def owner_delay_ms(rows, a, b):
    """Work in pieces: average time a piece's work waits or is being done (Little's law)."""
    x, y = _two(rows, a, b)
    want = y.owner_want - x.owner_want
    return 1000 * (y.queued - x.queued) / want if want > 1e-9 else 0.0


def reaction(rows, t0, below):
    return next((r.t - t0 for r in rows if r.t >= t0 and r.share <= below), None)


def recovery(rows, t0, above=0.99):
    return next((r.t - t0 for r in rows if r.t >= t0 and r.share >= above), None)


def turns(rows, eps=0.05):
    """How often the share changed direction (up to down or down to up) by more than eps."""
    n, way, ext = 0, 0, rows[0].share
    for r in rows:
        if way >= 0 and r.share < ext - eps:
            n, way, ext = n + 1, -1, r.share
        elif way <= 0 and r.share > ext + eps:
            n, way, ext = n + (1 if way else 0), 1, r.share
        elif (way > 0 and r.share > ext) or (way < 0 and r.share < ext):
            ext = r.share
    return n


LOADS = (("none", none), ("video call, 10% in frames", video_call), ("steady 30% in frames", steady(0.3)),
         ("steady 50% in frames", steady(0.5)), ("bursts: 2 s on, 6 s off", bursty(2, 6)), ("training", training))
MODES = ("owner-first", "balanced", "full-speed")


def table(modes=MODES, sensors="clients", **kw):
    """For each load and mode: our speed against no owner at all, the owner's loss, the delay."""
    out = []
    base = speed(run(none, 40, paced=False, sensors=sensors, **kw), 20, 40)
    for name, load in LOADS:
        alone = owner_delay_ms(run(load, 20, active=lambda t: False, sensors=sensors), 5, 20)
        cells = []
        for m in modes:
            rows = run(load.between(10), 120, GuardConfig(gpu_pace=m), sensors=sensors, **kw)
            cells.append(dict(speed=speed(rows, 24, 120) / base, loss=owner_loss(rows, 24, 120),
                              delay=owner_delay_ms(rows, 24, 120) - alone, share=rows[-1].share, turns=turns(rows)))
        out.append((name, cells))
    return out


def print_table(sensors="clients", **kw):
    print("Pretend GPU (guard/gpu_sim.py), owner's load seen through: %s" % sensors)
    print("Each cell: Gumi's speed on this Mac / GPU time the owner loses / delay added to the owner's frames")
    print("%-28s" % "" + "".join("%26s" % m for m in MODES))
    for name, cells in table(sensors=sensors, **kw):
        print("%-28s" % name + "".join("%26s" % (
            "%3.0f%% / %2.0f%% / %s" % (100 * c["speed"], 100 * c["loss"],
                                       "%3.1f ms" % c["delay"] if c["delay"] > 0 else "-")) for c in cells))
