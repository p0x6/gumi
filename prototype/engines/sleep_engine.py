"""The null model with a clock: a forward call SLEEPS for the time a real slice would compute.

    --engine sleep --engine-module engines.sleep_engine --model null:layers=40,d=2048,sleep_us=8000,rb_us=0

Sleeping instead of spinning lets several "slices" run on a machine with fewer cores than
slices without stealing time from each other, which is what a pipeline measurement needs.
`sleep_us` is per forward call (a call with T positions sleeps once: decode steps are T = 1).
`rb_us` is slept per position undone by a rollback (0 = an undo snapshot is restored, which
is what the MLX engine does for the last few positions; 600 = each position is replayed).
Tokens are the null engine's, so a chain can still be checked against reference_generate().
"""
import time

from engines.null_engine import Engine as _Null, _spec


class Engine(_Null):
    def __init__(self, model_path=None, layer_start=0, layer_end=None):
        super().__init__(model_path, layer_start, layer_end)
        s = _spec(model_path)
        self.sleep = s.get("sleep_us", 0) / 1e6
        self.rb = s.get("rb_us", 0) / 1e6

    def forward(self, session, hidden, start_pos):
        out = super().forward(session, hidden, start_pos)
        if self.sleep:
            time.sleep(self.sleep)
        return out

    def rollback(self, session, pos):
        n = session.length - pos
        super().rollback(session, pos)
        if self.rb and n > 0:
            time.sleep(self.rb * n)
