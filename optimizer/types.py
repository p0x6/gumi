"""Shared contract, version 2.  Plain data, no decisions, no I/O.  Change only by agreement: DESIGN.md
section 2 says what each field protects against."""
from dataclasses import dataclass, field
from typing import Optional

SCHEMA = 2

# Health, spelled as the failure detector spells it (node/guminode/health.py NAMES).  Anything else is
# kept as it came and treated as unsafe: no new load, no change while such a Mac computes.
HEALTHY, SUSPECT, PROBABLY_GONE, GONE = "healthy", "suspect", "probably gone", "gone"
HEALTH = (HEALTHY, SUSPECT, PROBABLY_GONE, GONE)

COORDINATOR, SELF = "coordinator", "self"       # who took a measurement
EVERYTHING = ((0, 1 << 30),)                    # have_ranges of a Mac with every file


@dataclass(frozen=True)
class Measure:
    value: Optional[float]          # None = not measured
    age_s: float = 0.0
    n: int = 0
    source: str = SELF              # self: the Mac's own word.  It can make a Mac look slower, never faster


@dataclass(frozen=True)
class NodeState:
    id: str
    local: bool = False             # the coordinator's own Mac
    connected: bool = True
    budget_bytes: int = 0           # what the owner guard offers in total, including what we hold
    guard_stage: int = 0
    ms_per_layer: Measure = Measure(None)       # with the Mac to ourselves
    slowdown: Measure = Measure(None)           # current / that, 1.0 = undisturbed.  By the coordinator's clock
                                                # it contains the pacing wait; by the Mac's own it does not
    rtt_ms: Measure = Measure(None)             # to the coordinator, 0 if local
    owner_gpu: Measure = Measure(None)          # 0..1 share of the GPU others WANT (the pacer's demand), not
                                                # what they get beside us
    leave_rate_per_h: Measure = Measure(None)   # unwarned departures
    health: str = HEALTHY           # one of HEALTH
    route_level: int = 0
    have_ranges: Optional[tuple] = None         # layers on disk ((a, b), ...), EVERYTHING, or None = unknown
    pace_share: Measure = Measure(None)         # 0..1 of the time our steps may run; None = not paced or unknown
    take_work: bool = True          # False: refuses new conversations
    step_hot_ms: Measure = Measure(None)        # the Mac's own clock: one step over all its layers, only steps
                                                # that started without an idle gap, without the pacing wait;
                                                # the median of the last 20 s
    slow_start_ms: Measure = Measure(None)      # how much slower a step gets, at most, because the GPU had idled;
                                                # learned by the coordinator (learn.py), different for every Mac


@dataclass(frozen=True)
class SliceState:
    node: str
    a: int
    b: int
    role: str = "primary"           # primary | standby (computes along) | spare (holds the weights)
    model: str = ""                 # "" = the only one
    chain: str = ""
    state: str = field(default="ready", compare=False)      # loading | ready | serving | draining.  Not part of
                                                            # an arrangement, so it does not count in ==


@dataclass(frozen=True)
class ModelState:
    id: str
    n_layers: int
    layer_bytes: tuple              # weights per layer
    recurrent: tuple                # bool per layer
    recurrent_state_bytes: int = 0  # per recurrent layer, fixed
    kv_bytes_per_token: int = 0     # per attention layer
    embed_bytes: int = 0            # on the Mac with the first layer
    norm_bytes: int = 0             # these two on the Mac with the last
    head_bytes: int = 0


@dataclass(frozen=True)
class Demand:
    active: float = 0.0             # smoothed conversations running
    context_tokens: float = 0.0     # mean context held per conversation
    min_route_level: int = 0
    model: str = ""                 # "" = the only one


@dataclass(frozen=True)
class Change:
    """A structural change in flight."""
    kind: str
    since: float = 0.0
    epoch: int = 0                  # the epoch it leads to


@dataclass(frozen=True)
class Snapshot:
    t: float                        # seconds, supplied by the caller
    models: tuple                   # ModelState..., one today
    nodes: tuple                    # NodeState...
    slices: tuple                   # SliceState..., primaries in chain order
    demands: tuple = (Demand(),)    # one per model, same order
    change: Optional[Change] = None
    recovering: tuple = ()          # Macs whose loss is still being dealt with
    epoch: int = 0                  # raised by the coordinator with every arrangement
    schema: int = SCHEMA

    model = property(lambda self: self.models[0])
    demand = property(lambda self: self.demands[0])


@dataclass(frozen=True)
class Action:
    kind: str                       # none | shift | warm_spare | drop_spare | use_spare | rebuild | download
    slices: tuple = ()              # the full arrangement after the action (download: the one it would allow)
    moved_layers: int = 0
    base_epoch: int = -1            # epoch of the picture it was decided on; another one now: refuse it
    giver: str = ""                 # shift only: layers [lo, hi) go from giver to receiver
    receiver: str = ""
    lo: int = 0
    hi: int = 0
    load_first: bool = False        # rebuild only: every Mac loads what it lacks while the old chain serves, then the
                                    # chain is switched between two steps.  Needs room for old and new together


@dataclass(frozen=True)
class Outcome:
    """What became of the last proposal.  Only "refused" and "failed" say anything against it."""
    base_epoch: int                 # Action.base_epoch of that proposal
    result: str                     # applied | refused | failed | not_attempted (log-only mode)
    reason: str = ""


@dataclass(frozen=True)
class Scored:
    action: Action
    score: float                    # tokens over the horizon, net of price
    rate_before: float              # delivered tokens/s
    rate_after: float
    price: float
    why: str = ""


@dataclass(frozen=True)
class Decision:
    t: float
    action: Action
    reason: str                     # one plain sentence
    chosen: Optional[Scored] = None
    alternatives: tuple = ()        # Scored..., best first
    rejected: dict = field(default_factory=dict)    # hard rule -> how many Macs it kept out.  Not which: kept
                                                    # over days that would be a record of their owners
    repeated: bool = False          # the same proposal as last time, still not carried out: log it once
    schema: int = SCHEMA


# Policy interface, implemented by optimizer.engine.Optimizer and by the simulator's baselines:
#     class Policy:  def decide(self, snap: Snapshot, last: Optional[Outcome] = None) -> Decision
