"""Every weight and threshold of the optimizer: name, default, unit, basis and reason.

basis: "measured" (from the real Macs), "derived" (arithmetic on measured values), "code" (copied
from a constant elsewhere in this repository), "policy" (a choice) or "guess" (nobody has measured
it; it leans to the side that makes the optimizer act less).
Override with Config(name=value).  Unknown names are an error, so a typo cannot pass silently.
"""

SPEC = (
    # --- goal and hysteresis -------------------------------------------------------------------
    ("horizon_s", 900.0, "s", "policy", "how long a new arrangement is assumed to last; a disturbance shorter than this is over-valued"),
    ("min_gain", 0.05, "fraction of tokens over the horizon", "policy", "a shift, switch or rebuild must gain more than this; speed measurements move by a few percent on their own"),
    ("second_look", 2.0, "ratio", "policy", "min_gain is this much higher while nothing has changed since our last move: gains near the limit pass it sooner or later by noise alone"),
    ("news_speed", 1.25, "ratio", "policy", "a Mac whose speed or link time (above default_rtt_ms) differs by more than this from then has changed"),
    ("news_demand", 1.5, "ratio", "policy", "the same for the number of conversations"),
    ("min_gain_spare", 0.001, "fraction of tokens over the horizon", "policy", "spares pay in rare pauses avoided, so their gain is small but does not depend on noisy speeds"),
    ("hold_s", 25.0, "s", "policy", "the gain must be there at every decision for this long; a 20 s burst and one decision more.  Speeds show a change 4 s after it begins and 4 s after it ends (recent_s), so a burst looks no longer than it is"),
    ("hold_max_s", 45.0, "s", "policy", "where gains keep vanishing by themselves the hold grows, but only to this: 60 s target minus 10 s of measuring and one decision"),
    ("lapse_factor", 1.25, "ratio", "policy", "a gain must outlast the longest recent one that vanished by itself by this much"),
    ("lapse_memory_s", 3600.0, "s", "policy", "how long such a vanished gain, and the time a move paid, are remembered"),
    ("paid_min", 2, "count", "policy", "from this many remembered moves on, the median time they paid is what the next one is expected to pay"),
    ("fine_hold_s", 300.0, "s", "policy", "a correction within that uncertainty, and any further move while nothing has changed since our last one, must be asked for this long, until the noise has averaged out"),
    ("hold_gap_s", 30.0, "s", "policy", "decisions further apart than this do not prove that a gain held in between"),
    ("cooldown_s", 120.0, "s", "policy", "rest after any structural change, so its effect is measured before the next"),
    ("refused_wait_s", 120.0, "s", "policy", "a proposal that was not carried out is not repeated for this long, then twice as long each time"),
    # --- unmeasured values (pessimistic) -------------------------------------------------------
    ("default_ms_per_layer", 1.0, "ms", "guess", "about twice the slower of the two measured Macs (0.49)"),
    ("default_slowdown", 1.2, "ratio", "guess", "a Mac whose present load is unknown is assumed to be somewhat busy"),
    ("default_rtt_ms", 10.0, "ms", "guess", "worse than the measured Wi-Fi link (7.3)"),
    ("default_leave_per_h", 0.5, "1/h", "guess", "one unwarned departure every two hours for a Mac across the network"),
    ("default_leave_local_per_h", 0.0, "1/h", "policy", "when the coordinator's own Mac leaves, no arrangement helps"),
    ("slowdown_stale_s", 120.0, "s", "guess", "a slowdown older than this says nothing about now"),
    ("min_samples", 3, "count", "policy", "a slowdown, share or link time from fewer samples than this (but more than 0) counts as unmeasured; 0 means the caller gave no count; the idle speed is exempt, one benchmark is a measurement"),
    # --- queueing model ------------------------------------------------------------------------
    ("step_delay_ms", 0.0, "ms", "guess", "work per token outside slices and links; not separable from the recorded data"),
    ("default_slow_start_ms", 5.0, "ms", "guess", "how much slower a step gets at most after its GPU idled, until any Mac of the group has shown it"),
    ("slow_start_half_ms", 20.0, "ms", "guess", "half of that after idling for this long; the size is learned with this shape, so an error here mostly cancels"),
    ("hint_slack", 0.10, "fraction", "policy", "a Mac's own step time counts only if it is slower than what the coordinator sees by more than this; two noisy figures would otherwise always give the worse one"),
    ("least_share", 0.1, "0..1", "guess", "however busy the owner is, this much of the GPU is left to us"),
    ("paced_below", 0.95, "0..1", "policy", "a Mac whose pacer leaves us less than this gets no new layers"),
    ("knee", 20.0, "exponent", "derived", "rounding between the two limits of the rate; event simulation with 5% noise"),
    ("idle_active", 0.05, "conversations", "policy", "fewer than this is nobody: a change now interrupts no one"),
    ("usual_tau_s", 3600.0, "s", "guess", "while nobody is there, plan for the average number of conversations over about this long"),
    # --- pauses --------------------------------------------------------------------------------
    ("pause_with_spare_s", 4.0, "s", "guess", "3 s until probably_gone (health.py) plus about 1 s of replay"),
    ("pause_no_spare_s", 35.0, "s", "guess", "15 s grace (health.py) + 15 s cold load + about 5 s to plan and replay"),
    ("pause_ok_s", 2.0, "s", "guess", "a pause up to this long costs its length; a longer one costs more per second, in proportion: one stall of 20 s is worse than twenty of 1 s"),
    # --- owner ---------------------------------------------------------------------------------
    ("owner_weight", 10.0, "tokens/s", "guess", "what we would give up to stop occupying one GPU fully wanted by its owner"),
    ("stage_owner_share", 1.0, "0..1", "policy", "at guard stage > 0 the owner is taken to want the whole GPU"),
    ("leaving_stage", 2, "guard stage", "code", "from this stage on the Mac is saying goodbye; its layers must go elsewhere"),
    ("unloaded_stage", 3, "guard stage", "code", "from this stage on the guard has unloaded the weights (guard/INTEGRATION.md)"),
    # --- memory --------------------------------------------------------------------------------
    ("memory_margin", 1.05, "ratio", "code", "plan.MARGIN: weights plus 5% for state and scratch"),
    ("scratch_frac", 0.01, "fraction of weights", "guess", "scratch left when the conversations' state alone outgrows the 5%"),
    ("memory_conversations", 4, "conversations", "code", "room is always kept for this many (GUMI_MAX_CONVERSATIONS)"),
    ("gain_headroom", 1.01, "ratio", "guess", "a Mac that receives layers must fit them with 1% to spare on top of memory_margin; budgets flicker by a few tens of MB, and a lasting shortage of margin costs one move, not an eviction"),
    ("max_slices_per_node", 2, "count", "code", "worker slots per Mac (plan.NodeView.slots)"),
    # --- prices --------------------------------------------------------------------------------
    ("load_bytes_per_s", 0.73e9, "bytes/s", "derived", "20 layers of 0.55 GB in about 15 s, cold"),
    ("load_interference", 0.1, "fraction of rate", "guess", "speed lost while a Mac of the chain reads weights"),
    ("state_bytes_per_s", 30e6, "bytes/s", "guess", "state hand-off over ordinary Wi-Fi; the snapshot has no bandwidth"),
    ("switch_s", 1.0, "s", "guess", "fixed pause of any hand-off"),
    ("replay_tokens_per_s", 1000.0, "tokens/s", "guess", "how fast a lost context is computed again; 23-token prompts were measured at about 400, long ones are cheaper per token"),
    ("spare_hold_per_gb", 0.00005, "fraction of rate per GB", "guess", "memory held costs its owner a little; an 11 GB spare pays from about one departure in 16 h"),
    # --- search bounds -------------------------------------------------------------------------
    ("pictures", 5, "count", "policy", "a move is chosen on the medians of this many snapshots; two wild ones in a row do no harm, and at 5 s apart they lie within hold_s"),
    ("tie", 0.02, "fraction of tokens over the horizon", "derived", "moves this close cannot be told apart with speeds known to 3%; the one that moves fewest layers is taken"),
    ("fine_layers", 1, "layers", "derived", "speeds are known to about 3% each, which places a cut only to within one layer"),
    ("max_shift", 8, "layers", "policy", "largest single move of one cut"),
    ("rebuild_pool", 7, "Macs", "policy", "all subsets of this many promising Macs are tried (2^7)"),
    ("refine_top", 3, "chains", "policy", "the best rebuilds get their cuts improved step by step"),
    ("spare_hosts", 2, "Macs", "policy", "hosts tried for each slice's spare"),
    ("alternatives", 3, "count", "policy", "runners-up recorded in a Decision"),
    # --- learning ------------------------------------------------------------------------------
    ("recent_s", 7.0, "s", "policy", "window of the present speed: three or four samples, so that one wild one does no harm.  Its median flips after half of it, so a longer one only adds to the reaction time: outlasting bursts is the job of hold_s, averaging that of `pictures`"),
    ("recent_min", 3, "samples", "policy", "fewer than this in the window: reach back to the last 3"),
    ("block_s", 30.0, "s", "policy", "length of one block; the baseline is built from block medians"),
    ("block_min", 5, "samples", "policy", "a block needs this many samples to count"),
    ("fast_band", 0.10, "fraction", "policy", "blocks within 10% of the fastest sustained level form the baseline"),
    ("fast_keep", 64, "blocks", "policy", "how many of them are remembered"),
    ("forget_s", 7 * 86400.0, "s", "policy", "only after a week without one fast block is the present speed accepted as the baseline"),
    ("hot_min", 3, "steps", "policy", "a sample with fewer steps that found the Mac busy says nothing about its speed"),
    ("slow_start_most_ms", 15.0, "ms", "guess", "the most a step may be slower because the GPU had idled; a Mac that takes longer than this for the first step of several is holding answers back"),
    ("fixed_share_max", 0.2, "fraction of a step", "guess", "the most of a step's time that may not depend on the number of layers"),
    ("layer_mix_tol", 0.05, "fraction", "guess", "layers are not all equally expensive"),
    ("own_load_slope", 0.0, "fraction per extra conversation", "guess", "engine time is taken per step and steps run one at a time, so our own load should not show"),
)

UNITS = {n: u for n, _, u, _, _ in SPEC}
BASIS = {n: b for n, _, _, b, _ in SPEC}
REASONS = {n: r for n, _, _, _, r in SPEC}


class Config:
    def __init__(self, **kw):
        for name, value, _, _, _ in SPEC:
            setattr(self, name, kw.pop(name, value))
        if kw:
            raise TypeError("unknown setting: %s" % ", ".join(sorted(kw)))

    def as_dict(self):
        return {n: getattr(self, n) for n, *_ in SPEC}
