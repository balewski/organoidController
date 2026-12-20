"""Closed loop of organoid and cartpole, and the choice of training patterns.

docs/train_RL_plant_modelV5_take1.tex, Sections 5 and 6.  Time advances in read
windows.  Every copy of the organoid has its own plant, episode history and
pattern values; copies leave and enter episodes at window boundaries.

Channels of the organoid: 0 and 1 are the encoders a_1 (rate f_1) and a_2
(rate f_2); the others are training units.  ``decoders`` = (j_1, j_2).
"""
from itertools import permutations

import numpy as np

NONE, RANDOM, ADAPTIVE, PAIRS, ALWAYS = 0, 1, 2, 3, 4
CONDITION_NAMES = {NONE: "none", RANDOM: "random", ADAPTIVE: "adaptive", PAIRS: "pairs", ALWAYS: "always"}
CONDITION_CODES = {v: k for k, v in CONDITION_NAMES.items()}


def plant_step(state, force, cfg):
    """One explicit Euler step of the cartpole; ``state`` (B, 4) = s, ds, theta, dtheta."""
    s, ds, th, dth = state.T
    mp, l = cfg["mass_pole_kg"], cfg["half_length_m"]
    M = cfg["mass_cart_kg"]+mp
    sin, cos = np.sin(th), np.cos(th)
    temp = (force+mp*l*dth**2*sin)/M
    ddth = (cfg["gravity"]*sin-cos*temp)/(l*(4/3-mp*cos**2/M))
    dds = temp-mp*l*ddth*cos/M
    tau = cfg["plant_step_sec"]
    return np.stack([s+tau*ds, ds+tau*dds, th+tau*dth, dth+tau*ddth], axis=1)


def encoder_rates(theta, cfg):
    """Pulse rates (Hz) of the two encoders for pole angle ``theta``; shape (B, 2)."""
    sin = np.sin(theta)
    c1, c0 = cfg["encode_scale"], cfg["encode_bias"]
    return np.stack([(c1*(c0-sin))**2, (c1*(c0+sin))**2], axis=1)


def decode(ema, counts, cfg):
    """Smoothed counts and force from the decoder counts of one window."""
    a = cfg["decode_smoothing"]
    ema = a*ema+(1-a)*counts
    action = np.clip((ema[:, 1]-ema[:, 0])/cfg["decode_normalization"], -1, 1)
    return ema, cfg["force_max_N"]*action


def random_controller(mean_count, cycles, cfg, rng):
    """Episode lengths of a controller whose decoder counts are Poisson noise.

    Returns a list with the episode lengths of each cycle.  The pause after an
    episode and the cycle limits are those of the organoid runs.
    """
    windows = int(round(cfg["cycle_sec"]*1000/cfg["read_window_ms"]))
    pause = cfg["pause_windows"]
    limit = np.deg2rad(cfg["theta_max_deg"])
    out = []
    for _ in range(cycles):
        t, lengths = 0, []
        while t < windows and len(lengths) < cfg["cycle_max_episodes"]:
            state = rng.uniform(-0.05, 0.05, size=(1, 4))
            ema = np.zeros((1, 2))
            n = 0
            while True:
                ema, force = decode(ema, rng.poisson(mean_count, size=(1, 2)), cfg)
                state = plant_step(state, force, cfg)
                n += 1
                if abs(state[0, 2]) > limit:
                    break
            t += n+pause
            if t <= windows:
                lengths.append(n)
        out.append(np.asarray(lengths))
    return out


class Trainer:
    """Values of the training patterns of one copy (Section 6.4)."""

    def __init__(self, patterns, cfg):
        self.patterns = patterns
        self.V = np.full(len(patterns), cfg["value_start"], dtype=float)
        self.T = np.zeros(len(patterns))
        self.lr, self.decay, self.floor = cfg["value_learning_rate"], cfg["value_trace_decay"], cfg["value_floor"]

    def update(self, reward, index):
        self.T *= self.decay
        if index is not None and index >= 0:
            self.T[index] += 1
        self.V += self.lr*(reward-self.V)*self.T
        np.maximum(self.V, self.floor, out=self.V)

    def draw(self, rng):
        return int(rng.choice(len(self.V), p=self.V/self.V.sum()))


class ClosedLoop:
    def __init__(self, organoid, decoders, cfg, rng, training_channels):
        self.org, self.cfg, self.rng = organoid, cfg, rng
        self.B = organoid.shape[0]
        self.decoders = np.asarray(decoders)
        self.window = int(round(cfg["read_window_ms"]/cfg["time_step_ms"]))
        self.limit = np.deg2rad(cfg["theta_max_deg"])
        self.training_channels = list(training_channels)
        self.pairs = list(permutations(self.training_channels, 2))
        self.trainers = [Trainer(self.pairs, cfg) for _ in range(self.B)]
        self.pattern_bins = cfg["training_windows"]*self.window
        gap = int(round(cfg["pattern_interval_ms"]/cfg["time_step_ms"]))
        period = int(round(1000/cfg["pattern_rate_hz"]/cfg["time_step_ms"]))
        self.gap, self.period = gap, period
        self.repeats = self.pattern_bins//period

    def schedule(self, channels):
        """Channel pulsed in each bin of the training period, or -1."""
        sched = np.full(self.pattern_bins, -1, dtype=np.int16)
        for rep in range(self.repeats):
            for k, ch in enumerate(channels):
                sched[rep*self.period+k*self.gap] = ch
        return sched

    def run_cycle(self, condition, cycle_index, log, value_log=None, trace=None):
        """One cycle for all copies.  ``condition`` (B,) of NONE, RANDOM, ADAPTIVE, PAIRS.

        NONE      no training pattern
        RANDOM    five distinct training units in random order (the paper's random condition)
        ADAPTIVE  an ordered pair drawn with probability proportional to its value
        PAIRS     an ordered pair drawn uniformly (same patterns as ADAPTIVE, no selection)
        ALWAYS    as PAIRS, but delivered after every episode, whatever the recent performance

        Appends one row per finished episode to ``log`` (a dictionary of lists)."""
        cfg, org, B, W = self.cfg, self.org, self.B, self.window
        rng = self.rng
        windows = int(round(cfg["cycle_sec"]*1000/cfg["read_window_ms"]))
        pause_windows, train_windows = cfg["pause_windows"], cfg["training_windows"]
        rows = np.arange(B)
        state = rng.uniform(-0.05, 0.05, size=(B, 4))
        playing = np.ones(B, bool)
        finished = np.zeros(B, bool)
        elapsed = np.zeros(B, np.int64)                    # windows spent in the current pause
        steps = np.zeros(B, np.int64)
        start = np.zeros(B, np.int64)
        ema = np.zeros((B, 2))
        big = 10**9
        since = np.full((B, 2), big, dtype=np.int64)
        rate = encoder_rates(state[:, 2], cfg)
        period = np.where(rate > 1e-6, np.ceil(1000/np.maximum(rate, 1e-6)/cfg["time_step_ms"]), big).astype(np.int64)
        sched = np.full((B, self.pattern_bins), -1, dtype=np.int16)
        has_pattern = np.zeros(B, bool)
        history = [[] for _ in range(B)]                   # episode lengths of this cycle
        delivered = [[] for _ in range(B)]                 # pattern index after each episode, or None
        u = np.zeros((B, org.M))
        for win in range(windows):
            counts = np.zeros((B, 2))
            training = (~playing) & (~finished) & has_pattern & (elapsed < train_windows)
            any_training = training.any()
            if any_training:
                t_rows = rows[training]
                offset = elapsed[training]*W
            any_playing = playing.any()
            for k in range(W):
                pulses = False
                if any_playing:
                    since += 1
                    fire = playing[:, None] & (since >= period)
                    if fire.any():
                        since[fire] = 0
                        u[:, :2] = fire
                        pulses = True
                if any_training:
                    ch = sched[t_rows, offset+k]
                    ok = ch >= 0
                    if ok.any():
                        u[t_rows[ok], ch[ok]] = 1
                        pulses = True
                if pulses:
                    spike = org.step(u)
                    u[:] = 0
                else:
                    spike = org.step(None)
                counts += spike[:, self.decoders]
            # ---- end of window
            if any_playing:
                new_ema, force = decode(ema, counts, cfg)
                new_state = plant_step(state, force, cfg)
                ema = np.where(playing[:, None], new_ema, ema)
                state = np.where(playing[:, None], new_state, state)
                steps += playing
                if trace is not None:
                    for b in trace["copies"]:
                        if playing[b]:
                            trace["rows"].append((cycle_index, b, win, len(history[b]), float(state[b, 2]), float(force[b]),
                                                  float(counts[b, 0]), float(counts[b, 1]), float(rate[b, 0]), float(rate[b, 1])))
                done = playing & (np.abs(state[:, 2]) > self.limit)
                rate = encoder_rates(state[:, 2], cfg)
                period = np.where(rate > 1e-6, np.ceil(1000/np.maximum(rate, 1e-6)/cfg["time_step_ms"]), big).astype(np.int64)
                mult = org.multipliers()
                for b in np.flatnonzero(done):
                    R = int(steps[b])
                    history[b].append(R)
                    h = history[b]
                    change = float(np.mean(h[-5:])-np.mean(h[-20:]))
                    cond = int(condition[b])
                    train = cond != NONE and (change <= 0 or cond == ALWAYS)
                    trainer = self.trainers[b]
                    last = delivered[b][-1] if delivered[b] else None
                    if cond == ADAPTIVE and len(delivered[b]) >= 5:
                        trainer.update(change, last)
                    index = None
                    has_pattern[b] = False
                    if train:
                        if cond == ADAPTIVE:
                            index = trainer.draw(rng)
                            sched[b] = self.schedule(self.pairs[index])
                        elif cond in (PAIRS, ALWAYS):
                            index = int(rng.integers(len(self.pairs)))
                            sched[b] = self.schedule(self.pairs[index])
                        else:
                            index = -2
                            sched[b] = self.schedule(rng.choice(self.training_channels, size=cfg["random_pattern_units"], replace=False))
                        has_pattern[b] = True
                    delivered[b].append(index)
                    log["copy"].append(b); log["cycle"].append(cycle_index); log["condition"].append(cond)
                    log["episode"].append(len(h)-1); log["length"].append(R); log["start_window"].append(int(start[b]))
                    log["end_window"].append(win); log["change"].append(change)
                    log["pattern"].append(-1 if index is None else index)
                    log["m1"].append(float(mult[b, 0])); log["m2"].append(float(mult[b, 1]))
                    log["z"].append(float(org.z[b]) if org.plastic is not None else 0.)
                    if value_log is not None and cond == ADAPTIVE and b in value_log["copies"]:
                        value_log["rows"].append((b, cycle_index, len(h)-1, win))
                        value_log["values"].append(trainer.V.astype(np.float32).copy())
                    playing[b] = False
                    elapsed[b] = -1                          # becomes 0 below: the pause starts with the next window
                    if len(h) >= cfg["cycle_max_episodes"]:
                        finished[b] = True
            paused = (~playing) & (~finished)
            elapsed[paused] += 1
            resume = paused & (elapsed >= pause_windows)
            if resume.any():
                n = int(resume.sum())
                state[resume] = rng.uniform(-0.05, 0.05, size=(n, 4))
                ema[resume] = 0
                steps[resume] = 0
                start[resume] = win+1
                since[resume] = big
                playing[resume] = True
                has_pattern[resume] = False
                rate = encoder_rates(state[:, 2], cfg)
                period = np.where(rate > 1e-6, np.ceil(1000/np.maximum(rate, 1e-6)/cfg["time_step_ms"]), big).astype(np.int64)
        return history
