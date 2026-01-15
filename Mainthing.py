
#!/usr/bin/env python3
"""
NEXUS v11 SEGMENTED DOMINANT + ADVANCED SELF-PLAY (HARDENED v2)

Improvements added:
1) Two-pass expert evaluation:
   - Pass 1: base experts compute fresh last_opp_dist
   - Pass 2: Iocaine/meta experts read base last_opp_dist (no stale dependence)

2) EXP3 log-weight clipping:
   - Prevents experts becoming "effectively dead" for too long
   - Speeds adaptation after regime changes

3) Nash hysteresis / lock:
   - Requires sustained high entropy (streak) before entering Nash
   - Once entered, stays for N rounds (prevents oscillation)

Modes:
- Interactive human play (default)
- Selfplay with opponent zoo + SQLite logging
- Benchmark suite

Dependencies:
  pip install rich numpy

Examples:
  python nexus_v11_selfplay_v2.py
  python nexus_v11_selfplay_v2.py --selfplay --opponent switcher --rounds 200000 --store-rounds 1
  python nexus_v11_selfplay_v2.py --benchmark --rounds 50000 --runs 5 --store-rounds 0
"""

import time
import json
import math
import sqlite3
import random
import argparse
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from collections import Counter, defaultdict, deque

import numpy as np
from rich.console import Console
from rich.layout import Layout
from rich.panel import Panel
from rich.table import Table
from rich.live import Live
from rich.progress import Progress, BarColumn, TextColumn, TimeElapsedColumn, TimeRemainingColumn


# ----------------------------
# Core constants / helpers
# ----------------------------
MOVES = ["R", "P", "S"]
BEATS = {"R": "S", "P": "R", "S": "P"}
LOSES_TO = {"R": "P", "P": "S", "S": "R"}


def payoff(ai: str, opp: str) -> float:
    if BEATS[ai] == opp:
        return 1.0
    if LOSES_TO[ai] == opp:
        return -1.0
    return 0.0


def reward01(ai: str, opp: str) -> float:
    # payoff (-1,0,+1) -> reward (0,0.5,1)
    return (payoff(ai, opp) + 1.0) / 2.0


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def uniform_policy() -> Dict[str, float]:
    return {m: 1.0 / 3.0 for m in MOVES}


def normalize_dist(d: Dict[str, float], eps: float = 1e-12) -> Dict[str, float]:
    # Defensive normalization with epsilon
    s = float(sum(d.values()))
    if s <= eps:
        return uniform_policy()
    return {k: v / s for k, v in d.items()}


def softmax(values: Dict[str, float], temp: float = 4.0) -> Dict[str, float]:
    # numerically stable: subtract max
    t = max(1e-6, float(temp))
    mx = max(values.values())
    exps = {k: math.exp((v - mx) * t) for k, v in values.items()}
    return normalize_dist(exps)


def expected_values_from_opp_dist(opp_dist: Dict[str, float]) -> Dict[str, float]:
    return {a: sum(opp_dist[o] * payoff(a, o) for o in MOVES) for a in MOVES}


def best_response_policy(opp_dist: Dict[str, float], temp: float = 4.0) -> Dict[str, float]:
    return softmax(expected_values_from_opp_dist(opp_dist), temp=temp)


def blend_dists(short: Dict[str, float], long: Dict[str, float], g_long: float) -> Dict[str, float]:
    g = clamp(g_long, 0.0, 1.0)
    return normalize_dist({m: (1 - g) * short[m] + g * long[m] for m in MOVES})


def l1_dist(p: Dict[str, float], q: Dict[str, float]) -> float:
    return 0.5 * sum(abs(p[m] - q[m]) for m in MOVES)


def _bar(v: float, width: int = 18) -> str:
    v = clamp(v, 0.0, 1.0)
    filled = int(round(v * width))
    return "█" * filled + " " * (width - filled)


# ----------------------------
# SQLite persistence + logging
# ----------------------------
class NexusDatabase:
    def __init__(self, db_path: str = "nexus_memory.db"):
        self.conn = sqlite3.connect(db_path)
        self.cursor = self.conn.cursor()
        self.cursor.execute(
            """CREATE TABLE IF NOT EXISTS profiles
               (id TEXT PRIMARY KEY, data TEXT, last_seen REAL)"""
        )
        # Selfplay logs
        self.cursor.execute(
            """CREATE TABLE IF NOT EXISTS selfplay_runs (
                run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_ts REAL,
                profile_id TEXT,
                opponent TEXT,
                rounds INTEGER,
                seed INTEGER,
                store_rounds INTEGER,
                config_json TEXT
            )"""
        )
        self.cursor.execute(
            """CREATE TABLE IF NOT EXISTS selfplay_rounds (
                run_id INTEGER,
                round_idx INTEGER,
                ai_move TEXT,
                opp_move TEXT,
                outcome TEXT,
                payoff REAL,
                entropy REAL,
                stability REAL,
                nash_lock INTEGER,
                seg_id INTEGER,
                seg_rounds INTEGER,
                chosen_expert TEXT,
                chosen_p REAL,
                logic TEXT
            )"""
        )
        self.conn.commit()

    def save_profile(self, profile_id: str, data: dict):
        self.cursor.execute(
            "REPLACE INTO profiles VALUES (?, ?, ?)",
            (profile_id, json.dumps(data), time.time()),
        )
        self.conn.commit()

    def load_profile(self, profile_id: str) -> Optional[dict]:
        self.cursor.execute("SELECT data FROM profiles WHERE id=?", (profile_id,))
        row = self.cursor.fetchone()
        return json.loads(row[0]) if row else None

    def create_run(self, profile_id: str, opponent: str, rounds: int, seed: int, store_rounds: int, cfg: dict) -> int:
        self.cursor.execute(
            "INSERT INTO selfplay_runs (created_ts, profile_id, opponent, rounds, seed, store_rounds, config_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (time.time(), profile_id, opponent, int(rounds), int(seed), int(store_rounds), json.dumps(cfg)),
        )
        self.conn.commit()
        return int(self.cursor.lastrowid)

    def log_round_batch(self, rows: List[tuple]):
        self.cursor.executemany(
            """INSERT INTO selfplay_rounds
               (run_id, round_idx, ai_move, opp_move, outcome, payoff, entropy, stability, nash_lock, seg_id, seg_rounds, chosen_expert, chosen_p, logic)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            rows
        )
        self.conn.commit()


# ----------------------------
# Decayed transition counts
# ----------------------------
def _make_move_counter() -> Dict[str, float]:
    return {m: 0.0 for m in MOVES}


class DecayedCounts:
    def __init__(self, decay: float):
        self.decay = float(decay)
        self.table: Dict[str, Dict[str, float]] = defaultdict(_make_move_counter)

    def set_decay(self, decay: float):
        self.decay = clamp(float(decay), 0.80, 0.99999)

    def _touch(self, state: str):
        ctr = self.table[state]
        for m in MOVES:
            ctr[m] *= self.decay

    def observe(self, state: str, move: str, weight: float = 1.0):
        self._touch(state)
        self.table[state][move] += float(weight)

    def total(self, state: str) -> float:
        return float(sum(self.table[state].values()))

    def dist(self, state: str, alpha: float) -> Dict[str, float]:
        ctr = self.table[state]
        total = sum(ctr.values())
        denom = total + 3.0 * alpha
        if denom <= 0:
            return uniform_policy()
        return {m: (ctr[m] + alpha) / denom for m in MOVES}

    def to_jsonable(self) -> Dict[str, Dict[str, float]]:
        return {s: dict(v) for s, v in self.table.items()}

    def from_jsonable(self, payload: Dict[str, Dict[str, float]]):
        self.table = defaultdict(_make_move_counter)
        for s, ctr in payload.items():
            self.table[s] = {m: float(ctr.get(m, 0.0)) for m in MOVES}


@dataclass
class MemoryPack:
    m1: DecayedCounts
    m2: DecayedCounts
    m3: DecayedCounts
    react_my_last: DecayedCounts
    by_outcome: DecayedCounts


@dataclass
class SegmentState:
    seg_id: int = 0
    seg_rounds: int = 0
    seg_reason: str = "BOOT"
    reset_cooldown: int = 0
    log_w: Optional[Dict[str, float]] = None
    last_probs: Optional[List[float]] = None
    last_chosen_expert: str = ""
    last_chosen_p: float = 0.0


# ----------------------------
# Experts
# ----------------------------
class ExpertBase:
    def __init__(self, name: str):
        self.name = name
        self.last_policy: Dict[str, float] = uniform_policy()
        self.last_opp_dist: Dict[str, float] = uniform_policy()
        self.last_note: str = ""

    def policy(self, engine: "NexusV11") -> Dict[str, float]:
        raise NotImplementedError


class MarkovExpert(ExpertBase):
    def __init__(self, name: str, depth: int):
        super().__init__(name)
        self.depth = int(depth)

    def policy(self, engine: "NexusV11") -> Dict[str, float]:
        opp = list(engine.opp_history)
        a = engine.cfg.alpha_smooth
        g_long = engine.last_stability

        opp_dist = uniform_policy()
        note = "No ctx"

        if self.depth == 1 and len(opp) >= 1:
            s = opp[-1]
            short = engine.short_mem.m1.dist(s, a)
            long = engine.long_mem.m1.dist(s, a)
            blended = blend_dists(short, long, g_long)
            t = engine.short_mem.m1.total(s) + engine.long_mem.m1.total(s)
            r = clamp(t / engine.cfg.markov_reliability_count, 0.0, 1.0)
            opp_dist = normalize_dist({m: r * blended[m] + (1 - r) / 3.0 for m in MOVES})
            note = f"S={s} N={t:.1f}"

        elif self.depth == 2 and len(opp) >= 2:
            s2 = f"{opp[-2]}{opp[-1]}"
            short2 = engine.short_mem.m2.dist(s2, a)
            long2 = engine.long_mem.m2.dist(s2, a)
            base = blend_dists(short2, long2, g_long)

            s1 = opp[-1]
            short1 = engine.short_mem.m1.dist(s1, a)
            long1 = engine.long_mem.m1.dist(s1, a)
            back = blend_dists(short1, long1, g_long)

            t = engine.short_mem.m2.total(s2) + engine.long_mem.m2.total(s2)
            r = clamp(t / engine.cfg.markov_reliability_count, 0.0, 1.0)
            opp_dist = normalize_dist({m: r * base[m] + (1 - r) * back[m] for m in MOVES})
            note = f"S={s2} N={t:.1f}"

        elif self.depth == 3 and len(opp) >= 3:
            s3 = f"{opp[-3]}{opp[-2]}{opp[-1]}"
            short3 = engine.short_mem.m3.dist(s3, a)
            long3 = engine.long_mem.m3.dist(s3, a)
            base = blend_dists(short3, long3, g_long)

            s2 = f"{opp[-2]}{opp[-1]}"
            short2 = engine.short_mem.m2.dist(s2, a)
            long2 = engine.long_mem.m2.dist(s2, a)
            back = blend_dists(short2, long2, g_long)

            t = engine.short_mem.m3.total(s3) + engine.long_mem.m3.total(s3)
            r = clamp(t / engine.cfg.markov_reliability_count, 0.0, 1.0)
            opp_dist = normalize_dist({m: r * base[m] + (1 - r) * back[m] for m in MOVES})
            note = f"S={s3} N={t:.1f}"

        self.last_opp_dist = opp_dist
        self.last_note = note
        self.last_policy = best_response_policy(opp_dist, temp=engine.cfg.policy_temp)
        return self.last_policy


class FrequencyExpert(ExpertBase):
    def __init__(self, name: str, window: int):
        super().__init__(name)
        self.window = int(window)

    def policy(self, engine: "NexusV11") -> Dict[str, float]:
        window = list(engine.opp_history)[-self.window:]
        a = engine.cfg.alpha_smooth
        if not window:
            opp_dist = uniform_policy()
            self.last_note = "Empty"
        else:
            ctr = Counter(window)
            n = len(window)
            opp_dist = {m: (ctr.get(m, 0) + a) / (n + 3 * a) for m in MOVES}
            self.last_note = f"N={n}"
        self.last_opp_dist = normalize_dist(opp_dist)
        self.last_policy = best_response_policy(self.last_opp_dist, temp=engine.cfg.policy_temp)
        return self.last_policy


class ReactionExpert(ExpertBase):
    def __init__(self):
        super().__init__("ReactToMyLast")

    def policy(self, engine: "NexusV11") -> Dict[str, float]:
        a = engine.cfg.alpha_smooth
        g_long = engine.last_stability
        if len(engine.my_history) < 1:
            opp_dist = uniform_policy()
            self.last_note = "No my_prev"
        else:
            s = engine.my_history[-1]
            short = engine.short_mem.react_my_last.dist(s, a)
            long = engine.long_mem.react_my_last.dist(s, a)
            opp_dist = blend_dists(short, long, g_long)
            self.last_note = f"my_prev={s}"
        self.last_opp_dist = normalize_dist(opp_dist)
        self.last_policy = best_response_policy(self.last_opp_dist, temp=engine.cfg.policy_temp)
        return self.last_policy


class OutcomeExpert(ExpertBase):
    def __init__(self):
        super().__init__("OutcomeCond")

    def policy(self, engine: "NexusV11") -> Dict[str, float]:
        a = engine.cfg.alpha_smooth
        g_long = engine.last_stability
        if len(engine.outcome_history) < 1:
            opp_dist = uniform_policy()
            self.last_note = "No out"
        else:
            s = engine.outcome_history[-1]
            short = engine.short_mem.by_outcome.dist(s, a)
            long = engine.long_mem.by_outcome.dist(s, a)
            opp_dist = blend_dists(short, long, g_long)
            self.last_note = f"prev={s}"
        self.last_opp_dist = normalize_dist(opp_dist)
        self.last_policy = best_response_policy(self.last_opp_dist, temp=engine.cfg.policy_temp)
        return self.last_policy


class RepeatLastExpert(ExpertBase):
    def __init__(self):
        super().__init__("RepeatLast")

    def policy(self, engine: "NexusV11") -> Dict[str, float]:
        if len(engine.opp_history) < 1:
            opp_dist = uniform_policy()
            self.last_note = "Empty"
        else:
            last = engine.opp_history[-1]
            opp_dist = {m: 0.1 for m in MOVES}
            opp_dist[last] = 0.8
            opp_dist = normalize_dist(opp_dist)
            self.last_note = f"last={last}"
        self.last_opp_dist = opp_dist
        self.last_policy = best_response_policy(opp_dist, temp=engine.cfg.policy_temp)
        return self.last_policy


class CycleExpert(ExpertBase):
    def __init__(self, max_len: int = 5):
        super().__init__("CycleDetector")
        self.max_len = int(max_len)

    def policy(self, engine: "NexusV11") -> Dict[str, float]:
        h = list(engine.opp_history)
        if len(h) < 6:
            opp_dist = uniform_policy()
            self.last_note = "Short"
        else:
            pred = None
            chosen = None
            for L in range(2, self.max_len + 1):
                if len(h) < 2 * L + 1:
                    continue
                tail = h[-L:]
                prev = h[-2 * L:-L]
                if tail == prev:
                    pred = tail[0]
                    chosen = L
                    break
            if pred is None:
                opp_dist = uniform_policy()
                self.last_note = "None"
            else:
                opp_dist = {m: 0.07 for m in MOVES}
                opp_dist[pred] = 0.86
                opp_dist = normalize_dist(opp_dist)
                self.last_note = f"L={chosen} pred={pred}"
        self.last_opp_dist = opp_dist
        self.last_policy = best_response_policy(opp_dist, temp=engine.cfg.policy_temp)
        return self.last_policy


class IocaineMetaExpert(ExpertBase):
    """
    Meta/meta-meta expert that reads BASE expert distributions.
    With two-pass evaluation, base.last_opp_dist is guaranteed fresh for this round.
    """
    def __init__(self, name: str, base_expert_name: str, depth: int):
        super().__init__(name)
        self.base_name = base_expert_name
        self.depth = int(depth)

    def policy(self, engine: "NexusV11") -> Dict[str, float]:
        base = engine.expert_map.get(self.base_name)
        if base is None:
            opp_dist = uniform_policy()
            self.last_note = "Base missing"
        else:
            base_opp = base.last_opp_dist or uniform_policy()
            br = best_response_policy(base_opp, temp=engine.cfg.policy_temp)
            a0 = max(br, key=br.get)

            if self.depth == 1:
                pred = LOSES_TO[a0]
                self.last_note = f"D1 vs {self.base_name}"
            else:
                pred = LOSES_TO[LOSES_TO[LOSES_TO[a0]]]
                self.last_note = f"D2 vs {self.base_name}"

            opp_dist = {m: 0.10 for m in MOVES}
            opp_dist[pred] = 0.80
            opp_dist = normalize_dist(opp_dist)

        self.last_opp_dist = opp_dist
        self.last_policy = best_response_policy(opp_dist, temp=engine.cfg.policy_temp)
        return self.last_policy


# ----------------------------
# Config
# ----------------------------
@dataclass
class EngineConfig:
    # EXP3
    gamma: float = 0.12
    eta: float = 0.30
    weight_decay: float = 0.996

    # NEW: weight clipping (prevents dead experts)
    logw_clip_abs: float = 8.0          # clamp each log_w to [-abs, +abs]
    logw_clip_span: float = 10.0        # also clamp (max-min) span to <= this

    # Entropy guard + hysteresis
    entropy_window: int = 15
    entropy_threshold: float = 1.55

    # NEW: hysteresis parameters
    nash_trigger_streak: int = 3        # require sustained high entropy for this many rounds
    nash_lock_rounds: int = 8           # once triggered, stay Nash for N rounds

    # Smoothing & Markov reliability
    alpha_smooth: float = 0.5
    markov_reliability_count: float = 4.0

    # Dual memory
    short_decay: float = 0.965
    long_decay: float = 0.995

    # Policy sharpness
    policy_temp: float = 4.0

    # Startup scouting
    startup_rounds: int = 6
    startup_gamma: float = 0.35

    # Stability gating
    stability_short: int = 30
    stability_long: int = 150
    stability_strength: float = 0.60

    # Segmentation triggers
    seg_min_rounds: int = 12
    seg_shift_window_short: int = 15
    seg_shift_window_long: int = 60
    seg_shift_threshold: float = 0.22
    seg_perf_window: int = 20
    seg_perf_threshold: float = -0.15
    seg_cooldown_rounds: int = 10

    # Reset explore boost after segment change
    reset_explore_boost: float = 0.22

    # Autosave interval (human play)
    autosave_every: int = 20


# ----------------------------
# Engine v11
# ----------------------------
class NexusV11:
    def __init__(self, profile_id: str, db: NexusDatabase, cfg: EngineConfig):
        self.profile_id = profile_id
        self.db = db
        self.cfg = cfg

        self.mode = "auto"  # auto/stable/adaptive

        self.opp_history = deque(maxlen=1400)
        self.my_history = deque(maxlen=1400)
        self.outcome_history = deque(maxlen=1400)
        self.ai_payoffs = deque(maxlen=500)

        self.long_mem = MemoryPack(
            m1=DecayedCounts(cfg.long_decay),
            m2=DecayedCounts(cfg.long_decay),
            m3=DecayedCounts(cfg.long_decay),
            react_my_last=DecayedCounts(cfg.long_decay),
            by_outcome=DecayedCounts(cfg.long_decay),
        )
        self.short_mem = MemoryPack(
            m1=DecayedCounts(cfg.short_decay),
            m2=DecayedCounts(cfg.short_decay),
            m3=DecayedCounts(cfg.short_decay),
            react_my_last=DecayedCounts(cfg.short_decay),
            by_outcome=DecayedCounts(cfg.short_decay),
        )

        self.seg = SegmentState(seg_id=0, seg_rounds=0, seg_reason="BOOT", reset_cooldown=0)
        self.last_stability = 0.0
        self.safe_mode = False

        # NEW: Nash hysteresis state
        self.nash_lock = 0
        self.entropy_high_streak = 0

        # Base experts + meta experts (explicit separation)
        self.base_experts: List[ExpertBase] = [
            MarkovExpert("Markov1", 1),
            MarkovExpert("Markov2", 2),
            MarkovExpert("Markov3", 3),
            FrequencyExpert("Freq_10", 10),
            FrequencyExpert("Freq_25", 25),
            ReactionExpert(),
            OutcomeExpert(),
            RepeatLastExpe
