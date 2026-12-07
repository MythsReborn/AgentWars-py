"""AgentWars: Isolation Arena -- V3.1 High-Win-Rate Tournament Agent (~250ms/match)."""

from __future__ import annotations

import random
import sys
import time
from typing import Any

from client import (
    BOARD_SIZE,
    BOMB_COUNTDOWNS,
    CENTRE,
    DIR_DELTAS,
    DIRECTIONS,
    Action,
    EndInfo,
    StartInfo,
    TurnState,
    move,
    place_bomb,
    run_agent,
)

tournament_state: dict[str, Any] = {
    "matches": 0,
    "wins": 0,
    "draws": 0,
    "losses": 0,
    "total_start_ns": time.perf_counter_ns(),
}

HARD_TIMEOUT_MS = 3000
SEARCH_BUDGET_MS = 10.0  # ~250-300ms total compute across a 28-turn match
MIN_WORLD_WEIGHT = 0.15
PICKUP_VALUE = 55.0

TT_EXACT = 0
TT_LOWER = 1
TT_UPPER = 2

N = BOARD_SIZE
CELLS = N * N
FULL = (1 << CELLS) - 1
WIN = 10_000
INF = float("inf")

_COL_FIRST = sum(1 << (r * N) for r in range(N))
_COL_LAST = sum(1 << (r * N + N - 1) for r in range(N))
_NOT_FIRST = FULL & ~_COL_FIRST
_NOT_LAST = FULL & ~_COL_LAST


def dil(m: int) -> int:
    return (
        m
        | ((m << 1) & _NOT_FIRST)
        | ((m >> 1) & _NOT_LAST)
        | (m << N)
        | (m >> N)
        | ((m << (N + 1)) & _NOT_FIRST)
        | ((m << (N - 1)) & _NOT_LAST)
        | ((m >> (N - 1)) & _NOT_FIRST)
        | ((m >> (N + 1)) & _NOT_LAST)
    ) & FULL


def _idx(c: Any) -> int:
    return int(c[0]) * N + int(c[1])


NEIGH: list[int] = [dil(1 << i) & ~(1 << i) for i in range(CELLS)]
ZONE: list[int] = [dil(1 << i) for i in range(CELLS)]
VISION: list[int] = []
for _i in range(CELLS):
    _r, _c = divmod(_i, N)
    _m = 0
    for _dr in range(-2, 3):
        for _dc in range(-2, 3):
            _rr, _cc = _r + _dr, _c + _dc
            if 0 <= _rr < N and 0 <= _cc < N:
                _m |= 1 << (_rr * N + _cc)
    VISION.append(_m)

DIR_OF: dict[tuple[int, int], str] = {}
for _i in range(CELLS):
    _r, _c = divmod(_i, N)
    for _d in DIRECTIONS:
        _dr, _dc = DIR_DELTAS[_d]
        _rr, _cc = _r + _dr, _c + _dc
        if 0 <= _rr < N and 0 <= _cc < N:
            DIR_OF[(_i, _rr * N + _cc)] = _d

CENTRE_I = _idx(CENTRE)
CENTRE_BIT = 1 << CENTRE_I
_CENTRE_R, _CENTRE_C = divmod(CENTRE_I, N)
CDIST: list[int] = [abs(i // N - _CENTRE_R) + abs(i % N - _CENTRE_C) for i in range(CELLS)]
CHEB_CENTRE: list[int] = [max(abs(i // N - _CENTRE_R), abs(i % N - _CENTRE_C)) for i in range(CELLS)]


def _bits(m: int) -> list[int]:
    out = []
    while m:
        lb = m & -m
        out.append(lb.bit_length() - 1)
        m ^= lb
    return out


def flood(start_mask: int, passable: int) -> int:
    reach = start_mask
    front = start_mask
    while front:
        nxt = dil(front) & passable & ~reach
        reach |= nxt
        front = nxt
    return reach


def voronoi(me: int, opp: int, free: int):
    mf = 1 << me
    of = 1 << opp
    my_reach = mf
    op_reach = of
    my_cl = op_cl = 0
    contested = 0
    my_t = op_t = 0
    rem = free
    while True:
        a = dil(mf) & rem
        b = dil(of) & rem
        ab = a | b
        if not ab:
            break
        both = a & b
        if both:
            contested |= both
            ma = a & ~both
            ob = b & ~both
        else:
            ma = a
            ob = b
        if ma:
            my_t += ma.bit_count()
            my_cl |= ma
        if ob:
            op_t += ob.bit_count()
            op_cl |= ob
        rem &= ~ab
        my_reach |= a
        op_reach |= b
        mf = a
        of = b
    return my_t, op_t, my_cl, op_cl, my_reach, op_reach, contested


def escape_ok(pos: int, other: int, blocked: int, zone: int, moves_left: int) -> bool:
    if not (zone >> pos) & 1:
        return True
    if moves_left <= 0:
        return False
    free = FULL & ~blocked & ~(1 << other)
    outside = FULL & ~zone
    reach = 1 << pos
    front = reach
    for _ in range(moves_left):
        nxt = dil(front) & free & ~reach
        if not nxt:
            return False
        if nxt & outside:
            return True
        reach |= nxt
        front = nxt
    return False


class _Timeout(Exception):
    pass


def _majority(masks: list[int]) -> int:
    n = len(masks)
    if n == 1:
        return masks[0]
    union = 0
    for m in masks:
        union |= m
    res = 0
    while union:
        lb = union & -union
        union ^= lb
        cnt = 0
        for x in masks:
            if x & lb:
                cnt += 1
        if cnt * 2 >= n:
            res |= lb
    return res


class OppTracker:
    def __init__(self, opp_start: int, rng: random.Random, count: int = 24) -> None:
        self.rng = rng
        self.count = count
        self.p: list[tuple[int, int]] = [(opp_start, 0)] * count
        self.last_seen_t = 0
        self.last_seen_pos = opp_start

    def observe_exact(self, exact: int, vision: int, t: int) -> None:
        keep: list[tuple[int, int]] = []
        any_p: list[tuple[int, int]] = []
        eb = 1 << exact
        for pos, tr in self.p:
            ntr = tr & ~vision
            if pos != exact:
                ntr |= (1 << pos) & ~vision
            any_p.append((exact, ntr))
            if pos == exact or (NEIGH[pos] & eb):
                keep.append((exact, ntr))
        src = keep if keep else any_p
        self.p = [src[i % len(src)] if len(src) < self.count else src[i] for i in range(self.count)]
        self.last_seen_t = t
        self.last_seen_pos = exact

    def step_hidden(self, known_blocked: int, vision: int, my_bit: int, t: int) -> None:
        new: list[tuple[int, int]] = []
        rng = self.rng
        for pos, tr in self.p:
            tr &= ~vision
            bl = known_blocked | tr
            cand = NEIGH[pos] & ~bl & ~vision & ~my_bit
            if not cand:
                continue
            opts = _bits(cand)
            if len(opts) == 1:
                j = opts[0]
            else:
                ws = [(NEIGH[o] & ~bl).bit_count() + 2 for o in opts]
                j = rng.choices(opts, ws)[0]
            new.append((j, tr | ((1 << pos) & ~vision)))
        if not new:
            age = max(1, t - self.last_seen_t)
            lr, lc = divmod(self.last_seen_pos, N)
            passable = FULL & ~known_blocked & ~my_bit
            opp_reach = flood(1 << self.last_seen_pos, passable)
            cells = [
                i
                for i in _bits(opp_reach & ~vision)
                if max(abs(i // N - lr), abs(i % N - lc)) <= age + 1
            ]
            if not cells:
                cells = _bits(opp_reach & ~vision) or _bits(passable & ~vision)
            if not cells:
                return
            self.p = [(rng.choice(cells), 0) for _ in range(self.count)]
            return
        while len(new) < self.count:
            new.append(rng.choice(new))
        self.p = new[: self.count]

    def clear_zone(self, zone: int) -> None:
        self.p = [(pos, tr & ~zone) for pos, tr in self.p]

    def possible_mask(self) -> int:
        m = 0
        for pos, _ in self.p:
            m |= 1 << pos
        return m

    def consensus_hidden_trails(self) -> int:
        return _majority([tr for _, tr in self.p])

    def worlds(self, exact: int | None, k: int = 2) -> list[tuple[int, int, float]]:
        if exact is not None:
            return [(exact, _majority([tr for _, tr in self.p]), 1.0)]
        groups: dict[int, list[int]] = {}
        for pos, tr in self.p:
            groups.setdefault(pos, []).append(tr)
        top = sorted(groups.items(), key=lambda kv: -len(kv[1]))[:k]
        total = float(sum(len(v) for _, v in top))
        return [(pos, _majority(trs), len(trs) / total) for pos, trs in top]


class Searcher:
    def __init__(self, obst: int) -> None:
        self.obst = obst
        self.deadline = 0
        self.nodes = 0
        self.evals = 0
        self.tt: dict[tuple[int, int, int, int, int, int, int], tuple[int, float, int]] = {}

    def _order(self, mask: int, blocked: int, occupied: int) -> list[int]:
        res = []
        free = FULL & ~blocked & ~occupied
        while mask:
            lb = mask & -mask
            j = lb.bit_length() - 1
            mask ^= lb
            res.append((-(NEIGH[j] & free).bit_count(), CDIST[j], j))
        res.sort()
        return [j for _, _, j in res]

    def evaluate(self, me: int, opp: int, blocked: int, bz: int, bt: int, t: int, pk: int = 0) -> float:
        self.evals += 1
        if bz:
            left = bt - t + 1
            okm = escape_ok(me, opp, blocked, bz, left)
            oko = escape_ok(opp, me, blocked, bz, left)
            if not okm and not oko:
                return 0.0
            if not okm:
                return -9000.0
            if not oko:
                return 9000.0
            blocked = (blocked & ~bz) | self.obst

        mb = 1 << me
        ob = 1 << opp
        free = FULL & ~blocked & ~mb & ~ob
        my_t, op_t, my_cl, op_cl, my_r, op_r, contested = voronoi(me, opp, free)

        # Separated components: exact space comparison
        if not pk and not contested and not (dil(my_r) & op_r):
            diff = my_t - op_t
            if diff > 0:
                return float(min(1800, 700 + 25 * diff))
            if diff < 0:
                return float(max(-1800, -700 + 25 * diff))
            return 0.0

        # Territory + immediate mobility
        my_mob = (NEIGH[me] & free).bit_count()
        op_mob = (NEIGH[opp] & free).bit_count()
        score = 12.0 * (my_t - op_t) + 5.0 * (my_mob - op_mob)

        # Dead-end / 1-exit bottleneck penalty (prevents self-trapping in late game)
        my_dead = 0
        tmp = my_cl
        while tmp:
            lb = tmp & -tmp
            idx = lb.bit_length() - 1
            tmp ^= lb
            if (NEIGH[idx] & (my_cl | mb)).bit_count() <= 1:
                my_dead += 1

        op_dead = 0
        tmp = op_cl
        while tmp:
            lb = tmp & -tmp
            idx = lb.bit_length() - 1
            tmp ^= lb
            if (NEIGH[idx] & (op_cl | ob)).bit_count() <= 1:
                op_dead += 1

        score -= 3.0 * (my_dead - op_dead)

        # Center & bomb pickup control
        if pk & (1 | 8):
            if me == CENTRE_I or (my_cl & CENTRE_BIT):
                score += PICKUP_VALUE if (pk & 1) else 22.0
            elif opp == CENTRE_I or (op_cl & CENTRE_BIT):
                score -= PICKUP_VALUE if (pk & 1) else 22.0
            score += 2.5 * (CHEB_CENTRE[opp] - CHEB_CENTRE[me])
        elif t <= 12:
            if my_cl & CENTRE_BIT:
                score += 6.0
            elif op_cl & CENTRE_BIT:
                score -= 6.0

        if pk & 16:
            score += PICKUP_VALUE
        if pk & 32:
            score -= PICKUP_VALUE
        return score

    def maxnode(self, me, opp, blocked, bz, bt, t, depth, alpha, beta, pk=0) -> float:
        self.nodes += 1
        if not (self.nodes & 15) and time.perf_counter_ns() > self.deadline:
            raise _Timeout
        mb = 1 << me
        ob = 1 << opp
        my_mv = NEIGH[me] & ~blocked & ~ob
        op_mv = NEIGH[opp] & ~blocked & ~mb
        if not my_mv:
            return 0.0 if not op_mv else -(WIN + depth)
        if not op_mv:
            return WIN + depth
        if depth <= 0:
            return self.evaluate(me, opp, blocked, bz, bt, t, pk)

        orig_alpha = alpha
        orig_beta = beta
        key = (me, opp, blocked, bz, bt if bz else 0, t, pk)
        hit = self.tt.get(key)
        if hit is not None and hit[0] >= depth:
            _, val, flag = hit
            if flag == TT_EXACT:
                return val
            if flag == TT_LOWER and val > alpha:
                alpha = val
            elif flag == TT_UPPER and val < beta:
                beta = val
            if alpha >= beta:
                return val

        best = -INF
        for tgt in self._order(my_mv, blocked, ob):
            v = self.reply(me, opp, tgt, False, blocked, bz, bt, t, depth, alpha, beta, op_mv, pk)
            if v > best:
                best = v
                if best > alpha:
                    alpha = best
                if alpha >= beta:
                    break

        if len(self.tt) < 60_000:
            flag = TT_UPPER if best <= orig_alpha else (TT_LOWER if best >= orig_beta else TT_EXACT)
            self.tt[key] = (depth, best, flag)
        return best

    def reply(self, me, opp, tgt, stay, blocked, bz, bt, t, depth, alpha, beta, op_mv, pk=0) -> float:
        mybit = 1 << me
        obit = 1 << opp
        worst = INF
        for om in self._order(op_mv, blocked, mybit):
            if stay:
                me2, opp2, nb = me, om, blocked | mybit | obit
            elif om == tgt:
                me2, opp2, nb = me, opp, blocked | (1 << tgt)
            else:
                me2, opp2, nb = tgt, om, blocked | mybit | obit
            nbz = bz
            pk2 = pk
            if pk & 1:
                if not stay and tgt == CENTRE_I:
                    pk2 = (pk & ~1) if om == tgt else ((pk & ~1) | 16)
                elif om == CENTRE_I:
                    pk2 = (pk & ~1) | 32
            v = None
            if bz and bt <= t:
                dm = (bz >> me2) & 1
                do = (bz >> opp2) & 1
                if dm or do:
                    v = 0.0 if (dm and do) else (-(WIN + depth) if dm else (WIN + depth))
                else:
                    nb = (nb & ~bz) | self.obst
                    nbz = 0
            if v is None:
                v = self.maxnode(
                    me2, opp2, nb, nbz, bt, t + 1, depth - 1, alpha, worst if worst < beta else beta, pk2
                )
            if v < worst:
                worst = v
                if worst <= alpha:
                    return worst
        return worst


def longest_path(pos: int, free: int, deadline_ns: int, cap: int = 600) -> int:
    best = 0
    nodes = 0
    stop = False
    free = free & ~(1 << pos)
    limit = free.bit_count()
    if limit == 0:
        return 0

    def dfs(p: int, fr: int, length: int) -> None:
        nonlocal best, nodes, stop
        if stop:
            return
        nodes += 1
        if length > best:
            best = length
            if best >= limit:
                stop = True
                return
        if nodes > cap or ((nodes & 15) == 0 and time.perf_counter_ns() > deadline_ns):
            stop = True
            return
        cand = NEIGH[p] & fr
        if not cand:
            return
        opts = []
        while cand:
            lb = cand & -cand
            j = lb.bit_length() - 1
            cand ^= lb
            opts.append(((NEIGH[j] & fr & ~lb).bit_count(), j))
        opts.sort()
        for _, j in opts:
            dfs(j, fr & ~(1 << j), length + 1)
            if stop:
                return

    dfs(pos, free, 0)
    return best


class Brain:
    fuse_off = 1

    def __init__(self, start: StartInfo, ts: dict[str, Any]) -> None:
        self.ts = ts
        self.rng = random.Random()
        self.turn_timeout_ms = min(int(start.turn_timeout_ms or HARD_TIMEOUT_MS), HARD_TIMEOUT_MS)
        self.obstacles = 0
        for c in start.obstacles:
            self.obstacles |= 1 << _idx(c)
        self.searcher = Searcher(self.obstacles)
        self.trails = 0
        self.blast_cleared = 0
        start_me = _idx(start.pos)
        start_opp = _idx(start.opp_start)
        self.observed = VISION[start_me] | self.obstacles | (1 << start_opp)
        self.tracker = OppTracker(start_opp, self.rng)
        self.prev_placed = None
        self.prev_pickup = False
        self.pickup_seen = False
        self.opp_has_bomb = False
        self.last_target = None
        self.last_t = 0
        self.last_pos = start_me
        self.pending: tuple[int, int, int] | None = None
        self.turns = 0
        self.think_ns = 0

    def _deadline(self, state: TurnState, start_ns: int) -> int:
        timeout = float(self.turn_timeout_ms)
        remaining = timeout
        dl = state.deadline_ms
        if dl and dl > 1_000_000_000_000:
            r = float(dl) - time.time() * 1000.0
            if 0.0 < r <= timeout * 1.25:
                remaining = r
        elif dl and 0 < dl <= timeout * 1.25:
            remaining = float(dl)
        margin = max(250.0, 0.25 * timeout)
        budget = min(SEARCH_BUDGET_MS, max(2.0, remaining - margin))
        return start_ns + int(budget * 1e6)

    def sync(self, state: TurnState):
        t = state.t
        me = _idx(state.pos)
        vision = VISION[me]
        self.observed |= vision
        cur = state.placed
        prev = self.prev_placed
        consecutive = t == self.last_t + 1

        new_bomb = cur is not None and (
            prev is None or prev.pos != cur.pos or prev.pt != cur.pt
        )
        mine = bool(
            new_bomb and self.pending is not None and _idx(cur.pos) == self.pending[2]
        )

        if state.pickup and not self.prev_pickup:
            self.trails &= ~CENTRE_BIT
            self.blast_cleared |= CENTRE_BIT

        if prev is not None and (
            cur is None or cur.pos != prev.pos or cur.pt != prev.pt
        ):
            zone = ZONE[_idx(prev.pos)]
            self.trails &= ~zone
            self.blast_cleared |= zone
            self.tracker.clear_zone(zone)
            self.pending = None

        vis_tr = 0
        for c in (getattr(state, "trails", None) or state.board.trails):
            i = _idx(c)
            if (vision >> i) & 1:
                vis_tr |= 1 << i
        sdk_out = 0
        for c in state.board.trails:
            b = 1 << _idx(c)
            if not (vision & b) and not (self.blast_cleared & b):
                sdk_out |= b
        self.trails = (self.trails & ~vision) | vis_tr | sdk_out
        self.observed |= self.trails

        bomb_mask = 0
        bomb_cd = None
        bomb_td = None
        if cur is not None:
            bomb_mask = 1 << _idx(cur.pos)
            bomb_cd = cur.cd
            bomb_td = int(cur.pt)
            if bomb_cd is None and self.pending is not None and _idx(cur.pos) == self.pending[2]:
                bomb_cd, bomb_td = self.pending[1], self.pending[0]

        known_blocked = self.obstacles | self.trails | bomb_mask

        if state.pickup:
            self.pickup_seen = True
        if (
            self.prev_pickup
            and not state.pickup
            and not state.has_bomb
            and me != CENTRE_I
            and self.last_target != CENTRE_I
        ):
            self.opp_has_bomb = True
        if new_bomb and not mine:
            self.opp_has_bomb = False

        exact = _idx(state.opp) if state.opp is not None else None
        inferred = None
        if exact is None and new_bomb and not mine and consecutive:
            inferred = _idx(cur.pos)
        if (
            exact is None
            and inferred is None
            and self.prev_pickup
            and not state.pickup
            and not state.has_bomb
            and me != CENTRE_I
            and self.last_target != CENTRE_I
            and not (vision & CENTRE_BIT)
            and consecutive
        ):
            inferred = CENTRE_I
        steps = max(1, t - self.last_t) if self.last_t > 0 else 1
        if exact is not None:
            self.tracker.observe_exact(exact, vision, t)
        elif inferred is not None:
            self.tracker.observe_exact(inferred, 0, t)
        else:
            for k in range(steps):
                self.tracker.step_hidden(known_blocked, vision, 1 << me, t - (steps - 1 - k))

        self.prev_placed = cur
        self.prev_pickup = bool(state.pickup)
        self.last_t = t
        self.last_pos = me
        self.last_target = None
        return me, exact, known_blocked, bomb_mask, bomb_cd, bomb_td

    def decide(self, state: TurnState) -> Action:
        start_ns = time.perf_counter_ns()
        self.turns += 1
        try:
            deadline = self._deadline(state, start_ns)
            me, exact, known_blocked, bomb_mask, bomb_cd, bomb_td = self.sync(state)
            t = state.t
            off = self.fuse_off

            bz = 0
            bt = 0
            if state.placed is not None:
                bz = ZONE[_idx(state.placed.pos)]
                if bomb_cd is not None:
                    bt = max(t, bomb_td + int(bomb_cd) + off - 1)
                else:
                    bt = max(t, int(state.placed.pt) + 2 + off - 1)

            opp_bit = (1 << exact) if exact is not None else 0
            my_moves_mask = NEIGH[me] & ~known_blocked & ~opp_bit
            all_worlds = self.tracker.worlds(exact)

            worlds = all_worlds
            if len(all_worlds) > 1:
                kept = [w for w in all_worlds if w[2] >= MIN_WORLD_WEIGHT]
                if not kept:
                    kept = [max(all_worlds, key=lambda w: w[2])]
                tot = sum(w[2] for w in kept)
                worlds = [(a, b, c / tot) for a, b, c in kept]

            future_bomb = (not self.pickup_seen) and (not state.pickup) and t <= 13
            if state.placed is not None:
                pk0 = 0
            else:
                pk0 = (
                    (1 if state.pickup else 0)
                    | (2 if state.has_bomb else 0)
                    | (4 if self.opp_has_bomb else 0)
                    | (8 if future_bomb else 0)
                )

            actions: list[tuple[str, int, int]] = []
            for j in _bits(my_moves_mask):
                actions.append(("M", j, 0))
            if state.has_bomb and state.placed is None:
                zone = ZONE[me]
                bomb_blocked = known_blocked | (1 << me)
                for cd in BOMB_COUNTDOWNS:
                    moves_left = cd + off - 2
                    if all(
                        escape_ok(me, w_opp, bomb_blocked | w_tr, zone, moves_left)
                        for w_opp, w_tr, _ in all_worlds
                    ):
                        actions.append(("B", cd, 0))

            if (pk0 & 4) and exact is not None and state.placed is None:
                me_trail = known_blocked | (1 << me)
                safe = [
                    a for a in actions
                    if a[0] != "M" or escape_ok(a[1], exact, me_trail, ZONE[exact], 2)
                ]
                if any(a[0] == "M" for a in safe):
                    actions = safe

            if not actions:
                return self._fallback(state, known_blocked, opp_bit)

            bomb_resolved = (t > 14 and self.pickup_seen) or (t > 22)
            if state.placed is None and pk0 == 0 and bomb_resolved and my_moves_mask:
                hidden_tr = 0 if exact is not None else self.tracker.consensus_hidden_trails()
                passable = FULL & ~known_blocked & ~hidden_tr
                my_comp = flood(1 << me, passable)
                opp_mask = (1 << exact) if exact is not None else self.tracker.possible_mask()
                unexplored_inside = my_comp & ~self.observed
                if not unexplored_inside and not (dil(my_comp) & opp_mask):
                    free_me = my_comp & ~(1 << me)
                    moves = _bits(my_moves_mask & ~hidden_tr) or _bits(my_moves_mask)
                    now = time.perf_counter_ns()
                    span = max(0, deadline - now)
                    best_j, best_len = None, -1
                    for k, j in enumerate(moves):
                        slot_end = now + span * (k + 1) // len(moves)
                        length = 1 + longest_path(j, free_me & ~(1 << j), slot_end)
                        if length > best_len:
                            best_len, best_j = length, j
                    if best_j is not None:
                        self.last_target = best_j
                        return move(DIR_OF[(me, best_j)])  # type: ignore[arg-type]

            top_opp, top_tr, _ = worlds[0]
            passable_now = FULL & ~known_blocked & ~top_tr & ~(1 << me) & ~(1 << top_opp)
            my_t_now, op_t_now, _, _, my_r_now, op_r_now, _ = voronoi(me, top_opp, passable_now)
            separated_now = not (dil(my_r_now) & op_r_now)
            sealed_losing = separated_now and (my_t_now < op_t_now)
            sealed_winning = separated_now and (my_t_now > op_t_now + 2)

            if sealed_winning and any(a[0] == "M" for a in actions):
                actions = [a for a in actions if a[0] != "B"]

            searcher = self.searcher
            searcher.deadline = deadline
            searcher.nodes = 0
            searcher.evals = 0

            def static_key(a):
                if a[0] == "M":
                    return -(NEIGH[a[1]] & ~known_blocked).bit_count()
                return 0 if sealed_losing else 1

            order = sorted(range(len(actions)), key=lambda i: static_key(actions[i]))
            best_i = order[0]
            keep_bonus = 20.0 if (state.has_bomb and not sealed_losing) else 0.0
            single_world = len(worlds) == 1
            depth = 1
            try:
                while depth <= 24:
                    e0 = searcher.evals
                    vals = [0.0] * len(actions)
                    for opp_i, w_tr, weight in worlds:
                        blocked_w = known_blocked | w_tr
                        mb = 1 << me
                        op_mv = NEIGH[opp_i] & ~blocked_w & ~mb
                        if not op_mv:
                            for i in range(len(actions)):
                                vals[i] += weight * (WIN + depth)
                            continue
                        alpha = -INF
                        for i in order:
                            kind, a1, _ = actions[i]
                            if kind == "M":
                                v = searcher.reply(
                                    me, opp_i, a1, False, blocked_w, bz, bt, t, depth,
                                    (alpha - keep_bonus) if single_world else -INF, INF, op_mv, pk0,
                                ) + keep_bonus
                            else:
                                v = searcher.reply(
                                    me, opp_i, me, True, blocked_w, ZONE[me], t + a1 + off - 1, t, depth,
                                    alpha if single_world else -INF, INF, op_mv, pk0 & ~2,
                                )
                            vals[i] += weight * v
                            if single_world and v > alpha:
                                alpha = v
                    cur_best = max(range(len(actions)), key=lambda i: vals[i])
                    best_i = cur_best
                    order = sorted(range(len(actions)), key=lambda i: -vals[i])
                    if abs(vals[cur_best]) >= WIN * 0.5 or searcher.evals == e0:
                        break
                    depth += 1
            except _Timeout:
                pass

            kind, a1, _ = actions[best_i]
            if kind == "B":
                self.pending = (t, a1, me)
                return place_bomb(a1)
            self.last_target = a1
            return move(DIR_OF[(me, a1)])  # type: ignore[arg-type]
        finally:
            self.think_ns += time.perf_counter_ns() - start_ns

    def _fallback(self, state: TurnState, known_blocked: int, opp_bit: int) -> Action:
        me = _idx(state.pos)
        mv = NEIGH[me] & ~known_blocked & ~opp_bit
        if mv:
            j = max(_bits(mv), key=lambda x: (NEIGH[x] & ~known_blocked).bit_count())
            self.last_target = j
            return move(DIR_OF[(me, j)])  # type: ignore[arg-type]
        legal = state.board.legal_moves()
        return move(legal[0] if legal else "N")


def setup_match(start: StartInfo, tournament_state: dict[str, Any]) -> dict[str, Any]:
    start_ns = time.perf_counter_ns()
    try:
        brain = Brain(start, tournament_state)
    except Exception:
        brain = None
    return {
        "match_id": getattr(start, "match_id", ""),
        "brain": brain,
        "start_ns": start_ns,
    }


def on_turn(
    state: TurnState, match_state: dict[str, Any], tournament_state: dict[str, Any]
) -> Action:
    brain = match_state.get("brain")
    if brain is None:
        legal = state.board.legal_moves()
        return move(legal[0] if legal else "N")
    try:
        return brain.decide(state)
    except Exception:
        try:
            me = _idx(state.pos)
            blocked = brain.obstacles | brain.trails
            if state.placed is not None:
                blocked |= 1 << _idx(state.placed.pos)
            opp_bit = (1 << _idx(state.opp)) if state.opp is not None else 0
            mv = NEIGH[me] & ~blocked & ~opp_bit
            if mv:
                j = max(_bits(mv), key=lambda x: (NEIGH[x] & ~blocked).bit_count())
                return move(DIR_OF[(me, j)])  # type: ignore[arg-type]
        except Exception:
            pass
        legal = state.board.legal_moves()
        return move(legal[0] if legal else "N")


def _result_flags(end: EndInfo) -> tuple[bool, bool]:
    winner = getattr(end, "winner", None)
    you = getattr(end, "you", None)
    draw = getattr(end, "is_draw", None)
    win = getattr(end, "is_win", None)
    if callable(draw):
        draw = draw()
    if callable(win):
        win = win()
    if draw is None:
        draw = winner is None or str(winner).strip().lower() in ("", "none", "draw", "d")
    if win is None:
        win = (not draw) and winner == you
    return bool(draw), bool(win)


def on_match_end(end: EndInfo, match_state: dict[str, Any], tournament_state: dict[str, Any]) -> None:
    now_ns = time.perf_counter_ns()
    draw, win = _result_flags(end)
    tournament_state["matches"] = tournament_state.get("matches", 0) + 1
    if draw:
        tournament_state["draws"] = tournament_state.get("draws", 0) + 1
    elif win:
        tournament_state["wins"] = tournament_state.get("wins", 0) + 1
    else:
        tournament_state["losses"] = tournament_state.get("losses", 0) + 1

    match_s = (now_ns - match_state.get("start_ns", now_ns)) / 1e9
    total_s = (now_ns - tournament_state.get("total_start_ns", now_ns)) / 1e9
    brain = match_state.get("brain")
    if brain is not None and brain.turns > 0:
        think_ms = brain.think_ns / 1e6
        avg_turn_ms = think_ms / brain.turns
        print(
            f"[time] Match #{tournament_state['matches']}: agent={think_ms:.1f}ms "
            f"(avg_turn={avg_turn_ms:.2f}ms, turns={brain.turns}) | wall={match_s:.2f}s | total={total_s:.2f}s",
            file=sys.stderr,
            flush=True,
        )
    else:
        print(
            f"[time] Match #{tournament_state['matches']}: wall={match_s:.2f}s | total={total_s:.2f}s",
            file=sys.stderr,
            flush=True,
        )


if __name__ == "__main__":
    run_agent(setup_match, on_turn, on_match_end, tournament_state)