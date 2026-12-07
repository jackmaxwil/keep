"""Random-trace check of Proposition 3(b): under R1-R3 no decode call ever routes to a row that
does not hold the complete bytes of the expert its table names. Mutants drop one rule each."""
import random, sys

def run(seed, steps, drop=None, N=5, ROWS=4, K=3):
    rng = random.Random(seed)
    mask = [True] * N; table = [None] * N                     # mask True = absent
    row = [None] * ROWS                                        # (expert, complete)
    cooling = {}                                               # row -> ids of calls built before the eviction
    reading = {}                                               # expert -> row, read in flight (bytes may be partial)
    pending = {}                                               # expert -> row, bytes complete, table/mask steps to do
    calls = {}; next_call = 0
    for e in range(K):                                         # the initial set, installed before the first call
        row[e] = (e, True); table[e] = e; mask[e] = False
    def check():
        for cid, (m, t) in calls.items():
            for e in range(N):
                if not m[e] and row[t[e]] != (e, True):
                    return f"call {cid} routes expert {e} to row {t[e]} holding {row[t[e]]}"
    for _ in range(steps):
        ev = rng.choice(["build", "finish", "evict", "read", "bytes", "table", "unmask"])
        if ev == "build":
            calls[next_call] = (list(mask), list(table)); next_call += 1
        elif ev == "finish" and calls:
            cid = rng.choice(list(calls)); del calls[cid]
            for r in list(cooling):
                cooling[r].discard(cid)
        elif ev == "evict":
            res = [e for e in range(N) if not mask[e]]
            if res:
                e = rng.choice(res)
                if drop != "R1": mask[e] = True                # R1
                cooling[table[e]] = set(calls)                 # calls built before this eviction
        elif ev == "read":
            absent = [e for e in range(N) if mask[e] and (drop == "single" or (e not in reading and e not in pending))]
            held = {table[e] for e in range(N) if not mask[e] and table[e] not in cooling} | set(reading.values()) | {p[0] for p in pending.values()}
            free = [r for r in range(ROWS) if r not in held and (drop == "R2" or not cooling.get(r))]   # R2
            if absent and free:
                e, r = rng.choice(absent), rng.choice(free)
                cooling.pop(r, None); row[r] = (e, False); reading[e] = r
        elif ev == "bytes" and reading:
            e = rng.choice(list(reading)); r = reading.pop(e); row[r] = (e, True); pending[e] = [r, False]
        elif ev == "table":
            cand = [e for e in pending if not pending[e][1]] + ([e for e in reading] if drop == "R3bytes" else [])
            if cand:
                e = rng.choice(cand)
                if e in pending: table[e] = pending[e][0]; pending[e][1] = True
                else: table[e] = reading[e]; mask[e] = False   # mutant: routed before the bytes are in
        elif ev == "unmask":
            cand = [e for e in pending if pending[e][1] or drop == "R3order"]
            if cand:
                e = rng.choice(cand); r, pointed = pending.pop(e)
                mask[e] = False                                # R3: only after the table step
                if not pointed: pending[e] = [r, False]        # mutant: mask cleared first, table later
        bad = check()
        if bad: return bad
    return None

for drop in (None, "R1", "R2", "R3order", "R3bytes", "single"):
    found = next((f"seed {s}: {b}" for s in range(400) if (b := run(s, 3000, drop))), None)
    print(f"{'all rules' if drop is None else 'without ' + drop:16s}", "no violation in 400 traces of 3000 events" if found is None else "VIOLATION " + found)
