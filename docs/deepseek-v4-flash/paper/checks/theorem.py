"""Brute-force Theorem 1 (a)(b)(c) and Corollary 1 on random small instances, ties included."""
import itertools, random
from fractions import Fraction as Fr

def allocations(N):
    for r in range(N + 1):
        for R in itertools.combinations(range(N), r):
            for f in range(len(R) + 1):
                for F in itertools.combinations(R, f):
                    yield R, F

def value(R, F, v, w): return sum(v[e] for e in R) + sum(w[e] for e in F)
def mem(R, F, mb, mr): return mb * len(R) + mr * len(F)

def best(N, v, w, mb, mr, B):
    return max(value(R, F, v, w) for R, F in allocations(N) if mem(R, F, mb, mr) <= B)

random.seed(7); stats = dict(a=0, b=0, bgap=0, c=0, cor=0)
for trial in range(4000):
    N = random.randint(2, 6); mb = random.randint(1, 4); mr = random.randint(1, 4)
    v = sorted([Fr(random.randint(0, 6)) for _ in range(N)], reverse=True)   # small integers: many ties
    # ---- (a): every expert below the knee
    w = [vi * mr / mb + Fr(random.randint(1, 5), random.randint(1, 3)) for vi in v]
    for K in range(1, N + 1):
        if (K * mb) % (mb + mr) == 0:
            Kp = K * mb // (mb + mr)
            if Kp >= 1:
                fine = value(range(Kp), range(Kp), v, w)
                coarse = max(sum(v[e] for e in R) for R in itertools.combinations(range(N), K))
                assert fine > coarse, ("a", N, mb, mr, v, w, K); stats["a"] += 1
                assert mem(range(Kp), range(Kp), mb, mr) == K * mb
    # ---- (b),(c): every expert past the knee
    w = [min(vi * mr / mb, Fr(random.randint(0, 6))) for vi in v]
    assert all(v[e] / mb >= w[e] / mr for e in range(N))
    buys = [("hold", e, v[e], mb) for e in range(N)] + [("refine", e, w[e], mr) for e in range(N)]
    buys.sort(key=lambda p: (-(p[2] / p[3]), p[0] != "hold", random.random()))   # ties: holds first, otherwise any order
    R, F, G, Bj, segs = [], [], Fr(0), 0, []
    for kind, e, val, size in buys:
        if kind == "refine": assert e in R, ("segment not an allocation", buys)
        (R if kind == "hold" else F).append(e); G += val; Bj += size
        assert G == best(N, v, w, mb, mr, Bj), ("b", N, mb, mr, v, w, Bj); stats["b"] += 1
        segs.append((Bj, G, list(R), list(F)))
    for B in range(0, segs[-1][0] + 1):                                           # memory between two segments
        fit = [i for i, sg in enumerate(segs) if sg[0] <= B]
        j = fit[-1] if fit else -1
        Gj = segs[j][1] if j >= 0 else Fr(0)
        nxt = buys[j + 1][2] if j + 1 < len(buys) else Fr(0)
        gap = best(N, v, w, mb, mr, B) - Gj
        assert gap <= nxt and (gap < nxt or nxt == 0 or (j >= 0 and segs[j][0] == B) ), ("b gap", B, gap, nxt); stats["bgap"] += 1
    wstar = max(w[e] / mr for e in range(N)); Kstar = sum(1 for e in range(N) if v[e] / mb >= wstar)
    for l in range(0, Kstar + 1):
        assert sum(v[:l]) == best(N, v, w, mb, mr, l * mb), ("c", v, w, mb, mr, l); stats["c"] += 1
    for Bj, G, R, F in segs:                                                      # last claim of (c)
        for e in F:
            for e2 in range(N):
                if e2 not in R: assert w[e] / mr >= v[e2] / mb
    # ---- Corollary 1: the trade is monotone in K (any nonnegative w)
    w = [Fr(random.randint(0, 6)) for _ in range(N)]
    for n in range(1, N):
        if (n * mb) % mr: continue
        q = n * mb // mr
        if q > N: continue
        U = sorted(range(N), key=lambda e: -w[e])[:q]
        deltas = [(K, sum(v[K - n:K]) - sum(w[e] for e in U)) for K in range(n, N + 1) if all(e < K - n for e in U)]
        for (k1, d1), (k2, d2) in zip(deltas, deltas[1:]):
            assert d2 <= d1; stats["cor"] += 1
        for K, d in deltas:                                                       # delta really is the change in total value
            base = value(range(K), [], v, w); traded = value(range(K - n), U, v, w)
            assert base - traded == d and mem(range(K), [], mb, mr) == mem(range(K - n), U, mb, mr)
print("all checks passed", stats)
