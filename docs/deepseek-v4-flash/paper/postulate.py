"""Postulate 1 on the first model: is the log of the divergence linear in the unserved share of demand?

    python3 postulate.py

Shares come from routing.json (routing.py), divergences from Table "frontier" (stats.md). Prints the
fit over the six static budgets and its prediction for the best 144 experts chosen per text.
"""

import json
from math import exp, log
from pathlib import Path

HERE = Path(__file__).parent
STATIC_KL = {48: 1.640, 96: 1.010, 144: 0.654, 200: 0.427, 250: 0.303, 384: 0.235}  # stats.md, static sets at 2 bits
HINDSIGHT_KL = 0.255  # a fixed set of 144 chosen per text with hindsight


def fit(x: list[float], y: list[float]) -> tuple[float, float, float]:
    """Least squares y = a + b x, and its R squared."""
    n, mx, my = len(x), sum(x) / len(x), sum(y) / len(y)
    b = sum((p - mx) * (q - my) for p, q in zip(x, y)) / sum((p - mx) ** 2 for p in x)
    a = my - b * mx
    r2 = 1 - sum((q - a - b * p) ** 2 for p, q in zip(x, y)) / sum((q - my) ** 2 for q in y)
    return a, b, r2


def shares() -> tuple[dict[int, float], float]:
    """Unserved share of gate weight for the static set of each K, and for the per-text best 144."""
    d = json.loads((HERE / "routing.json").read_text())
    return {k: 1 - c for k, c in zip(d["k"], d["static_mean"]) if k in STATIC_KL}, 1 - dict(zip(d["k"], d["own_mean"]))[144]


def main() -> None:
    u, u_own = shares()
    ks = sorted(STATIC_KL)
    a, b, r2 = fit([u[k] for k in ks], [log(STATIC_KL[k]) for k in ks])
    la, lb, lr2 = fit([u[k] for k in ks], [STATIC_KL[k] for k in ks])
    print(f"log fit:    ln KL = {a:.3f} + {b:.3f} u, R2 = {r2:.4f}")
    print(f"linear fit: KL = {la:.3f} + {lb:.3f} u, R2 = {lr2:.4f}")
    for k in ks:
        print(f"  K={k:3d}  unserved {u[k]:.3f}  measured {STATIC_KL[k]:.3f}  log fit {exp(a + b * u[k]):.3f}  linear fit {la + lb * u[k]:.3f}")
    print(f"per-text best 144: unserved {u_own:.3f}, measured {HINDSIGHT_KL}, log fit predicts {exp(a + b * u_own):.3f}, linear {la + lb * u_own:.3f}")
    assert r2 > 0.99 and abs(exp(a + b * u_own) - HINDSIGHT_KL) < 0.02, "the log fit no longer holds"


if __name__ == "__main__":
    main()
