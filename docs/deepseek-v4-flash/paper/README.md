# The paper

*Pruning Is a Frozen Cache: Unifying Pruning, Quantization and Offloading in Mixture-of-Experts
Inference.* The built paper is [`paper.pdf`](paper.pdf).

## Build

`paper.tex` is generated. The sections written for the current version are in
[`rewrite/main.tex`](rewrite/main.tex) and [`rewrite/tail.tex`](rewrite/tail.tex), and
[`rewrite/assemble.py`](rewrite/assemble.py) adds the appendix, which it cuts from the previous
version of the paper ([`rewrite/previous.tex`](rewrite/previous.tex)). Edit the files in
`rewrite/` and assemble again. An edit made in `paper.tex` is overwritten.

```bash
python3 rewrite/assemble.py
```

```bash
tectonic paper.tex
```

arXiv does not run BibTeX, so an upload needs `paper.bbl` with the source.

## Figures

```bash
uv run --with matplotlib --with numpy python figures.py
```

## Numbers

| Script | What it recomputes | Needs |
|---|---|---|
| `postulate.py` | The test of Postulate 1 (Table 2 and the left panel of Figure 6) | `routing.json`, in this folder |
| `stats.py`, `stats_heldout.py` | The divergences of the first model's tables | the stored evaluation outputs, which are not in the repository |
| `routing.py` | The coverage curves of the locality figure | the stored routes, which are not in the repository |
| `stats_glm.py` | The second model's tables | `docs/glm-5.3-flash/results`, in the repository |

Their outputs are `stats.md`, `stats-heldout.md`, `stats-glm.md`, `routing.json` and
`domains.json`.

## Checks of the proofs

Both run in seconds and need no model.

```bash
python3 checks/theorem.py
```

Compares Theorem 1 and Corollary 1 with every possible allocation on 4,000 random small cases,
ties included.

```bash
python3 checks/switch.py
```

Runs random sequences of installs, evictions and decode calls under the rules of Proposition 3,
and confirms that no call reaches a partly written expert. It then drops each rule in turn and
confirms that a violation appears.

## Open items

[`OPEN.md`](OPEN.md) lists what was open before the paper was posted and how each item was
settled.
