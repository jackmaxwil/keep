# KEEP: Pruning Is a Frozen Cache

Code and paper for running a mixture-of-experts (MoE) language model on a machine whose memory it
exceeds, by treating expert pruning, quantization and offloading as one problem.

**Paper:** [*Pruning Is a Frozen Cache: Unifying Pruning, Quantization and Offloading in
Mixture-of-Experts Inference*](docs/deepseek-v4-flash/paper/paper.pdf)
([LaTeX source](docs/deepseek-v4-flash/paper/)).

**What it does.** [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)
(DS-4.1-1017 below) has 40 layers with 384 experts each, of which a token uses six. Its experts
need 289 GB as released and 141 GB at 2 bits a weight. With the method here, a MacBook Pro with
an M4 Max and 128 GB of memory serves the model with every expert reachable, at about 28 tokens
per second, which is the speed of a pruned model holding the same number of experts.

## The idea

A token touches between 1.6 and 3.1% of the expert weights of a layer in current open MoE models, so the
weights it does not touch can stay on storage (offloading), be deleted (pruning), or be stored
less precisely (quantization). The three are built and studied separately. The paper shows they
are settings of one decision, which is the set of bytes in memory when a token arrives, and
describes any deployment by four things.

- **Reach**: the experts the router may select. Pruning shrinks it.
- **Residency**: the experts in memory. Offloading makes it smaller than reach.
- **Precision**: the bits each expert in memory carries. Quantization lowers it.
- **Miss rule**: what happens when a selected expert is not in memory. The token can wait for it,
  run a coarse copy, be re-routed to the best experts in memory, or skip it.

**Routed residency** is the policy studied. Every expert stays reachable on storage. A missing
expert is replaced by the best one in memory, so no token waits, and experts in strong demand are
loaded in the background. It builds on two rules from earlier systems (SwapMoE, LightMoE, and Son
et al.), and the paper's related-work section gives the details.

## What the paper establishes

Proved from the definitions:

- The error of any deployment is exactly a routing term plus a coding term.
- A pruned model computes the same function as a cache that holds the kept experts and never
  admits another. This is the title.
- Reach costs no memory.
- Pruning, exact offloading and uniform quantization are limiting settings of one policy.
- Under three ordering rules, installing an expert never lets a token run a partly written one.

Proved under one postulate, that error is additive over experts:

- Below a *knee* of the code, fewer experts at a finer precision beat more experts at a coarser
  one. Past the knee, memory should go to more experts until a threshold count is reached, and
  only then to more bits for the experts used most.

The postulate is tested on DS-4.1-1017. The logarithm of the error is a straight line in the
share of demand left unserved. The line fits six memory budgets to within 5% and predicts a
seventh measurement that it was not fitted on (0.263 against a measured 0.255).

The paper also conjectures a *residency floor*, a number of experts in memory below which
re-routing breaks generated text although the usual quality score gives no warning.

## Results on DS-4.1-1017

Quality is the KL divergence to the full model's next-token distribution, in nats, on the first
1,024 tokens of 17 texts from ten domains. Zero is the full model. For scale, a pruned checkpoint
that holds half the experts at 4 bits, in 144 GB, scores 0.389.

**Routed residency against a pruned set, same codes, same memory:**

| Experts per layer in memory | Expert memory | Pruned (static) set | Routed residency | Difference |
|---:|---:|---:|---:|---|
| 48 | 18 GB | 1.640 | 0.582 | −1.058 [−1.365, −0.832] |
| 96 | 35 GB | 1.010 | 0.390 | −0.619 [−0.829, −0.460] |
| 144 | 53 GB | 0.654 | 0.320 | −0.333 [−0.472, −0.229] |
| 200 | 74 GB | 0.427 | 0.279 | −0.148 [−0.246, −0.078] |
| 250 | 92 GB | 0.303 | 0.254 | −0.048 [−0.092, −0.016] |
| 384 (all) | 141 GB | 0.235 | 0.235 | |

![KL to the full model against expert memory, routed residency and static sets](docs/deepseek-v4-flash/paper/fig-frontier.png)

**On the running system:**

- With 144 experts per layer in memory (53 GB of experts), it writes a working script as often as
  the pruned checkpoint does with 144 GB of experts, and is not separable from the full model.
- It decodes at medians of 28.3, 28.9 and 28.0 tokens per second on three requests, against
  27.5, 27.5 and 26.4 for a pruned set of the same size.
- With 73 experts per layer in memory, which is what a 64 GB machine can hold, re-routing
  produces no working script in ten requests. Waiting only for the strongly demanded experts
  produces nine of ten at two thirds of the speed. The 64 and 96 GB machines were emulated on the
  128 GB one.

**On a second model**, [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) (288 experts
per layer, eight active), scored on reference text only, routed residency is closer to the full
model than a pruned set at all three budgets tested and in every text, and the change of rank
between more experts and more bits falls in the same range as on the first model.

## What it does not show

- **Another system scores higher on the one coding benchmark.** On a subset of LiveCodeBench, a
  build of the same model that was pruned and quantized for coding, served by llama.cpp, solves
  97 of 100 trials. Ours solves 88 to 92, and a pruned set at our codes solves 62.
- **Quality numbers come from a simulator** whose timing is more favorable than the running
  system's. The appendix measures what the difference costs.
- **The floor was located with one coding request.**
- **The second model was not served or asked to generate.**
- **The postulate was tested for the routing side on one model**, and not for the coding side.

The paper's limitations section and appendix give the rest.

## Target device, and other hardware

The target device is a laptop that a person can buy: an Apple MacBook Pro with an M4 Max (16-core
CPU, 40-core GPU), 128 GB of unified memory and a 2 TB internal SSD. Every speed and generation
result of our system was measured on it. The code fitting and the quality evaluation of both
models ran on rented Nvidia GPUs (H100, A100 and RTX PRO 6000). The serving path is written for
MLX with its GPU kernels in Metal, and it has been run on Apple silicon only.

## KEEP and RAMP

The repository holds two pieces of software and is named after the first.

**KEEP** stands for *KL-distilled Expert Encoding and Precision*. It is the compression side. It
stores an expert's weights as a lattice code at about 2 bits each, decides how many bits each
expert gets, and measures every compressed model against the full model by KL divergence.

**RAMP** stands for *Routed Accelerated MoE Pipeline*. It is the runtime side. It runs the
compressed experts on an Apple GPU with MLX and Metal kernels, decoding from the lattice codes
inside the kernels with no full-precision copy of the weights in memory.

## Built on oMLX

[oMLX](https://github.com/jundot/omlx) is an MLX inference server by other authors, under
Apache-2.0. It already runs DS-4.1-1017 and has its own expert offload. We did not fork or modify
it. Our scripts start oMLX at a pinned commit (`4213c328`) and replace parts of the loaded model
in process.

**Used from oMLX unchanged:** the server and its OpenAI-compatible API, tokenization and chat
encoding, model loading, attention, the Engram tables and their SSD offload, the shared expert
and its kernels, the router's scoring kernel, sampling, and the speculative decoder.

**Replaced by this repository:** the routed experts of every layer, meaning how they are stored,
which ones are in memory, what happens on a miss, and the kernels that run them.

| | oMLX's expert offload | This repository |
|---|---|---|
| Goal | exact output | no token waits |
| Miss rule | wait until the missed expert is read | re-route to the best experts in memory, or wait only on a strong miss |
| Admission | every missed expert is read | only an expert in strong demand, in the background |
| Expert format | the checkpoint's 4-bit format, or 2 to 8-bit affine quantization | 2-bit lattice codes, with an optional third bit for the most used experts |
| Reach | the experts of the loaded checkpoint | all 384 per layer, even when the loaded checkpoint is pruned |

The files are [`omlx_compact.py`](scripts/v41_build/omlx_compact.py), which builds a fixed set
that oMLX's own kernels can run, [`omlx_routed.py`](scripts/v41_build/omlx_routed.py), which adds
demand, the cache policy and installs that never stall a token, and
[`omlx_lattice.py`](scripts/v41_build/omlx_lattice.py), which swaps the experts for 2-bit lattice
codes with their own kernels and a pool wider than the checkpoint.

## Using the code

### Setup

macOS on Apple silicon, with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/jackmaxwil/keep.git
```

```bash
cd keep && uv sync --group dev
```

### Serve the model

```bash
scripts/v41_build/run_v41.sh BUNDLE
```

`BUNDLE` is a directory holding a slim checkpoint, 2-bit codes for all 384 experts per layer, the
full model's router rows and a pool file. The script checks the machine, installs oMLX at a
pinned commit on the first run, picks the number of experts in memory from the machine's RAM and
prints an OpenAI-compatible endpoint.

**The bundle is not published and is not in this repository.** It is 340 GiB. Building one needs
the full checkpoint's experts, a code fit of several hours and
[`slim_checkpoint.py`](scripts/v41_build/slim_checkpoint.py). The steps are recorded in the
[build plan](docs/deepseek-v4-flash/build-plan.md).

The pruned checkpoints used as baselines are public:
[REAP-50](https://huggingface.co/jackmaxwil/DeepSeek-V4.1-Flash-REAP-50) and
[REAP-75](https://huggingface.co/jackmaxwil/DeepSeek-V4.1-Flash-REAP-75).

### Rebuild and check the paper

The paper's [own README](docs/deepseek-v4-flash/paper/README.md) has the commands. In short,
`paper.tex` is assembled by a script and built with tectonic, and three small programs check the
postulate, the theorem and the install rules without any model:

```bash
cd docs/deepseek-v4-flash/paper && python3 postulate.py && python3 checks/theorem.py && python3 checks/switch.py
```

The stored evaluation outputs, the weights and the fitted codes are not in the repository.

### Run the tests

```bash
uv run python -m pytest -q
```

About 2,600 tests pass on a fresh clone. About 125 tests of the earlier pipeline need model
artifacts and prompt packs that are not in the repository, and they fail or error without them.
The list a clean machine is expected to produce is in
[`artifacts/baselines/`](artifacts/baselines/).

## Where things are

| Path | What it holds |
|---|---|
| [`docs/deepseek-v4-flash/paper/`](docs/deepseek-v4-flash/paper/) | The paper, its figures, the scripts that produce its numbers, and the checks of its proofs |
| [`docs/deepseek-v4-flash/results/`](docs/deepseek-v4-flash/results/), [`docs/glm-5.3-flash/results/`](docs/glm-5.3-flash/results/) | Per-text results behind the paper's tables |
| [`scripts/v41_build/`](scripts/v41_build/) | The serving code: the routed cache, the lattice expert cache and its Metal kernel, the launcher, the benchmark client |
| [`scripts/runpod/`](scripts/runpod/) | The simulator that applies the policy inside the real forward pass, code fitting, pruning and calibration tools, for both models |
| [`scripts/README.md`](scripts/README.md) | An index of every script |
| [`src/keep/`](src/keep/) | KEEP, the compression library: lattice codebooks, quantizers, converters |
| [`src/ramp/`](src/ramp/) | RAMP, the MLX runtime: model adapters and GPU kernels |
| [`docs/deepseek-v4-flash/experiment-log.md`](docs/deepseek-v4-flash/experiment-log.md) | The dated log of every experiment behind the paper |
| [`docs/`](docs/) | The earlier pipeline's guide, troubleshooting, and research notes cited from the code |
| [`tests/`](tests/) | Tests, with small fixtures |

## Earlier work in this repository

KEEP and RAMP began as a pipeline that compresses a model's experts to about 2 bits per weight
and runs them with MLX. That pipeline compressed DeepSeek-V4-Flash-0731 to a 75.25 GB expert
payload at 2.031 bits per weight, and has adapters for GLM-5.3-Flash, GLM-4.5-Air and
Qwen3.6-35B-A3B. Its setup guide, commands and model table are in
[`docs/keep-ramp-pipeline.md`](docs/keep-ramp-pipeline.md), with
[troubleshooting](docs/TROUBLESHOOTING.md).

## Citation

```bibtex
@misc{mazac2026frozencache,
  title  = {Pruning Is a Frozen Cache: Unifying Pruning, Quantization and Offloading in Mixture-of-Experts Inference},
  author = {Mazac, Jack},
  year   = {2026},
  note   = {Preprint},
  url    = {https://github.com/jackmaxwil/keep}
}
```

## License

Apache-2.0, see [`LICENSE`](LICENSE). The reference files in
[`tests/fixtures/v41_reference`](tests/fixtures/v41_reference) are DeepSeek's and keep their MIT
license.
