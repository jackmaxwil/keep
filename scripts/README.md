# Scripts

Every script says what it does in its own header. This index groups them by what they are for.
Scripts whose names end in `_pod.sh` run on a rented GPU server and expect the files their header
lists. The paper cites paths in `v41_build/` and `runpod/`, so those paths are stable.

## Serving DS-4.1-1017 on a Mac (`v41_build/`)

| Script | What it does |
|---|---|
| `run_v41.sh` | Serves the model from a bundle with the no-wait expert cache, under oMLX at a pinned commit |
| `omlx_routed.py` | The expert cache that never waits: a miss is re-routed and the read lands later |
| `omlx_lattice.py` | The same cache with 2-bit lattice experts and its Metal kernel |
| `omlx_compact.py` | A fixed set of experts in memory under stock oMLX, with no copy of the checkpoint |
| `omlx_counters.py` | Runs the oMLX CLI with its expert-slot counters written to a file |
| `slim_checkpoint.py` | Builds a compact model directory without the routed experts its loader never reads |
| `ballast.py` | Holds wired memory so that a larger Mac behaves like a smaller one |
| `memory_pressure.py` | Measures decode speed of a running server while another process takes memory |
| `pagecache_probe.py` | Tests whether the macOS page cache can hold expert bytes that MLX computes on in place |
| `bench_expert_formats.py` | Times one decode step by expert storage format |
| `lcb.py` | Runs a LiveCodeBench subset against any OpenAI-compatible server |
| `score_dupe_script.py` | Scores sampled answers to the script requests of the generation tests |

## Evaluation and fitting for DS-4.1-1017 (`runpod/v41_reap/`)

| Script | What it does |
|---|---|
| `local_eval.py` | The simulator: applies the policy inside the real forward pass and scores it against the full model |
| `routed_report.py`, `score.py` | Tabulate costs and quality from the simulator's output |
| `stream.py`, `torch_kernel.py` | Run the model one layer at a time on one GPU |
| `collect.py` | Collects pruning scores, importance, routes and the full model's outputs |
| `prune.py`, `rerank.py` | Write a pruned copy of a checkpoint, and rank experts by routed mass |
| `keep_quant.py`, `keep_quant_torch.py` | Fit the 2-bit lattice codes |
| `fit_source.py`, `ldlq.py` | Refit the codes from the released checkpoint, with and without error feedback |
| `knee_codebooks.py` | Measures where the knee of the code lies |
| `fit_tau.py`, `miss_cost.py`, `miss_rate.py`, `start_sets.py` | Admission thresholds and the measurements behind them |
| `precision_alloc.py`, `sidecar_fit.py` | Per-expert precision and residual codes |
| `build_pack.py`, `final_inputs.py`, `extract_tensors.py` | Build the text pack and the inputs of the pod runs |
| `gen_client.py` | Sends the generation test's requests to a running server |
| `local_parity.py` | Runs an exported checkpoint on CPU and scores it per position |
| `frontier_figure.py` | Draws an earlier version of the paper's main figure |
| `pod.sh`, `pool384_pod.sh`, `tau384_pod.sh`, `heldout_pod.sh`, `sidecar_pod.sh`, `final_pod.sh`, `codes_pod.sh` | The GPU server runs, in the order they were made |
| `prune_twice_pod.sh`, `prune_twice_followup_pod.sh` | Compare pruning in one pass with pruning in two |

## The second model, GLM-5.3-Flash (`runpod/glm53/`)

| Script | What it does |
|---|---|
| `residency.py` | Routed residency against static sets at the model's own precision |
| `fit_codes.py` | 2-bit codes and 1-bit residuals for its experts |
| `prep_sessions.py` | Prepares the evaluation text |
| `glm53_pod.sh`, `glm53_tau_pod.sh`, `glm53_bits_pod.sh` | The GPU server runs |

## The earlier pipeline (top level)

These belong to the KEEP and RAMP pipeline described in
[`docs/keep-ramp-pipeline.md`](../docs/keep-ramp-pipeline.md).

| Script | What it does |
|---|---|
| `download_dsv4_flash_source.py`, `retokenize_teich_dsv4.py`, `plan_stream_convert.py` | Source download, corpus preparation and conversion planning for DeepSeek-V4-Flash-0731 |
| `census_glm53_flash_source.py`, `check_glm53_real_layer_parity.py`, `make_glm53_reference_fixtures.py` | GLM-5.3-Flash source census, parity check and test fixtures |
| `convert_glm45_air_mlx_routed_quant.py`, `glm45_air_rc.sh`, `run_glm45_air_distributed_cleanroom_cache.sh` | GLM-4.5-Air conversion and release pipeline |
| `validate_glm45_air_vq.py`, `validate_glm52_vq.py`, `validate_qwen_vq.py` | Validate a compressed model of each family |
| `phase0_kill_tests.sh` | Benchmarks that need no model download, run on the target Mac |
| `verify_env.py` | Checks the Python environment |
| `scrub_check.sh` | Fails if the tracked files carry private network identifiers or credentials |
