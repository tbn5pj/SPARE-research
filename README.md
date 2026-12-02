# SPARE

SPARE (State Projection for Accelerated Recurrent Execution) compresses recurrent memory in hybrid language models. Offline State PCA learns a fixed basis per recurrent head. At runtime, the recurrent update and read operate on compact coefficients. SPARE-U uses a shared rank, and SPARE-H allocates a fixed total rank budget across heads. Full attention and its KV cache retain their original dimensions.

[Paper, arXiv v3](https://arxiv.org/abs/2611.07552v3) · [FLA RFC #1901](https://github.com/fla-org/flash-linear-attention/issues/1901) · [vLLM PR #69977](https://github.com/vllm-project/vllm/pull/69977)

This is the public research implementation of *SPARE: State-Aware Recurrent Memory Compression for Efficient Hybrid Language Models*. The project-owned code and documentation are licensed under [MIT](LICENSE). Dependencies, checkpoints and data retain their respective terms. [Third-party notices](THIRD_PARTY_NOTICES.md)

## Supported checkpoints

| Model | Compact recurrence | Devices | Dense state | H and U at 4× |
|---|---|---:|---:|---:|
| OLMo Hybrid 7B | Signed Gated DeltaNet | 1 NVIDIA GPU | 50.625 MiB/request | H24/U24, 12.656 MiB/request |
| Granite 4.0 H-Small Base | Scalar-head Mamba-2 | 4 NVIDIA GPUs | 144 MiB/request | H32/U32, 36 MiB/request |

Weights are BF16, recurrent states are FP32, and write compensation is OFF. The CUDA decode path uses the research Triton kernels with address-stable caches. Dense mode uses the uncompressed research control. The sizes refer to recurrent state only. See [runtime and caching](docs/METHOD.md).

## Install

For the Python-only reference, use an environment with PyTorch and install with `python -m pip install .`. For GPU inference, create a separate environment and install the tested dependency set.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.6.0
python -m pip install -r requirements-cuda.txt
python -m pip install --no-deps .
python -m unittest discover -s tests -p 'test_core.py' -v
spare --help
```

The pinned FLA source imports an internal forward-kernel ABI. Use the base FLA dependency from the requirements file. Its CUDA extra targets newer Torch and Triton versions. Keep this environment separate from other packages with a top-level `spare` import.

## Quickstart

Download each exact checkpoint with the commands in [Reproduce](docs/REPRODUCE.md). Point `OLMO_DIR` and `GRANITE_DIR` to those snapshots. Set the example GPU variables to full GPU UUIDs, with four comma-separated UUIDs for Granite. Use GPUs with enough free memory for the weights, caches, workspace and a reserve.

```bash
CUDA_VISIBLE_DEVICES="$OLMO_GPU" spare generate olmo --checkpoint "$OLMO_DIR" \
  --prompt 'The capital of France is' --max-new-tokens 8

CUDA_VISIBLE_DEVICES="$GRANITE_GPUS" spare generate granite --checkpoint "$GRANITE_DIR" \
  --mode heterogeneous --basis "$GRANITE_STATE_PCA" \
  --prompt 'The capital of France is' --max-new-tokens 8
```

For SPARE-U, use `--mode uniform --basis "$OLMO_STATE_PCA"`. For SPARE-H, use `--mode heterogeneous` and either an embedded rank map from calibration or `--ranks ranks.json`. Both use the same ordered State PCA vectors. Add `--graph` for fixed-shape graph decode. The [reproduction guide](docs/REPRODUCE.md) covers both models, artifact checks, calibration, RULER, Contains Accuracy, synthetic retrieval and full-model timing.

## Paper results and package validation

Paper v3 reports up to 2.00× peak full-model decode throughput on NVIDIA A100 40 GB GPUs at 4× recurrent-state compression. Those throughput measurements and the full quality tables come from the paper's experiment environment. This package has independently passed operator and bounded model correctness checks on RTX A6000 hardware, including the 4× recurrent-state allocation. A100 throughput, peak batch capacity and the full quality tables have yet to be reproduced with this package. [Paper v3, sections 4.1–4.4](https://arxiv.org/html/2611.07552v3#S4) · [Package validation](docs/VALIDATION.md)

## Limitations

- SPARE is lossy. Quality depends on rank, calibration, model and task. Some multi-key and long-context tasks lose accuracy at 4× compression.
- The runtime targets inference on the two listed NoPE checkpoints. It supports fixed batches of equal-length, unpadded inputs. Backward passes, training, serving concurrency, speculative decoding and general checkpoint conversion are unsupported.
- BF16 outputs can change with prefill chunking. Granite also has backend-dependent MoE and Mamba-2 numerical behavior. The package uses the independent research kernels and fused MoE path. See [validation](docs/VALIDATION.md) for the comparison limits.
- Checkpoints, raw data, tokenized cohorts and calibration tensors are acquired or generated separately under their respective terms.

## Layout

`src/spare` contains runtime, calibration, scoring and the independent PyTorch reference. `tests` contains CPU, CUDA and opt-in checkpoint tests. `configs` records paper settings and public source identifiers. `docs` records reproduction, provenance and release review.
