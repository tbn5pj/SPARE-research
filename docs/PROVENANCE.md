# Source provenance

The release target is [arXiv v3](https://arxiv.org/abs/2611.07552v3), sections 3 and 4. The two checkpoint revisions and archived method identities are recorded in [paper_v3.json](../configs/paper_v3.json) and the checkpoint manifest. Only source, configurations, hashes and candidate test summaries are included.

| Candidate component | Lineage and treatment |
|---|---|
| `kernels/recurrence.py`, `kernels/attention.py`, `kernels/moe.py` | Carried over byte-for-byte from the independently validated hybrid research implementation. Contains signed GDN projection/scan, contiguous Mamba scan, four-tap convolution and hybrid attention/MoE helpers. FLA implements the imported Dense GDN kernel. |
| `kernels/packed_mamba.py` | Carried over from the hybrid quality implementation with the dependency import changed to a relative package import. Kernel logic is unchanged. |
| `session.py`, `graph.py` | Standalone adaptation of the hybrid model adapters, token-chunk quality path and stage-local CUDA Graph driver. Implements explicit checkpoint, basis and rank selection. Dense and compressed sessions use the same nonrecurrent operators. Original model forwards are restored at context exit. |
| `calibration.py`, `config.py` | Standalone adaptation of the matched State PCA collectors and deterministic allocation procedure. Archived H24 and H32 rank maps were regenerated exactly from their respective frozen spectral scores. |
| `reference.py`, `tests/` | Independent PyTorch equations and new correctness tests. The tests compare reads and final states, including grouped inputs, ragged ranks, full rank and chunk handoff. |
| `data.py`, `association.py`, `cli.py` | Adapted tokenization, official scoring and read-only external input preparation. The synthetic association generator is carried over from the prior research package. RULER and BASED/JRT are loaded at separately acquired public source revisions. |
| `benchmark.py` | Standalone complete-model fixed-batch benchmark using the retained graph runner and research kernels. Paper results identify a separate A100 environment and implementation. |
| Older Pure GDN package, internal orchestration and unpublished evidence | Excluded. Pure GDN model dimensions, input-derived bases and legacy write compensation are outside the v3 release target. Cluster scheduling, raw collaboration material and archived experiment history are also outside this tree. |

Code ownership and permission remain [under review](LICENSING.md). The experimental [vLLM PR](https://github.com/vllm-project/vllm/pull/69977) and [FLA RFC](https://github.com/fla-org/flash-linear-attention/issues/1901) are separate upstream efforts. This package does not install patches into either project.

The archived hybrid variants include both packed and contiguous Granite uniform paths. This candidate uses contiguous Granite U by default and packed Granite H. The paper's benchmark numbers cannot be assigned to this package without a new comparison of exact methods, artifacts, graph harnesses and hardware.
