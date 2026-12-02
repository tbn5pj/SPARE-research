# Release validation

The release checks were rerun on December 2, 2026, with PyTorch 2.6.0+cu124, CUDA 12.4, NVIDIA driver 550.54.14, Triton 3.2.0, Transformers 5.9.0, Python 3.10.20 and the pinned FLA revision. The GPU checks used RTX A6000 devices. The test harness loaded the full checkpoints and frozen State PCA bases from external snapshots.

## Operator and layout checks

- Five CPU tests passed. They cover the independent FP64 recurrences, lower-rank projection-space controls, full-rank basis rotation, state handoff, orthonormal basis validation, the calibration objective and deterministic rank budgets.
- Two CUDA tests passed. They cover GDN projection and signed recurrence, Mamba grouped B/C, packed and contiguous layouts, full-rank identity, exact persistent buffer lengths and split prefill/decode. FP32 GPU reads and final states agreed with the FP64 references under absolute tolerance 1e-6 and relative tolerance 2e-5.
- The CPU allocator recovered the original H24 and H32 rank maps exactly from the archived per-snapshot spectral scores. This validates the allocator with the original calibration input to that stage.
- The standalone OLMo calibration command processed one real train window with three state snapshots, produced an orthonormal artifact and was followed by four synthetic retrieval inferences through the generated heterogeneous rank map.

## Full-checkpoint smoke tests

The fixed fixture uses a 16-token prefix and one decode step, batch one. Split prefill repeats the same prefix in two 8-token chunks. CUDA Graph replay was compared to eager decode after identical prefill. The split test used a bounded gate of absolute logit error below 0.5 and normalized RMSE below 0.05.

| Checkpoint | Dense state bytes | U/H state bytes each | Largest split logit error | Largest split NRMSE | Graph vs eager, all modes |
|---|---:|---:|---:|---:|---|
| OLMo Hybrid 7B | 53,084,160 | 13,271,040 | 0.15625 | 0.01127 | Exact on the fixture |
| Granite H-Small Base | 150,994,944 | 37,748,736 | 0.31250 | 0.01836 | Exact on the fixture |

The largest split figures cover Dense, H and U and include prefill and the first decode. OLMo's Dense prefill agreed with the unwrapped official model to 0.03125 max absolute logit difference and 0.000151 NRMSE. The full-rank OLMo identity control agreed with the Dense session to 0.09375 max absolute for prefill and 0.0625 for decode. The Granite identity control gave identical logits to the package's Dense session. Model states and logits were finite, repeated prefill was exact on the fixture, and tested comparisons retained the top token.

Native Granite BF16 MoE/Mamba-2 equivalence remains open. Bitwise split invariance fails on the fixture in both backbones. The Granite research runner uses fused MoE and its own Triton recurrence in both Dense and compressed modes. A Transformers dependency diagnostic about external Mamba fast paths pertains to the unwrapped model. The candidate dispatch was exercised through both of its Triton layouts. Single-fixture checks do not establish broader batch invariance, accuracy or throughput.

## Earlier reproduction-path smoke tests

- The pinned official generator produced two 4K RULER multi-key prompts. Dense, U24 and H24 evaluated both frozen prompts and official rescoring completed.
- The pinned BASED/JRT crop, prompt and Contains scorer ran with a four-row SQuAD sample. The tokenizer-compatible synthetic association preparer generated two cases per retrieval depth.
- Repeating the same two-prompt RULER invocation reused the accepted records. The performance driver detected shared GPU activity and rejected the timing run before loading model weights.
- The first model test exposed a missing FLA transitive dependency in the test environment. An isolated installation of the pinned FLA base package and einops resolved it. A first RULER generation attempt exposed that its upstream launcher uses bare Python subprocesses. The adapter now prepends its active interpreter directory to the generator PATH. The pinned code then completed generation.
- Published paper v3 quality and A100 throughput come from the paper's experiment environment. Release validation measured correctness and state storage on RTX A6000. The full quality matrix, 256-window recalibration for both models, A100 timings and capacity sweeps remain outside this package's measured coverage. [Published results](https://arxiv.org/html/2611.07552v3#S4)

Commands are in [Reproduce](REPRODUCE.md).
