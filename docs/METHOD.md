# Implementation and state layout

Use the value-first mathematical convention S = [value, native state width] and Z = SP, where the columns of P are orthonormal. The PyTorch reference uses [batch, head, value, state]. The optimized kernels use physical layouts suited to the model.

| Model and mode | Persistent recurrent layout | Projected vectors | Decode path |
|---|---|---|---|
| OLMo Dense | [batch, heads × key width, value] | Native Q/K plus native normalization | FLA in-place recurrent kernel |
| OLMo U/H | [batch, sum of ranks, value] with per-head rank offsets | Q/K after native normalization and query scaling | Triton projection and compact scan |
| Granite Dense | [batch, heads, value, state width] | Native B/C groups | Fixed-width Triton scan |
| Granite U | [batch, heads, value, rank] | Project B/C separately per SSM head after group assignment | Fixed-width Triton scan |
| Granite H | [batch, sum of ranks × value] with per-head element offsets | Same B/C projection with head-specific prefixes | Packed Triton scan |

OLMo U uses regular ranks in the shared GDN kernel. Granite U dispatches a separate contiguous kernel. Shared basis storage and per-token projection scratch can include padding up to a layer's maximum head rank. Persistent compact state uses exact rank sums.

With `q'=Pᵀq` and `k'=Pᵀk`, the DeltaNet recurrence is `Z ← αZ + β (v − αZk') k'ᵀ` and reads `Zq'` after the write. The original signed-gate range is preserved. Mamba-2 uses `Z ← exp(dt·A) Z + (dt·x) (PᵀB)ᵀ` and reads `Z(PᵀC) + D·x`. The model owns convolution, routing and output gating semantics. See [paper equations 9–14](https://arxiv.org/html/2611.07552v3#S3.SS3).

## Calibration

Accumulate uncentered SᵀS per layer and head from Dense snapshots. Leading eigenvectors form the ordered State PCA basis. For SPARE-H, average the snapshot-normalized squared singular values and greedily assign the next rank according to those marginals. This is the heuristic in v3 Eq. 8. It differs from using the spectrum of the average Gram matrix. The allocator uses equal per-dimension costs within each backbone and row-major ties. Exact state bytes equal four times the sum of per-head ranks multiplied by the value width and batch size.

## Cache lifecycle

A `Session` owns recurrent state, causal-convolution history and full-attention KV buffers. Each prefill resets the request and advances every buffer across token chunks. Decode consumes the same buffers. Call `GraphDecoder` before prefill. It creates one graph per device stage, restores the empty session, and orders inter-stage copies with device events. One session owns a model's temporary forward hooks at a time. Leaving the context restores the hooks and the ordinary model entry point. The benchmark uses the optimized uncompressed research control for the matching Dense denominator. Tensor inputs are equal-length and unpadded.
