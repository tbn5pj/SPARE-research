"""Uncentered State PCA and deterministic per-snapshot spectral rank allocation."""
import heapq

import torch


def allocate(benefits, total_rank, *, minimum=8, maximum=None):
    """Allocate next-largest marginal first, with row-major ties and equal costs."""
    width = benefits.shape[-1]
    maximum = width if maximum is None else maximum
    flat = benefits.detach().cpu().reshape(-1, width)
    n = len(flat)
    if not (1 <= minimum <= maximum <= width and n * minimum <= total_rank <= n * maximum):
        raise ValueError("Unreachable rank budget under the given bounds")
    if not torch.isfinite(flat).all() or (flat < 0).any() or (flat.diff(dim=-1) > 1e-7).any():
        raise ValueError("Spectral marginals must be finite, nonnegative and descending")
    ranks = [minimum] * n
    heap = [(-float(flat[i, minimum]), i) for i in range(n)] if minimum < maximum else []
    heapq.heapify(heap)
    for _ in range(total_rank - n * minimum):
        _, i = heapq.heappop(heap)
        ranks[i] += 1
        if ranks[i] < maximum:
            heapq.heappush(heap, (-float(flat[i, ranks[i]]), i))
    return torch.tensor(ranks, dtype=torch.long).reshape(benefits.shape[:-1])


class StatePCA:
    """Stream one Dense [head, value, state] snapshot at a time.

    Moments use native FP32 products where the checkpoint executes, accumulated
    in CPU FP64. The allocator uses the mean of normalized snapshot spectra.
    """

    def __init__(self, layers, heads, width):
        self.moments = torch.zeros((layers, heads, width, width), dtype=torch.float64)
        self.spectrum = torch.zeros((layers, heads, width), dtype=torch.float64)
        self.counts = torch.zeros(layers, dtype=torch.long)

    @torch.inference_mode()
    def observe(self, layer, state):
        if (state.ndim != 3 or state.shape[0] != self.moments.shape[1]
                or state.shape[-1] != self.moments.shape[-1]):
            raise ValueError("Expected [head, value, native state width]")
        state = state.detach().float()
        gram = (state.transpose(-1, -2) @ state).cpu().double()
        squared = torch.linalg.svdvals(state.cpu().double()).square()
        if not torch.isfinite(gram).all() or not torch.isfinite(squared).all():
            raise ValueError("Calibration received a non-finite state")
        self.moments[layer] += gram
        self.spectrum[layer, :, :squared.shape[-1]] += squared / squared.sum(-1, keepdim=True).clamp_min(1e-30)
        self.counts[layer] += 1

    @torch.inference_mode()
    def finish(self):
        if not (self.counts > 0).all():
            raise ValueError("Every recurrent layer requires at least one snapshot")
        moment = (self.moments + self.moments.transpose(-1, -2)) * 0.5
        eigenvalues, vectors = torch.linalg.eigh(moment)
        basis = vectors.flip(-1)
        pivots = basis.abs().argmax(dim=-2, keepdim=True)
        sign = basis.gather(-2, pivots).sign()
        basis = basis * torch.where(sign == 0, 1, sign)
        return {
            "bases": basis.float().contiguous(),
            "eigenvalues": eigenvalues.flip(-1).float(),
            "benefits": (self.spectrum / self.counts[:, None, None]).float(),
            "counts": self.counts.tolist(),
        }
