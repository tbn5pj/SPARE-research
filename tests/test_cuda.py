import unittest
from types import SimpleNamespace as NS

import torch
import torch.nn.functional as F

from spare import reference as ref


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class CudaTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(412)
        self.batch, self.time, self.heads, self.width, self.value = 2, 7, 4, 12, 22
        self.v = self.rand(self.batch, self.time, self.heads, self.value)
        self.params = NS(A_log=self.rand(self.heads), dt_bias=self.rand(self.heads),
                         D=self.rand(self.heads), allow_neg_eigval=True, n_groups=2)

    def rand(self, *shape):
        return torch.randn(*shape, device="cuda") * .3

    def layout(self, ranks):
        rank = torch.tensor(ranks, device="cuda", dtype=torch.int32)
        offset = (rank.cumsum(0) - rank).to(torch.int32)
        basis = torch.linalg.qr(self.rand(self.heads, self.width, self.width))[0]
        return rank, offset, basis

    def test_gdn_projection_and_full_rank_control(self):
        from spare.kernels.recurrence import gdn_scan, project

        q, k = [self.rand(self.batch, self.time, self.heads, self.width) for _ in range(2)]
        a, b = [self.rand(self.batch, self.time, self.heads) for _ in range(2)]
        for ranks in ([3, 6, 4, 7], [5] * 4, [self.width] * 4):
            full = ranks[0] == self.width
            rank, offset, basis = self.layout(ranks)
            basis = basis[..., :max(ranks)].contiguous()
            pq, pk, g, beta = project(q, k, a, b, self.params, basis, rank, offset, sum(ranks))
            out, whole = self.gdn_run(gdn_scan, pq, pk, g, beta, rank, offset, ranks, (0, self.time))
            split_out, split_state = self.gdn_run(gdn_scan, pq, pk, g, beta, rank, offset, ranks, (0, 3, 6, 7))
            torch.testing.assert_close(split_out, out, rtol=2e-5, atol=1e-6)
            torch.testing.assert_close(split_state, whole, rtol=2e-5, atol=1e-6)
            qn, kn = ref.normalize_gdn(q.double(), k.double())
            decay = (-self.params.A_log.double().exp() * F.softplus(a.double() + self.params.dt_bias)).exp()
            coeff = b.double().sigmoid() * 2
            for h, r in enumerate(ranks):
                p = basis[h:h+1, :, :r].double()
                lowq, lowk = ref.project(qn[:, :, h:h+1], p), ref.project(kn[:, :, h:h+1], p)
                seq = (lowq, lowk, self.v[:, :, h:h+1].double(), decay[:, :, h:h+1], coeff[:, :, h:h+1])
                target, final = ref.scan(ref.gdn_step, torch.zeros((self.batch, 1, self.value, r),
                                         device="cuda", dtype=torch.float64), *seq)
                start = sum(ranks[:h])
                torch.testing.assert_close(out[:, :, h:h+1].double(), target, rtol=2e-5, atol=1e-6)
                torch.testing.assert_close(whole[:, start:start+r].transpose(-1,-2).double(),
                                           final[:, 0], rtol=2e-5, atol=1e-6)
            if full:
                dense_q, dense_k, g, beta = project(q, k, a, b, self.params, None, rank, offset, sum(ranks))
                dense, _ = self.gdn_run(gdn_scan, dense_q, dense_k, g, beta, rank, offset, ranks, (0, self.time))
                torch.testing.assert_close(dense, out, rtol=2e-5, atol=1e-6)

    def gdn_run(self, kernel, q, k, g, beta, rank, offset, ranks, cuts):
        state = torch.zeros((self.batch, sum(ranks), self.value), device="cuda", dtype=torch.float32)
        results = []
        pointer = state.data_ptr()
        for start, end in zip(cuts, cuts[1:]):
            inputs = [x[:, start:end].contiguous() for x in (q,k,self.v,g,beta)]
            results.append(kernel(*inputs, state, rank, offset, max(ranks), False))
        self.assertEqual(state.data_ptr(), pointer)
        return torch.cat(results, 1), state

    def test_mamba_grouping_uniform_packed_and_full_rank(self):
        from spare.kernels.packed_mamba import scan as packed
        from spare.kernels.recurrence import mamba_scan

        b, c = [self.rand(self.batch, self.time, 2, self.width) for _ in range(2)]
        bt, ct = b.repeat_interleave(2, 2), c.repeat_interleave(2, 2)
        dt = self.rand(self.batch, self.time, self.heads)
        dt_ref = F.softplus(dt.double() + self.params.dt_bias)
        a, skip = -self.params.A_log.double().exp(), self.params.D.double()
        dense_state = torch.zeros(self.batch, self.heads, self.value, self.width, device="cuda")
        dense = mamba_scan(self.v, b, c, dt, self.params, dense_state)
        for ranks in ([1, 6, 4, 7], [5] * 4, [self.width] * 4):
            rank, offset, basis = self.layout(ranks)
            basis = basis[..., :max(ranks)]
            pb = ref.project(bt, basis).contiguous()
            pc = ref.project(ct, basis).contiguous()
            total = sum(ranks) * self.value
            seed = torch.zeros((self.batch, total), device="cuda", dtype=torch.float32)
            cache = dict(state=seed, rank=rank, offset=offset.to(torch.long)*self.value,
                         rmax=max(ranks), total_elements=total)
            out = packed(self.v, pb, pc, dt, self.params, cache)
            checkpoint = seed.clone()
            seed.zero_()
            split = [packed(*(x[:, part].contiguous() for x in (self.v,pb,pc,dt)),self.params,cache)
                     for part in (slice(0,6), slice(6,7))]
            torch.testing.assert_close(out, torch.cat(split, 1), rtol=2e-5, atol=1e-6)
            torch.testing.assert_close(seed, checkpoint, rtol=2e-5, atol=1e-6)
            for h, r in enumerate(ranks):
                ix = slice(h, h+1)
                init = torch.zeros(self.batch, 1, self.value, r, device="cuda", dtype=torch.float64)
                target, final = ref.scan(ref.mamba_step, init, self.v[:, :, ix].double(),
                                         pb[:, :, ix, :r].double(), pc[:, :, ix, :r].double(),
                                         dt_ref[:, :, ix], a[ix].expand_as(dt_ref[:, :, ix]),
                                         skip[ix].expand_as(dt_ref[:, :, ix]))
                start = sum(ranks[:h]) * self.value
                torch.testing.assert_close(out[:, :, ix].double(), target, rtol=2e-5, atol=1e-6)
                packed_state = seed[:, start:start+r*self.value].view(self.batch,1,self.value,r)
                torch.testing.assert_close(packed_state.double(), final, rtol=2e-5, atol=1e-6)
            if len(set(ranks)) == 1:
                state = torch.zeros(self.batch, self.heads, self.value, ranks[0], device="cuda")
                uniform = mamba_scan(self.v, pb, pc, dt, self.params, state)
                torch.testing.assert_close(uniform, out, rtol=2e-5, atol=1e-6)
                torch.testing.assert_close(state.flatten(1), seed, rtol=2e-5, atol=1e-6)
                if ranks[0] == self.width:
                    torch.testing.assert_close(dense, uniform, rtol=2e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
