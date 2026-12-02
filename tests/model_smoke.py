"""Bounded integration smoke for a user-supplied pinned checkpoint and State PCA."""
import argparse
import json

import torch

from spare.config import BACKBONES, Projection
from spare.graph import GraphDecoder
from spare.session import Session, load_model


def compare(left, right):
    left, right = left.float(), right.float()
    return dict(max_abs=(left - right).abs().max().item(),
                nrmse=((left - right).norm() / right.norm().clamp_min(1e-12)).item(),
                argmax_equal=bool((left.argmax(-1) == right.argmax(-1)).all()))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backbone", choices=BACKBONES)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--basis", required=True)
    parser.add_argument("--ranks", required=True)
    parser.add_argument("--basis-sha256")
    parser.add_argument("--graph", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(2027)
    torch.set_num_threads(2)
    spec = BACKBONES[args.backbone]
    model = load_model(args.backbone, args.checkpoint)
    prefix = torch.randint(100, 5000, (1, 16), device="cuda:0")
    continuation = torch.randint(100, 5000, (1, 1), device="cuda:0")
    native = None
    if args.backbone == "olmo":
        native = model(prefix, use_cache=False).logits[:, -1:].float().clone()
    outputs = {}
    for mode in ("dense", "uniform", "heterogeneous", "full_rank_identity"):
        projection = None
        if mode == "full_rank_identity":
            basis = torch.eye(spec.state_dim).expand(spec.layers, spec.heads, -1, -1)
            ranks = torch.full((spec.layers, spec.heads), spec.state_dim, dtype=torch.long)
            projection = Projection(basis, ranks, "uniform", "identity_control")
        elif mode != "dense":
            projection = Projection.load(args.backbone, args.basis, mode=mode,
                                         ranks_path=args.ranks if mode == "heterogeneous" else None,
                                         expected_sha256=args.basis_sha256)
        with Session(args.backbone, model, 1, 24, projection) as run:
            graph = GraphDecoder(run) if args.graph and mode != "full_rank_identity" else None
            whole = run.prefill(prefix).float().clone()
            eager = run.decode(continuation).float().clone()
            split = run.prefill(prefix, chunk_size=8).float().clone()
            joined = run.decode(continuation).float().clone()
            reset = run.prefill(prefix).float().clone()
            item = dict(recurrent_bytes=run.state_bytes, split_prefill=compare(split, whole),
                        split_decode=compare(joined, eager), repeat=compare(reset, whole))
            if graph is not None:
                item["graph_decode"] = compare(graph.decode(continuation), eager)
                del graph
            if mode == "dense":
                dense_prefill, dense_decode = whole, eager
                if native is not None:
                    item["native_olmo_prefill"] = compare(whole, native)
            if mode == "full_rank_identity":
                item["dense_prefill"] = compare(whole, dense_prefill)
                item["dense_decode"] = compare(eager, dense_decode)
            if not all(torch.isfinite(c["state"]).all() for c in run.states.values()):
                raise RuntimeError(f"{mode} produced a non-finite recurrent state")
            if not all(torch.isfinite(x).all() for x in (whole, eager, split, joined, reset)):
                raise RuntimeError(f"{mode} produced non-finite logits")
        torch.cuda.empty_cache()
        outputs[mode] = item
        print(json.dumps({mode: item}), flush=True)
    print(json.dumps(outputs), flush=True)
    for output in outputs.values():
        for record in output.values():
            if isinstance(record, dict) and (record["max_abs"] >= 0.5 or record["nrmse"] >= 0.05):
                raise RuntimeError(f"Bounded logit gate failed: {record}")


if __name__ == "__main__":
    main()
