"""Local calibration, inference, evaluation, and benchmark entry points."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile

import torch

from .config import BACKBONES, Projection, file_sha256, rank_sha256, verify_checkpoint
from .data import (BASED_PIN, BASED_TASKS, CONTEXTS, RULER_TASKS, freeze_associations,
                   freeze_contains, freeze_ruler, jsonl, scorer, token_hash, wikitext_windows)


def put_new(path, writer):
    """Publish a completed local artifact without overwriting an existing one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as temp:
        writer(temp)
        temp.flush()
        os.fsync(temp.fileno())
        os.link(temp.name, path)


def write_json(path, content):
    put_new(path, lambda stream: stream.write((json.dumps(content, indent=2) + "\n").encode()))


def write_jsonl(path, rows):
    def write(stream):
        for row in rows:
            stream.write((json.dumps(row, separators=(",", ":")) + "\n").encode())
    put_new(path, write)


def tokenized(rows):
    seen = set()
    for row in rows:
        ids = row["input_ids"]
        if not ids or any(type(x) is not int or x < 0 for x in ids):
            raise ValueError("Every example must have nonempty integer input_ids")
        if row["id"] in seen:
            raise ValueError(f"Duplicate sample ID: {row['id']}")
        seen.add(row["id"])
        if "input_sha256" in row and row["input_sha256"] != token_hash(ids):
            raise ValueError("Frozen input token hash mismatch")
    if not rows:
        raise ValueError("No input records")
    return rows


def get_projection(args):
    if args.mode == "dense":
        if args.basis or args.rank is not None or args.ranks or args.basis_sha256:
            raise ValueError("Dense mode takes no basis or ranks")
        return None
    if not args.basis:
        raise ValueError("Compact modes require --basis")
    return Projection.load(args.backbone, args.basis, mode=args.mode, rank=args.rank,
                           ranks_path=args.ranks, expected_sha256=args.basis_sha256)


def tokenizer(args):
    from transformers import AutoTokenizer
    verify_checkpoint(args.backbone, args.checkpoint)
    return AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)


def freeze_calibration(args):
    import pyarrow as pa
    path = Path(args.train_arrow)
    with pa.memory_map(str(path), "r") as stream:
        texts = pa.ipc.open_stream(stream).read_all()["text"].to_pylist()
    inputs = wikitext_windows(texts, tokenizer(args), args.windows, 512)
    for row in inputs:
        row["input_sha256"] = token_hash(row["input_ids"])
    write_jsonl(args.output, inputs)
    write_json(str(args.output) + ".manifest.json", {
        "backbone": args.backbone, "checkpoint_revision": BACKBONES[args.backbone].revision,
        "population": "WikiText-103 raw train, first eligible distinct documents",
        "train_arrow_sha256": file_sha256(path), "frozen_sha256": file_sha256(args.output),
        "windows": len(inputs), "tokens_per_window": 512, "snapshot_tokens": [128, 256, 512],
    })


@torch.inference_mode()
def calibrate(args):
    from .calibration import StatePCA, allocate
    from .session import Session, load_model

    if Path(args.output).exists():
        raise FileExistsError(args.output)
    rows = tokenized(jsonl(args.inputs))
    if any(len(row["input_ids"]) != 512 for row in rows):
        raise ValueError("Calibration expects complete 512-token windows")
    spec = BACKBONES[args.backbone]
    mean_rank = spec.uniform_rank if args.mean_rank is None else args.mean_rank
    if not 8 <= mean_rank <= spec.state_dim:
        raise ValueError("Mean rank must satisfy the calibrated minimum and native dimension")
    stats = StatePCA(spec.layers, spec.heads, spec.state_dim)
    ordinals = {}

    def observe(layer, state, at):
        if at in (128, 256, 512):
            stats.observe(ordinals[layer], state[0])

    model = load_model(args.backbone, args.checkpoint)
    with Session(args.backbone, model, 1, 512, observer=observe) as session:
        ordinals.update({layer: i for i, layer in enumerate(session.states)})
        for row in rows:
            session.prefill(torch.tensor([row["input_ids"]]), chunk_size=128)
    artifact = stats.finish()
    ranks = allocate(artifact["benefits"], mean_rank * spec.layers * spec.heads)
    artifact.update(model=args.backbone, construction="state", checkpoint_revision=spec.revision,
                    ranks=ranks, average_rank=mean_rank, calibration_inputs_sha256=file_sha256(args.inputs),
                    native_layer_indices=list(ordinals), tokens_per_window=512, sample_tokens=[128,256,512])
    put_new(args.output, lambda stream: torch.save(artifact, stream))
    print(json.dumps({"basis_sha256": file_sha256(args.output), "rank_sha256": rank_sha256(ranks),
                      "total_rank": int(ranks.sum()), "snapshots_per_layer": artifact["counts"][0]}))


@torch.inference_mode()
def generate(session, ids, tok, decoder, steps, chunk_size, *, eos_ids, newline=False):
    logits = session.prefill(torch.tensor([ids]), chunk_size=chunk_size)
    tokens = []
    stop = "length_cap"
    for step in range(steps):
        if not torch.isfinite(logits).all():
            raise RuntimeError("Non-finite logits")
        token = logits[:, -1].argmax(-1).view(1, 1)
        chosen = token.item()
        tokens.append(chosen)
        if chosen in eos_ids:
            stop = "eos"
            break
        if newline and "\n" in tok.decode(tokens, skip_special_tokens=False):
            stop = "newline"
            break
        if step + 1 < steps:
            logits = decoder.decode(token)
    text = tok.decode(tokens, skip_special_tokens=not newline)
    if newline:
        text = text.split("\n", 1)[0]
    return dict(prediction=text, generated_token_ids=tokens, stop_reason=stop)


def eos_ids(model, tok):
    ids = model.generation_config.eos_token_id
    ids = tok.eos_token_id if ids is None else ids
    return set(ids if isinstance(ids, list) else [ids])


def decode_one(args):
    from .graph import GraphDecoder
    from .session import Session, load_model

    if args.max_new_tokens < 1:
        raise ValueError("The generation budget must be positive")
    tok = tokenizer(args)
    ids = tok.encode(args.prompt, add_special_tokens=True)
    projection = get_projection(args)
    model = load_model(args.backbone, args.checkpoint)
    with Session(args.backbone, model, 1, max(4, len(ids)+args.max_new_tokens), projection) as session:
        decoder = GraphDecoder(session) if args.graph else session
        row = generate(session, ids, tok, decoder, args.max_new_tokens, args.chunk_size,
                       eos_ids=eos_ids(model, tok))
        print(json.dumps({**row, "recurrent_state_bytes": session.state_bytes}, ensure_ascii=False))


def ruler_data(args):
    out = Path(args.output)
    if out.exists() or Path(str(out) + ".manifest.json").exists():
        raise FileExistsError(out)
    rows, manifest = freeze_ruler(args.upstream, args.checkpoint, args.task, args.context, args.samples, args.seed)
    write_jsonl(out, rows)
    write_json(str(out) + ".manifest.json", dict(manifest, frozen_sha256=file_sha256(out)))


def association_data(args):
    from transformers import AutoTokenizer

    verify_checkpoint("olmo", args.olmo)
    verify_checkpoint("granite", args.granite)
    olmo = AutoTokenizer.from_pretrained(args.olmo, local_files_only=True)
    granite = AutoTokenizer.from_pretrained(args.granite, local_files_only=True)
    rows = freeze_associations(olmo, granite, args.backbone, args.samples_per_depth)
    write_jsonl(args.output, rows)
    write_json(str(args.output) + ".manifest.json", {
        "backbone": args.backbone, "samples": len(rows), "depths": [64, 128],
        "samples_per_depth": args.samples_per_depth, "frozen_sha256": file_sha256(args.output),
    })


def contains_data(args):
    import pyarrow.parquet as pq

    checksum = file_sha256(args.parquet)
    if checksum != args.source_sha256:
        raise ValueError("Contains dataset source SHA-256 mismatch")
    indices = json.loads(Path(args.cohort).read_text()) if args.cohort else None
    rows, excluded = freeze_contains(args.upstream, args.task, pq.read_table(args.parquet).to_pylist(),
                                     tokenizer(args), args.dataset_revision, indices)
    write_jsonl(args.output, tokenized(rows))
    write_json(str(args.output) + ".manifest.json", {
        "backbone": args.backbone, "task": args.task, "source_sha256": checksum,
        "dataset_revision": args.dataset_revision, "upstream_revision": BASED_PIN,
        "cohort_sha256": file_sha256(args.cohort) if args.cohort else None,
        "accepted": len(rows), "excluded": excluded, "frozen_sha256": file_sha256(args.output),
    })


def evaluation(args):
    from .session import Session, load_model

    rows = tokenized(jsonl(args.inputs))
    if args.kind in ("contains", "ruler"):
        tasks = RULER_TASKS if args.kind == "ruler" else BASED_TASKS
        if not (args.upstream and args.task in tasks):
            raise ValueError("Supply the task and pinned upstream scoring checkout")
        if any(row.get("task", args.task) != args.task or not row.get("answers") for row in rows):
            raise ValueError("A scoring file must contain one task with nonempty reference answer lists")
        score, score_hash = scorer(args.kind, args.upstream, args.task)
    else:
        score_hash = None

    def generation_cap(row):
        if args.kind == "contains":
            if row.get("generation_tokens", 48) != 48:
                raise ValueError("The Contains protocol uses a 48-token cap")
            return 48
        return RULER_TASKS[args.task][2] if args.kind == "ruler" else 0

    if args.kind == "ruler" and any(row.get("generation_tokens") != generation_cap(row) for row in rows):
        raise ValueError("RULER caps must match the frozen task")
    projection = get_projection(args)
    spec = BACKBONES[args.backbone]
    identification = dict(backbone=args.backbone, revision=spec.revision, mode=args.mode,
                          basis_sha256=projection.basis_sha256 if projection else None,
                          rank_sha256=rank_sha256(projection.ranks) if projection else None,
                          kind=args.kind, task=args.task, scorer_sha256=score_hash,
                          inputs_sha256=file_sha256(args.inputs), chunk_size=args.chunk_size,
                          checkpoint_config_sha256=file_sha256(Path(args.checkpoint) / "config.json"))
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "run.json"
    if not manifest.exists():
        try:
            write_json(manifest, identification)
        except FileExistsError:
            pass
    if json.loads(manifest.read_text()) != identification:
        raise ValueError("Output directory belongs to a different evaluation")

    def record_path(row):
        return output / f"{sha256(str(row['id']).encode()).hexdigest()}.json"

    completed = {}
    for row in rows:
        path = record_path(row)
        if path.exists():
            record = json.loads(path.read_text())
            if record["id"] != row["id"] or record["input_sha256"] != token_hash(row["input_ids"]):
                raise ValueError("Existing result has a different paired identity")
            completed[row["id"]] = record
    pending = [row for row in rows if row["id"] not in completed]
    if pending:
        tok = tokenizer(args)
        model = load_model(args.backbone, args.checkpoint)
        stop_ids = {tok.eos_token_id} if args.kind == "contains" else eos_ids(model, tok)
        capacity = max(len(row["input_ids"])+generation_cap(row) for row in rows)
        with Session(args.backbone, model, 1, capacity, projection) as session:
            for row in pending:
                if any(torch.cuda.mem_get_info(p.device)[0] < 2 * 2**30 for p in session.positions):
                    raise RuntimeError("Shared VRAM reserve fell below 2 GiB; run again to resume")
                ids = row["input_ids"]
                result = measure_row(args, row, ids, generation_cap(row), session, tok, stop_ids)
                record = {"id": row["id"], "input_sha256": token_hash(ids), **result}
                path = record_path(row)
                try:
                    write_json(path, record)
                except FileExistsError:
                    if json.loads(path.read_text()) != record:
                        raise ValueError("Concurrent run produced a different record for this example")
                completed[row["id"]] = record
    ordered = [completed[row["id"]] for row in rows]
    if args.kind == "nll":
        count = sum(row["target_count"] for row in ordered)
        metrics = {"nll": sum(row["nll_sum"] for row in ordered) / count, "target_count": count}
    elif args.kind == "retrieval":
        metrics = {"accuracy_pct": 100 * sum(row["correct"] for row in ordered)/len(ordered)}
    else:
        metrics = {"accuracy_pct": score([r["prediction"] for r in ordered], [r["answers"] for r in rows])}
    print(json.dumps({"examples": len(rows), **identification, **metrics}))


@torch.inference_mode()
def measure_row(args, row, ids, cap, session, tok, stop_ids):
    if args.kind in ("ruler", "contains"):
        return generate(session, ids, tok, session, cap, args.chunk_size, eos_ids=stop_ids,
                        newline=args.kind == "contains")
    all_logits = args.kind == "nll"
    logits = session.prefill(torch.tensor([ids]), chunk_size=args.chunk_size, all_logits=all_logits)
    if not torch.isfinite(logits).all():
        raise RuntimeError("Non-finite logits")
    if all_logits:
        start = row.get("scored_start", 64)
        if not 1 <= start < len(ids):
            raise ValueError("Invalid start position for next-token scores")
        labels = torch.tensor(ids[start:], device=logits.device)
        nll_sum = torch.nn.functional.cross_entropy(logits[0, start-1:-1].float(), labels, reduction="sum")
        return dict(nll_sum=nll_sum.item(), target_count=len(labels))
    candidates = row["candidate_ids"]
    gold = row["gold_index"]
    if len(candidates) != 4 or len(set(candidates)) != 4 or not 0 <= gold < 4:
        raise ValueError("Retrieval requires four distinct candidate IDs and a valid gold index")
    logits = logits[0, -1, candidates].float().cpu()
    prediction = int(logits.argmax())
    return dict(correct=int(prediction == gold), prediction_index=prediction, candidate_logits=logits.tolist())


def benchmark_command(args):
    from .benchmark import benchmark
    benchmark(args, get_projection(args))


def model_options(parser, compressed=True):
    parser.add_argument("backbone", choices=BACKBONES)
    parser.add_argument("--checkpoint", required=True, help="Local pinned checkpoint snapshot")
    if compressed:
        parser.add_argument("--mode", default="dense", choices=("dense", "uniform", "heterogeneous"))
        parser.add_argument("--basis", help="Caller-owned State PCA artifact")
        parser.add_argument("--basis-sha256")
        parser.add_argument("--rank", type=int)
        parser.add_argument("--ranks", help="JSON array of per-layer, per-head ranks")


def main():
    parser = argparse.ArgumentParser(prog="spare", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    verify = sub.add_parser("verify-checkpoint")
    model_options(verify, compressed=False)
    verify.set_defaults(run=lambda args: print(verify_checkpoint(
        args.backbone, args.checkpoint, all_weights=True)))

    calibration_inputs = sub.add_parser("freeze-calibration")
    model_options(calibration_inputs, compressed=False)
    calibration_inputs.add_argument("--train-arrow", required=True)
    calibration_inputs.add_argument("--windows", type=int, default=256)
    calibration_inputs.add_argument("--output", required=True)
    calibration_inputs.set_defaults(run=freeze_calibration)

    calibration = sub.add_parser("calibrate")
    model_options(calibration, compressed=False)
    calibration.add_argument("--inputs", required=True)
    calibration.add_argument("--mean-rank", type=int)
    calibration.add_argument("--output", required=True)
    calibration.set_defaults(run=calibrate)

    inference = sub.add_parser("generate")
    model_options(inference)
    inference.add_argument("--prompt", required=True)
    inference.add_argument("--max-new-tokens", type=int, default=16)
    inference.add_argument("--chunk-size", type=int, default=1024)
    inference.add_argument("--graph", action="store_true")
    inference.set_defaults(run=decode_one)

    ruler = sub.add_parser("freeze-ruler")
    ruler.add_argument("--checkpoint", required=True)
    ruler.add_argument("--upstream", required=True)
    ruler.add_argument("--task", required=True, choices=RULER_TASKS)
    ruler.add_argument("--context", required=True, type=int, choices=CONTEXTS)
    ruler.add_argument("--samples", type=int, default=128)
    ruler.add_argument("--seed", type=int)
    ruler.add_argument("--output", required=True)
    ruler.set_defaults(run=ruler_data)

    association = sub.add_parser("freeze-associations")
    association.add_argument("backbone", choices=BACKBONES)
    association.add_argument("--olmo", required=True)
    association.add_argument("--granite", required=True)
    association.add_argument("--samples-per-depth", type=int, default=256)
    association.add_argument("--output", required=True)
    association.set_defaults(run=association_data)

    contains = sub.add_parser("freeze-contains")
    model_options(contains, compressed=False)
    contains.add_argument("--upstream", required=True)
    contains.add_argument("--task", required=True, choices=BASED_TASKS)
    contains.add_argument("--parquet", required=True)
    contains.add_argument("--dataset-revision", required=True)
    contains.add_argument("--source-sha256", required=True)
    contains.add_argument("--cohort", help="Optional JSON array of authorized held-out source row indices")
    contains.add_argument("--output", required=True)
    contains.set_defaults(run=contains_data)

    evaluate = sub.add_parser("evaluate")
    model_options(evaluate)
    evaluate.add_argument("--kind", required=True, choices=("ruler", "contains", "retrieval", "nll"))
    evaluate.add_argument("--task")
    evaluate.add_argument("--upstream")
    evaluate.add_argument("--chunk-size", type=int, default=1024)
    evaluate.add_argument("--inputs", required=True)
    evaluate.add_argument("--output", required=True, help="Resumable per-example output directory")
    evaluate.set_defaults(run=evaluation)

    perf = sub.add_parser("benchmark")
    model_options(perf)
    perf.add_argument("--batch", required=True, type=int)
    perf.add_argument("--prefix", default=128, type=int)
    perf.add_argument("--steps", default=64, type=int)
    perf.add_argument("--repeats", default=3, type=int)
    perf.add_argument("--seed", default=28004, type=int)
    perf.add_argument("--graph", action="store_true")
    perf.add_argument("--output", required=True)
    perf.set_defaults(run=benchmark_command)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
