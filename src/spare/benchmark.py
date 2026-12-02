"""Fixed-batch complete-model timing for explicitly selected, uncontended GPUs."""
from pathlib import Path
import csv
import json
import os
import statistics
import subprocess
import threading
import time

import torch

from .config import BACKBONES, rank_sha256
from .graph import GraphDecoder
from .session import Session, load_model


class ContentionMonitor:
    def __init__(self):
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        self.devices = set(visible.split(","))
        if any(not d.startswith("GPU-") for d in self.devices):
            raise ValueError("For benchmarking set CUDA_VISIBLE_DEVICES to full GPU UUIDs")
        self.stop = threading.Event()
        self.error = None
        self.contended = False
        self.driver = None

    def sample(self):
        output = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
            text=True, timeout=10)
        for row in csv.reader(output.splitlines()):
            if len(row) >= 2 and row[0].strip() in self.devices and row[1].strip() != str(os.getpid()):
                self.contended = True

    def poll(self):
        try:
            while not self.stop.wait(0.5):
                self.sample()
        except Exception as exc:
            self.error = str(exc)

    def __enter__(self):
        inventory = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid,driver_version", "--format=csv,noheader,nounits"],
            text=True, timeout=10)
        known = {uuid.strip(): version.strip() for uuid, version in csv.reader(inventory.splitlines())}
        if not self.devices <= known.keys():
            raise ValueError("A selected UUID was absent from the current NVIDIA GPU inventory")
        self.driver = sorted({known[device] for device in self.devices})
        self.sample()
        if self.contended:
            raise RuntimeError("Selected GPUs have unrelated CUDA processes")
        self.thread = threading.Thread(target=self.poll, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        self.sample()


@torch.inference_mode()
def benchmark(args, projection):
    if min(args.batch, args.prefix, args.steps) < 1 or args.repeats < 3:
        raise ValueError("Use positive sizes and at least three measured requests")
    if Path(args.output).exists():
        raise FileExistsError(args.output)
    spec = BACKBONES[args.backbone]
    if torch.cuda.device_count() != spec.devices:
        raise ValueError(f"Expose exactly {spec.devices} selected devices")
    torch.manual_seed(args.seed)

    def sync():
        for i in range(spec.devices):
            torch.cuda.synchronize(i)

    records = []
    with ContentionMonitor() as monitor:
        model = load_model(args.backbone, args.checkpoint)
        vocab = model.config.vocab_size
        prefix = torch.randint(0, vocab, (args.batch, args.prefix), device="cuda:0")
        tokens = torch.randint(0, vocab, (args.steps, args.batch, 1), device="cuda:0")
        with Session(args.backbone, model, args.batch, max(4, args.prefix+args.steps), projection) as session:
            decoder = GraphDecoder(session) if args.graph else session
            for trial in range(args.repeats+2):
                for i in range(spec.devices):
                    torch.cuda.reset_peak_memory_stats(i)
                sync()
                start = time.perf_counter()
                logits = session.prefill(prefix)
                sync()
                after_prefill = time.perf_counter()
                for token in tokens:
                    logits = decoder.decode(token)
                sync()
                after_decode = time.perf_counter()
                if not torch.isfinite(logits).all():
                    raise RuntimeError("Non-finite model logits")
                if trial >= 2:
                    records.append(dict(prefill_seconds=after_prefill-start, decode_seconds=after_decode-after_prefill,
                        request_seconds=after_decode-start,
                        decode_tokens_per_second=args.batch*args.steps/(after_decode-after_prefill),
                        peak_allocated_bytes=[torch.cuda.max_memory_allocated(i) for i in range(spec.devices)],
                        peak_reserved_bytes=[torch.cuda.max_memory_reserved(i) for i in range(spec.devices)]))
            state_bytes = session.state_bytes // args.batch
    valid = not monitor.contended and monitor.error is None
    result = dict(backbone=args.backbone, revision=spec.revision, mode=args.mode, batch=args.batch,
                  prefix=args.prefix, steps=args.steps, graph=args.graph, seed=args.seed, workload="fixed token stream",
                  state_bytes_per_request=state_bytes, basis_sha256=projection.basis_sha256 if projection else None,
                  rank_sha256=rank_sha256(projection.ranks) if projection else None,
                  hardware=[torch.cuda.get_device_name(i) for i in range(spec.devices)],
                  torch_version=torch.__version__, cuda=torch.version.cuda, driver=monitor.driver, valid=valid,
                  contention_detected=monitor.contended, monitor_error=monitor.error, trials=records,
                  median_decode_tps=statistics.median(r["decode_tokens_per_second"] for r in records) if valid else None)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as out:
        json.dump(result, out, indent=2)
    if not valid:
        raise RuntimeError("Timing collected with contention or lost monitoring. Marked invalid.")
