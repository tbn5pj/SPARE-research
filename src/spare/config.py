"""Pinned model identifiers and immutable recurrent rank/basis configuration."""
from dataclasses import dataclass
from hashlib import sha256
from importlib.resources import files
from pathlib import Path
import json

import torch


@dataclass(frozen=True)
class Backbone:
    repository: str
    revision: str
    layers: int
    heads: int
    state_dim: int
    value_dim: int
    uniform_rank: int
    devices: int


BACKBONES = {
    "olmo": Backbone("allenai/Olmo-Hybrid-7B", "4f1cc566f9fdf3ce68da2ab6a788a83d89896dcf",
                     24, 30, 96, 192, 24, 1),
    "granite": Backbone("ibm-granite/granite-4.0-h-small-base", "4b4faa80c56f74d6fbd8ff305646aa32dd53d600",
                        36, 128, 128, 64, 32, 4),
}


def file_sha256(path):
    with Path(path).open("rb") as source:
        digest = sha256()
        for chunk in iter(lambda: source.read(2**20), b""):
            digest.update(chunk)
        return digest.hexdigest()


def rank_sha256(ranks):
    return sha256(json.dumps(ranks.tolist(), separators=(",", ":")).encode()).hexdigest()


def verify_checkpoint(backbone, root, *, all_weights=False):
    pinned = json.loads(files("spare").joinpath("checkpoints.json").read_text())[backbone]
    for name, expected in pinned["sha256"].items():
        if not all_weights and not name.endswith(".json"):
            continue
        if file_sha256(Path(root) / name) != expected:
            raise ValueError(f"Checkpoint file differs from pinned revision: {name}")
    return pinned["revision"]


@dataclass(frozen=True)
class Projection:
    bases: torch.Tensor  # [recurrent layer, head, native state axis, ordered components]
    ranks: torch.Tensor  # CPU int64 [recurrent layer, head]
    mode: str
    basis_sha256: str

    @classmethod
    def load(cls, backbone, path, *, mode, rank=None, ranks_path=None, expected_sha256=None):
        spec = BACKBONES[backbone]
        if mode not in ("uniform", "heterogeneous"):
            raise ValueError("Projection mode must be uniform or heterogeneous")
        if mode == "uniform" and ranks_path is not None:
            raise ValueError("Uniform mode takes a scalar rank")
        if mode == "heterogeneous" and rank is not None:
            raise ValueError("Heterogeneous mode takes a rank map")
        checksum = file_sha256(path)
        if expected_sha256 is not None and checksum != expected_sha256:
            raise ValueError("Basis SHA-256 mismatch")
        artifact = torch.load(path, map_location="cpu", weights_only=True)
        if artifact.get("model") != backbone or artifact.get("construction") != "state":
            raise ValueError("Expected a State PCA artifact for the selected backbone")
        if artifact.get("checkpoint_revision", spec.revision) != spec.revision:
            raise ValueError("Basis checkpoint revision mismatch")
        bases = artifact["bases"]
        if mode == "uniform":
            rank = spec.uniform_rank if rank is None else rank
            if type(rank) is not int:
                raise ValueError("Rank must be an integer")
            ranks = torch.full((spec.layers, spec.heads), rank, dtype=torch.long)
        else:
            ranks = (torch.as_tensor(json.loads(Path(ranks_path).read_text()))
                     if ranks_path is not None else artifact.get("ranks"))
            if ranks is None:
                raise ValueError("Supply a rank-map JSON or calibrate with an embedded rank map")
            if ranks.dtype not in (torch.int16, torch.int32, torch.int64):
                raise ValueError("Ranks must be integers")
            ranks = ranks.to(torch.long)
        shape = (spec.layers, spec.heads, spec.state_dim)
        if (bases.ndim != 4 or bases.shape[:3] != shape or bases.dtype != torch.float32
                or not 0 < bases.shape[-1] <= spec.state_dim):
            raise ValueError(f"Expected FP32 basis [layer, head, state, components] with leading shape {shape}")
        if ranks.shape != shape[:2] or int(ranks.min()) < 1 or int(ranks.max()) > bases.shape[-1]:
            raise ValueError("Rank map exceeds basis dimensions")
        for vectors in bases:
            if not torch.isfinite(vectors).all():
                raise ValueError("Basis contains non-finite values")
            gram = vectors.double().transpose(-1, -2) @ vectors.double()
            identity = torch.eye(vectors.shape[-1], dtype=gram.dtype)
            if (gram - identity).abs().max() > 3e-5:
                raise ValueError("Basis columns must be orthonormal")
        return cls(bases, ranks, mode, checksum)

    def state_bytes(self, backbone, batch=1):
        return int(self.ranks.sum()) * BACKBONES[backbone].value_dim * 4 * batch
