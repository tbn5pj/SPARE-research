"""Fixed-batch, unpadded inference sessions for the two paper checkpoints."""

from contextlib import contextmanager
from pathlib import Path
import json
import types

import torch
import torch.nn.functional as F

from .config import BACKBONES, verify_checkpoint
from .kernels.attention import decode_attention
from .kernels.moe import fused_moe
from .kernels.packed_mamba import scan as packed_mamba
from .kernels.recurrence import (conv_prefill, conv_step, dense_gdn_inplace, gdn_scan,
                                 mamba_scan, project)


def load_model(backbone, checkpoint=None):
    """Load pinned BF16 weights or an explicitly supplied local snapshot."""
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig

    spec = BACKBONES[backbone]
    if torch.cuda.device_count() != spec.devices:
        raise RuntimeError(f"Expose exactly {spec.devices} selected CUDA devices")
    path = Path(checkpoint or snapshot_download(spec.repository, revision=spec.revision,
                allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt"]))
    verify_checkpoint(backbone, path)
    if backbone == "olmo":
        from transformers import OlmoHybridForCausalLM

        model = OlmoHybridForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16, device_map={"": "cuda:0"},
            local_files_only=True, attn_implementation="sdpa")
    else:
        model = _load_granite(path, AutoConfig.from_pretrained(path, local_files_only=True))
    return model.eval()


def _load_granite(path, config):
    from accelerate.utils import set_module_tensor_to_device
    from safetensors import safe_open
    from transformers import GraniteMoeHybridForCausalLM

    if config.num_hidden_layers != 40:
        raise ValueError("Granite requires the 40-layer H-Small architecture")
    config._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = GraniteMoeHybridForCausalLM(config)
    index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    for shard in sorted(set(index.values())):
        if Path(shard).name != shard:
            raise ValueError("Checkpoint index must refer to local shard filenames")
        with safe_open(path / shard, framework="pt", device="cpu") as tensors:
            for key in tensors.keys():
                stage = 0
                if key.startswith("model.layers."):
                    stage = int(key.split(".")[2]) // 10
                elif key.startswith(("model.norm.", "lm_head.")):
                    stage = 3
                set_module_tensor_to_device(model, key, f"cuda:{stage}",
                                            value=tensors.get_tensor(key), dtype=torch.bfloat16)
    if model.lm_head.weight.is_meta and config.tie_word_embeddings:
        model.lm_head.weight = torch.nn.Parameter(
            model.model.embed_tokens.weight.detach().to("cuda:3"), requires_grad=False)
    if any(p.is_meta for p in model.parameters()):
        raise RuntimeError("Uninitialized checkpoint parameters")
    return model


def _conv(raw, module, history, decode, continued):
    if decode:
        return conv_step(raw[:, 0].contiguous(), module, history)[:, None]
    if not continued:
        return conv_prefill(raw.contiguous(), module, history)
    raw = torch.cat((history.transpose(1, 2), raw), dim=1).contiguous()
    return conv_prefill(raw, module, history)[:, 3:]


class Session:
    """One serialized request batch per model, with independent mutable caches.

    The model's forward hooks are replaced only for the lifetime of the context.
    Use equal-length, unpadded rows and call prefill before decode. Positions
    and preallocated caches stay address stable for the graph runner.
    """

    def __init__(self, backbone, model, batch, capacity, projection=None, *, observer=None,
                 packed_uniform=False):
        if batch < 1 or capacity < 1:
            raise ValueError("Batch and cache capacity must be positive")
        self.backbone = backbone
        self.spec = BACKBONES[backbone]
        self.model = model
        self.config = model.config
        self.batch, self.capacity = batch, capacity
        self.projection = projection
        self.observer = observer  # Only used by the external Dense calibration loop.
        self.packed = projection is not None and (projection.mode == "heterogeneous" or packed_uniform)
        self.layers = model.model.layers
        self.states, self.attn = {}, {}
        self.positions = [torch.zeros(1, device=f"cuda:{i}", dtype=torch.long)
                          for i in range(self.spec.devices)]
        self.ranges = [torch.arange(capacity, device=p.device) for p in self.positions]
        self.first_device = self.positions[0].device
        self._original = []
        self._active = False
        self.seen = 0
        self.decode_step = False
        if (backbone == "olmo" and (len(self.layers) != 32 or
                self.config.rope_parameters.get("rope_theta") is not None)):
            raise ValueError("Expected the pinned NoPE OLMo Hybrid 7B architecture")
        if backbone == "granite" and (len(self.layers) != 40 or self.config.position_embedding_type != "nope"):
            raise ValueError("Expected the pinned NoPE Granite H-Small architecture")
        if getattr(self.config, "max_position_embeddings", capacity) < capacity:
            raise ValueError("Cache capacity exceeds the model context limit")
        ordinal = 0
        for i, layer in enumerate(self.layers):
            stage = self._stage_index(i)
            device = self.positions[stage].device
            module = self._recurrent(layer)
            if module is not None:
                self.states[i] = self._state_cache(module, ordinal, device)
                ordinal += 1
            else:
                shape = (batch, self.config.num_key_value_heads, capacity, layer.self_attn.head_dim)
                self.attn[i] = [torch.zeros(shape, device=device, dtype=torch.bfloat16) for _ in range(2)]
        if ordinal != self.spec.layers:
            raise ValueError("Unexpected number of recurrent layers")
        if projection and self.state_bytes != projection.state_bytes(backbone, batch):
            raise ValueError("Allocated state does not match the configured budget")

    def _stage_index(self, layer):
        return 0 if self.backbone == "olmo" else layer // 10

    def _recurrent(self, layer):
        if self.backbone == "olmo":
            return layer.linear_attn if layer.layer_type == "linear_attention" else None
        return layer.mamba

    def _state_cache(self, module, ordinal, device):
        spec = self.spec
        if self.backbone == "olmo":
            dims = (module.num_v_heads, module.head_k_dim, module.head_v_dim)
            if module.num_k_heads != module.num_v_heads or not module.allow_neg_eigval:
                raise ValueError("Expected equal Q/K/V head counts and signed DeltaNet")
        else:
            dims = (module.num_heads, module.ssm_state_size, module.head_dim)
            if tuple(module.time_step_limit) != (0, float("inf")):
                raise ValueError("Expected scalar-head Mamba-2 with unclipped dt")
        if dims != (spec.heads, spec.state_dim, spec.value_dim):
            raise ValueError(f"Unexpected recurrent dimensions {dims}")
        ranks = (self.projection.ranks[ordinal] if self.projection is not None
                 else torch.full((spec.heads,), spec.state_dim, dtype=torch.long))
        rmax, total = int(ranks.max()), int(ranks.sum())
        if self.projection is not None:
            basis = self.projection.bases[ordinal, :, :, :rmax].to(device=device).contiguous()
            basis = basis * (torch.arange(rmax, device=device) < ranks.to(device)[:, None, None])
        else:
            basis = None
        cache = dict(basis=basis, rank=ranks.to(device, dtype=torch.int32), rmax=rmax, total=total)
        if self.backbone == "olmo":
            cache["offset"] = (ranks.cumsum(0) - ranks).to(device=device, dtype=torch.int32)
            cache["state"] = torch.zeros((self.batch, total, spec.value_dim), device=device, dtype=torch.float32)
            cache["conv"] = [torch.zeros((self.batch, width, 3), device=device, dtype=torch.bfloat16)
                             for width in (module.key_dim, module.key_dim, module.value_dim)]
        else:
            elements = ranks * spec.value_dim
            cache["offset"] = (elements.cumsum(0) - elements).to(device)
            cache["total_elements"] = total * spec.value_dim
            shape = ((self.batch, cache["total_elements"]) if self.packed else
                     (self.batch, spec.heads, spec.value_dim, rmax))
            cache["state"] = torch.zeros(shape, device=device, dtype=torch.float32)
            cache["conv"] = [torch.zeros((self.batch, module.conv_dim, 3), device=device, dtype=torch.bfloat16)]
        return cache

    def _replace(self, module, forward):
        self._original.append((module, "forward" in vars(module), module.forward))
        module.forward = types.MethodType(forward, module)

    def __enter__(self):
        if self._active or getattr(self.model, "_spare_session_active", False):
            raise RuntimeError("A model can host only one active SPARE session")
        self.model._spare_session_active = True
        self._active = True
        try:
            for i, layer in enumerate(self.layers):
                if self.backbone == "granite":
                    self._replace(layer.block_sparse_moe, lambda m, x: fused_moe(x, m))
                recurrent = self._recurrent(layer)
                if recurrent is None:
                    def attention(m, hidden_states, *args, _i=i, **kwargs):
                        return self._attention(_i, m, hidden_states), None
                    self._replace(layer.self_attn, attention)
                else:
                    def recurrence(m, hidden_states, *args, _i=i, **kwargs):
                        return self._recurrence(_i, m, hidden_states)
                    self._replace(recurrent, recurrence)
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *_):
        for module, had_override, original in reversed(self._original):
            if had_override:
                module.forward = original
            else:
                del module.forward
        self._original.clear()
        del self.model._spare_session_active
        self._active = False

    @property
    def state_bytes(self):
        return sum(c["state"].numel() * c["state"].element_size() for c in self.states.values())

    def _recurrence(self, i, m, hidden):
        c = self.states[i]
        output = self._gdn(m, hidden, c) if self.backbone == "olmo" else self._mamba(m, hidden, c)
        if self.observer is not None:
            if self.projection is not None:
                raise ValueError("Calibration observer requires Dense states")
            spec = self.spec
            state = c["state"]
            if self.backbone == "olmo":
                state = state.view(self.batch, spec.heads, spec.state_dim, spec.value_dim).transpose(-1, -2)
            self.observer(i, state, self.seen + hidden.shape[1])
        return output

    def _gdn(self, m, hidden, cache):
        batch, time, _ = hidden.shape
        raw = [m.q_proj(hidden), m.k_proj(hidden), m.v_proj(hidden)]
        convs = (m.q_conv1d, m.k_conv1d, m.v_conv1d)
        values = [_conv(z, c, history, self.decode_step, self.seen > 0)
                  for z, c, history in zip(raw, convs, cache["conv"])]
        q, k, v = [z.reshape(batch, time, m.num_v_heads, dim)
                   for z, dim in zip(values, (m.head_k_dim, m.head_k_dim, m.head_v_dim))]
        a, b = m.a_proj(hidden), m.b_proj(hidden)
        if self.projection is None:
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule
            g = -m.A_log.float().exp() * F.softplus(a.float() + m.dt_bias)
            beta = b.sigmoid() * 2.
            state = cache["state"].view(batch, m.num_v_heads, m.head_k_dim, m.head_v_dim)
            if time == 1:
                out = dense_gdn_inplace(q, k, v, g, beta, state)
            else:
                out, final_state = chunk_gated_delta_rule(
                    q, k, v, g=g, beta=beta, initial_state=state, output_final_state=True,
                    use_qk_l2norm_in_kernel=True)
                state.copy_(final_state)
        else:
            pq, pk, g, beta = project(q, k, a, b, m, cache["basis"], cache["rank"],
                                    cache["offset"], cache["total"])
            out = gdn_scan(pq, pk, v, g, beta, cache["state"], cache["rank"],
                           cache["offset"], cache["rmax"], False)
        gate = m.g_proj(hidden)
        return m.o_proj(m.o_norm(out.reshape(-1, m.head_v_dim), gate.reshape(-1, m.head_v_dim))
                        .reshape(batch, time, m.value_dim))

    def _mamba(self, m, hidden, cache):
        batch, time, _ = hidden.shape
        gate, bc, dt = m.in_proj(hidden).split([m.intermediate_size, m.conv_dim, m.num_heads], -1)
        z = _conv(bc.contiguous(), m.conv1d, cache["conv"][0], self.decode_step, self.seen > 0)
        group_width = m.n_groups * m.ssm_state_size
        value, b, c = z.split([m.intermediate_size, group_width, group_width], -1)
        value = value.reshape(batch, time, m.num_heads, m.head_dim).contiguous()
        b = b.reshape(batch, time, m.n_groups, m.ssm_state_size)
        c = c.reshape_as(b)
        if self.projection is not None:
            repeat = m.num_heads // m.n_groups
            b = torch.einsum("bthn,hnr->bthr", b.repeat_interleave(repeat, dim=2).float(), cache["basis"])
            c = torch.einsum("bthn,hnr->bthr", c.repeat_interleave(repeat, dim=2).float(), cache["basis"])
        if self.packed:
            out = packed_mamba(value, b.contiguous(), c.contiguous(), dt.contiguous(), m, cache)
        else:
            out = mamba_scan(value, b.contiguous(), c.contiguous(), dt.contiguous(), m, cache["state"])
        return m.out_proj(m.norm(out.reshape(batch, time, m.intermediate_size), gate).to(hidden.dtype))

    def _attention(self, i, m, hidden):
        batch, time, _ = hidden.shape
        hq, hk = self.config.num_attention_heads, self.config.num_key_value_heads
        q, k = m.q_proj(hidden), m.k_proj(hidden)
        if self.backbone == "olmo":
            q, k = m.q_norm(q), m.k_norm(k)
        q = q.view(batch, time, hq, m.head_dim).transpose(1, 2)
        k = k.view(batch, time, hk, m.head_dim).transpose(1, 2)
        v = m.v_proj(hidden).view(batch, time, hk, m.head_dim).transpose(1, 2)
        kc, vc = self.attn[i]
        stage = self._stage_index(i)
        if self.decode_step:
            position = self.positions[stage]
            kc.index_copy_(2, position, k)
            vc.index_copy_(2, position, v)
            if self.backbone == "granite":
                y = decode_attention(q, kc, vc, position, m.scaling)
            else:
                mask = self.ranges[stage] <= position
                y = F.scaled_dot_product_attention(q, kc, vc, attn_mask=mask, scale=m.scaling, enable_gqa=True)
        else:
            end = self.seen + time
            kc[:, :, self.seen:end].copy_(k)
            vc[:, :, self.seen:end].copy_(v)
            mask = None
            if self.seen:
                mask = self.ranges[stage][:end] <= self.seen + self.ranges[stage][:time, None]
            y = F.scaled_dot_product_attention(q, kc[:, :, :end], vc[:, :, :end],
                                               attn_mask=mask, is_causal=self.seen == 0,
                                               scale=m.scaling, enable_gqa=True)
        return m.o_proj(y.transpose(1, 2).reshape(batch, time, hq * m.head_dim))

    def _stage(self, stage, x, decode, all_logits=False):
        self.decode_step = decode
        granite = self.backbone == "granite"
        if stage == 0:
            x = self.model.model.embed_tokens(x)
            if granite:
                x = x * self.config.embedding_multiplier
        layers = self.layers[stage * 10:stage * 10 + 10] if granite else self.layers
        for layer in layers:
            x = layer(x)
        if decode:
            self.positions[stage].add_(1)
        else:
            self.positions[stage].fill_(self.seen + x.shape[1])
        if stage == self.spec.devices - 1:
            x = self.model.lm_head(self.model.model.norm(x if all_logits else x[:, -1:]))
            if granite:
                x = x / self.config.logits_scaling
        return x

    def _check_tokens(self, tokens):
        if not self._active:
            raise RuntimeError("Use Session as a context manager")
        if tokens.ndim != 2 or tokens.shape[0] != self.batch or tokens.shape[1] < 1 or tokens.dtype != torch.long:
            raise ValueError("Expected nonempty int64 tokens [fixed batch, time]")

    def _forward(self, tokens, decode=False, all_logits=False):
        x = tokens
        for i, position in enumerate(self.positions):
            with torch.cuda.device(position.device):
                x = self._stage(i, x.to(position.device), decode, all_logits)
        self.seen += tokens.shape[1]
        return x

    @torch.inference_mode()
    def reset(self):
        self.seen = 0
        for p in self.positions:
            p.zero_()
        for c in self.states.values():
            c["state"].zero_()
            for history in c["conv"]:
                history.zero_()

    @torch.inference_mode()
    def prefill(self, tokens, *, chunk_size=None, all_logits=False):
        self._check_tokens(tokens)
        if tokens.shape[1] > self.capacity or (chunk_size is not None and chunk_size < 1):
            raise ValueError("Invalid prefill length or chunk size")
        self.reset()
        outputs = []
        for chunk in tokens.split(chunk_size or tokens.shape[1], dim=1):
            logits = self._forward(chunk, all_logits=all_logits)
            if all_logits:
                outputs.append(logits)
        return torch.cat(outputs, dim=1) if all_logits else logits

    def _check_decode(self, tokens):
        self._check_tokens(tokens)
        if tokens.shape[1] != 1 or not 0 < self.seen < self.capacity:
            raise ValueError("Decode needs a prefilled cache with room for one token")

    @torch.inference_mode()
    def decode(self, tokens):
        self._check_decode(tokens)
        return self._forward(tokens, decode=True)
