"""Motores de geração do H3 Studio.

DemoEngine  -> gera arquivos de teste (ffmpeg/PIL) sem GPU.
H3Engine    -> executa MiniMax-H3 / 10Eros-Max via diffusers (ModularPipeline),
               com suporte a checkpoints single-file hybrid-int8 (ConvRot + AdaLN curves),
               text_encoder 4-bit (bitsandbytes) e execução por estágios (Low-RAM / T4 x2).
"""
import gc
import json
import math
import os
import random
import re
import subprocess
import time
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

FPS = 24
_HADAMARD_CACHE: dict[tuple[int, str, str], object] = {}


def snap_frames(seconds: float) -> int:
    """O H3 aceita num_frames = 17*n + 5 (124 frames ~ 5s a 24 fps)."""
    target = max(5 * FPS, min(15 * FPS, round(seconds * FPS)))
    n = min((15 * FPS - 5) // 17, math.ceil((target - 5) / 17))
    return 17 * n + 5


def snap32(v) -> int:
    """Largura e altura precisam ser múltiplos de 32."""
    return max(32, int(round(float(v) / 32)) * 32)


def pick_seed(seed) -> int:
    seed = int(seed) if seed not in (None, "", -1, "-1") else -1
    return seed if seed >= 0 else random.randint(0, 2**31 - 1)


def system_ram_gb() -> float:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return kb / (1024.0 * 1024.0)
    except Exception:
        pass
    return 64.0


def use_low_ram_mode() -> bool:
    flag = os.environ.get("H3_LOW_RAM", "auto").strip().lower()
    if flag in ("1", "true", "yes", "on"):
        return True
    if flag in ("0", "false", "no", "off"):
        return False
    return system_ram_gb() < 55.0


def _supports_bf16() -> bool:
    import torch

    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(0)
    if major >= 8:
        return True
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=True))
    except TypeError:
        return bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())


def pick_dtype():
    import torch

    want = os.environ.get("H3_DTYPE", "auto").lower()
    if want == "bf16":
        return torch.bfloat16
    if want == "fp16":
        return torch.float16
    if torch.cuda.is_available():
        return torch.bfloat16 if _supports_bf16() else torch.float16
    return torch.float32


def _install_t4_bf16_sdpa():
    """Em GPUs pre-Ampere (ex.: T4 sm_75), executa SDPA bf16 via kernel mem_efficient em fp16 para evitar fallback O(N^2) OOM."""
    import sys
    import torch
    import torch.nn.functional as F

    if not torch.cuda.is_available():
        return
    major, _ = torch.cuda.get_device_capability(0)
    if major >= 8:
        return
    if getattr(F.scaled_dot_product_attention, "_h3_t4_sdpa", False):
        return

    orig_sdpa = F.scaled_dot_product_attention

    def _t4_bf16_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kwargs):
        if (
            isinstance(query, torch.Tensor)
            and isinstance(key, torch.Tensor)
            and isinstance(value, torch.Tensor)
            and query.is_cuda
            and query.dtype == torch.bfloat16
            and query.numel() > 0
            and key.numel() > 0
            and value.numel() > 0
        ):
            qk_max_t = torch.maximum(query.detach().abs().max(), key.detach().abs().max()).float()
            v_max_t = value.detach().abs().max().float()
            qk_max, v_max = torch.stack((qk_max_t, v_max_t)).tolist()

            eff_scale = scale
            if qk_max > 16384.0:
                qk_scale = qk_max / 16384.0
                q16 = (query / qk_scale).to(torch.float16)
                k16 = (key / qk_scale).to(torch.float16)
                base_scale = (1.0 / math.sqrt(query.shape[-1])) if scale is None else float(scale)
                eff_scale = base_scale * (qk_scale * qk_scale)
            else:
                q16 = query.to(torch.float16)
                k16 = key.to(torch.float16)

            v_scale = None
            if v_max > 16384.0:
                v_scale = v_max / 16384.0
                v16 = (value / v_scale).to(torch.float16)
            else:
                v16 = value.to(torch.float16)

            mask16 = attn_mask
            if isinstance(attn_mask, torch.Tensor) and attn_mask.is_floating_point() and attn_mask.dtype != torch.float16:
                mask16 = attn_mask.to(torch.float16)

            out = orig_sdpa(
                q16,
                k16,
                v16,
                attn_mask=mask16,
                dropout_p=dropout_p,
                is_causal=is_causal,
                scale=eff_scale,
                **kwargs,
            )
            if v_scale is not None:
                return (out.float() * v_scale).to(torch.bfloat16)
            return out.to(torch.bfloat16)

        return orig_sdpa(
            query,
            key,
            value,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            scale=scale,
            **kwargs,
        )

    _t4_bf16_sdpa._h3_t4_sdpa = True
    F.scaled_dot_product_attention = _t4_bf16_sdpa
    for mod in list(sys.modules.values()):
        try:
            if getattr(mod, "scaled_dot_product_attention", None) is orig_sdpa:
                setattr(mod, "scaled_dot_product_attention", _t4_bf16_sdpa)
        except Exception:
            pass
    print("[H3Engine] SDPA T4 bf16->fp16 mem_efficient ativo (sem fallback O(N^2)).", flush=True)


def _build_regular_hadamard(size: int, device, dtype):
    import torch

    key = (size, str(device), str(dtype))
    if key in _HADAMARD_CACHE:
        return _HADAMARD_CACHE[key]
    if size < 4 or (size & (size - 1)) != 0 or math.log(size, 4) % 1 != 0:
        raise ValueError(f"Regular Hadamard size deve ser potência de 4, recebido {size}")
    h4 = torch.tensor(
        [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
        dtype=torch.float32,
        device=device,
    )
    h = h4
    cur = 4
    while cur < size:
        h = torch.kron(h, h4)
        cur *= 4
    h = (h / (size**0.5)).to(dtype=dtype)
    _HADAMARD_CACHE[key] = h
    return h


def _make_int8_convrot_linear_cls():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Int8ConvRotLinear(nn.Module):
        """Mantém pesos em int8 (1 byte/param) e aplica rotação Hadamard + escala no forward."""

        def __init__(
            self,
            in_features: int,
            out_features: int,
            has_bias: bool = False,
            convrot: bool = False,
            convrot_groupsize: int = 256,
        ):
            super().__init__()
            self.in_features = in_features
            self.out_features = out_features
            self.convrot = convrot
            self.convrot_groupsize = convrot_groupsize
            self.register_buffer("weight", torch.empty((out_features, in_features), dtype=torch.int8, device="meta"))
            self.register_buffer("weight_scale", torch.empty((out_features, 1), dtype=torch.float32, device="meta"))
            if has_bias:
                self.register_buffer("bias", torch.empty((out_features,), dtype=torch.float32, device="meta"))
            else:
                self.bias = None

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            orig_dtype = x.dtype
            dev = self.weight.device
            if x.device != dev:
                x = x.to(dev)
            if self.convrot:
                g = self.convrot_groupsize
                f = x.shape[-1]
                h = _build_regular_hadamard(g, dev, orig_dtype)
                x = torch.matmul(x.reshape(-1, f // g, g), h).reshape(x.shape)
            w = self.weight.to(orig_dtype) * self.weight_scale.to(orig_dtype)
            b = self.bias.to(orig_dtype) if self.bias is not None else None
            out = F.linear(x, w, b)
            del w
            return out

    return Int8ConvRotLinear


def _patch_curve_adaln(transformer, table_tensor):
    """Adapta AdaLN de checkpoints podados (adaln_t_table rank-8, sem time_embedder e sem SiLU)."""
    import torch
    import torch.nn as nn

    class CurveTimeEmbedder(nn.Module):
        def __init__(self, table: torch.Tensor):
            super().__init__()
            self.adaln_t_table = nn.Parameter(table.to(torch.float32), requires_grad=False)

        def forward(self, t_vals: torch.Tensor) -> torch.Tensor:
            table = self.adaln_t_table
            t = t_vals.to(device=table.device, dtype=torch.float32)
            pos = t.clamp(0.0, 1.0) * (table.shape[0] - 1)
            i0 = pos.floor().long().clamp(max=table.shape[0] - 2)
            return torch.lerp(table[i0], table[i0 + 1], (pos - i0).unsqueeze(1))

    transformer.time_proj = nn.Identity()
    transformer.time_embedder = CurveTimeEmbedder(table_tensor)

    for block in transformer.transformer_blocks:
        adaln = block.adaln_proj

        # Preserva exatamente MiniMaxH3AdaLayerNormModulation sem F.silu(temb)
        def _make_adaln_fwd(mod):
            def _fwd(temb: torch.Tensor):
                w = mod.linear.weight
                t = temb.to(device=w.device, dtype=w.dtype)
                proj = mod.linear(t)
                return proj.view(-1, 6 * mod.hidden_size).chunk(6, dim=-1)

            return _fwd

        adaln.forward = _make_adaln_fwd(adaln)

    norm_out = transformer.norm_out

    def _norm_out_fwd(hidden_states: torch.Tensor, temb: torch.Tensor, timestep_indices: torch.Tensor) -> torch.Tensor:
        w = norm_out.linear.weight
        t = temb.to(device=w.device, dtype=w.dtype)
        shift, scale = norm_out.linear(t).chunk(2, dim=-1)
        idx = timestep_indices.to(w.device)
        hs = hidden_states.to(w.device)
        hs = norm_out.norm(hs.to(norm_out.norm.weight.dtype))
        s_row = shift.index_select(0, idx).to(hs.dtype)
        sc_row = scale.index_select(0, idx).to(hs.dtype)
        return hs * (1.0 + sc_row) + s_row

    norm_out.forward = _norm_out_fwd


_NVFP4_E2M1_LUT = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
_NVFP4_LUT_CACHE: dict[tuple[str, str], object] = {}


def _nvfp4_from_blocked(blocked_matrix, num_rows: int, num_cols: int):
    n_rb = math.ceil(num_rows / 128)
    n_cb = math.ceil(num_cols / 4)
    step1 = blocked_matrix.reshape(-1, 32, 16)
    step2 = step1.reshape(-1, 32, 4, 4).transpose(1, 2)
    step3 = step2.reshape(n_rb, n_cb, 4, 32, 4)
    step4 = step3.reshape(n_rb, n_cb, 128, 4)
    step5 = step4.permute(0, 2, 1, 3)
    return step5.reshape(n_rb * 128, n_cb * 4)[:num_rows, :num_cols]


def _dequantize_nvfp4(qx, weight_scale, weight_scale_2, out_features: int, in_features: int, dtype):
    import torch

    key = (str(qx.device), str(dtype))
    lut = _NVFP4_LUT_CACHE.get(key)
    if lut is None:
        lut = torch.tensor(_NVFP4_E2M1_LUT, dtype=dtype, device=qx.device)
        _NVFP4_LUT_CACHE[key] = lut

    lo = qx & 0x0F
    hi = (qx >> 4) & 0x0F
    unpacked = torch.stack([lo, hi], dim=-1).view(out_features, in_features).long()
    vals = lut[unpacked].reshape(out_features, -1, 16)
    unblocked = _nvfp4_from_blocked(weight_scale, out_features, in_features // 16)
    total_scale = weight_scale_2.to(dtype) * unblocked.to(dtype)
    return (vals * total_scale.unsqueeze(-1)).reshape(out_features, in_features)


def _make_nvfp4_awq_linear_cls():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class NVFP4AWQLinear(nn.Module):
        """Mantém pesos compactados em NVFP4 (uint8 + block_scales fp8) + pre_quant_scale AWQ."""

        def __init__(
            self,
            in_features: int,
            out_features: int,
            has_bias: bool = False,
            has_pre_quant_scale: bool = False,
        ):
            super().__init__()
            self.in_features = in_features
            self.out_features = out_features
            padded_rows = math.ceil(out_features / 128) * 128
            padded_cols = math.ceil((in_features // 16) / 4) * 4
            self.register_buffer("weight", torch.empty((out_features, in_features // 2), dtype=torch.uint8, device="meta"))
            self.register_buffer(
                "weight_scale",
                torch.empty((padded_rows, padded_cols), dtype=torch.float8_e4m3fn, device="meta"),
            )
            self.register_buffer("weight_scale_2", torch.empty((), dtype=torch.float32, device="meta"))
            if has_pre_quant_scale:
                self.register_buffer("pre_quant_scale", torch.empty((in_features,), dtype=torch.float32, device="meta"))
            else:
                self.pre_quant_scale = None
            if has_bias:
                self.register_buffer("bias", torch.empty((out_features,), dtype=torch.float32, device="meta"))
            else:
                self.bias = None

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            orig_dtype = x.dtype
            dev = self.weight.device
            if x.device != dev:
                x = x.to(dev)
            if self.pre_quant_scale is not None:
                x = x * self.pre_quant_scale.to(device=dev, dtype=orig_dtype)
            w = _dequantize_nvfp4(
                self.weight,
                self.weight_scale,
                self.weight_scale_2,
                self.out_features,
                self.in_features,
                orig_dtype,
            )
            b = self.bias.to(orig_dtype) if self.bias is not None else None
            out = F.linear(x, w, b)
            del w
            return out

    return NVFP4AWQLinear


def _make_int8_embedding_cls():
    import torch
    import torch.nn as nn

    class Int8Embedding(nn.Module):
        """Embedding quantizado em int8 que dequantiza apenas os tokens consultados."""

        def __init__(self, num_embeddings: int, embedding_dim: int, out_dtype):
            super().__init__()
            self.num_embeddings = num_embeddings
            self.embedding_dim = embedding_dim
            self.out_dtype = out_dtype
            self.register_buffer("weight", torch.empty((num_embeddings, embedding_dim), dtype=torch.int8, device="meta"))
            self.register_buffer("weight_scale", torch.empty((num_embeddings, 1), dtype=torch.float32, device="meta"))

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            dev = self.weight.device
            ids = input_ids if input_ids.device == dev else input_ids.to(dev)
            w = self.weight[ids].to(self.out_dtype)
            s = self.weight_scale[ids].to(self.out_dtype)
            return w * s

    return Int8Embedding


def _to_device(obj, device):
    import torch

    if isinstance(obj, torch.Tensor):
        return obj if obj.device == device else obj.to(device)
    if isinstance(obj, tuple):
        return tuple(_to_device(x, device) for x in obj)
    if isinstance(obj, list):
        return [_to_device(x, device) for x in obj]
    if isinstance(obj, dict):
        return {k: _to_device(v, device) for k, v in obj.items()}
    return obj


def _first_cuda_device(obj):
    import torch

    if isinstance(obj, torch.Tensor):
        return obj.device if obj.device.type == "cuda" else None
    if isinstance(obj, (tuple, list)):
        for x in obj:
            dev = _first_cuda_device(x)
            if dev is not None:
                return dev
    elif isinstance(obj, dict):
        for v in obj.values():
            dev = _first_cuda_device(v)
            if dev is not None:
                return dev
    return None


def _move_pipeline_state(state, device):
    if hasattr(state, "values") and isinstance(state.values, dict):
        state.values.update(_to_device(state.values, device))
    if hasattr(state, "intermediates") and isinstance(state.intermediates, dict):
        state.intermediates.update(_to_device(state.intermediates, device))


def _install_multi_gpu_hooks(transformer, cpu_stream_device):
    """Move ativações entre GPUs (ex.: cuda:0 -> cuda:1) e faz offload de blocos em CPU sob demanda."""
    import torch

    def _module_device(mod):
        for p in mod.parameters(recurse=True):
            return p.device
        for b in mod.buffers(recurse=True):
            return b.device
        return torch.device("cpu")

    def _attach_gpu_move_hook(mod, target_dev):
        def _pre(m, args, kwargs):
            return _to_device(args, target_dev), _to_device(kwargs, target_dev)

        mod.register_forward_pre_hook(_pre, with_kwargs=True)

    def _attach_cpu_stream_hooks(mod, run_dev):
        def _pre(m, args, kwargs):
            m.to(run_dev)
            return _to_device(args, run_dev), _to_device(kwargs, run_dev)

        def _post(m, args, out):
            m.to("cpu")
            return out

        mod.register_forward_pre_hook(_pre, with_kwargs=True)
        mod.register_forward_hook(_post)

    targets = [
        transformer.rope,
        transformer.proj_in,
        transformer.audio_proj_in,
        transformer.context_embedder,
        transformer.token_refiner,
        transformer.time_embedder,
        *list(transformer.transformer_blocks),
        transformer.norm_out,
        transformer.proj_out,
        transformer.audio_proj_out,
    ]
    for mod in targets:
        dev = _module_device(mod)
        if dev.type == "cuda":
            _attach_gpu_move_hook(mod, dev)
        elif cpu_stream_device is not None:
            _attach_cpu_stream_hooks(mod, cpu_stream_device)


def _strip_prefix(k: str) -> str:
    for p in ("model.diffusion_model.", "diffusion_model.", "transformer."):
        if k.startswith(p):
            return k[len(p) :]
    return k


def _map_comfy_key(sk: str) -> str:
    had_dot = sk.endswith(".")
    s = sk if had_dot else (sk + ".")
    if s.startswith("token_refiner.blocks."):
        s = s.replace("token_refiner.blocks.", "token_refiner.refiner_blocks.", 1)
    elif s.startswith("blocks."):
        s = s.replace("blocks.", "transformer_blocks.", 1)
    s = s.replace("time_embedder.proj_in.", "time_embedder.linear_1.")
    s = s.replace("time_embedder.proj_out.", "time_embedder.linear_2.")
    s = s.replace("video_patch_proj.", "proj_in.")
    s = s.replace("audio_patch_proj.", "audio_proj_in.")
    s = s.replace("condition_proj.", "context_embedder.")
    s = s.replace("final_layer.norm.", "norm_out.norm.")
    s = s.replace("final_layer.adaln_proj.linear.", "norm_out.linear.")
    s = s.replace("final_layer.video_out.", "proj_out.")
    s = s.replace("final_layer.audio_out.", "audio_proj_out.")
    s = s.replace(".attn.q_norm.", ".attn.norm_q.")
    s = s.replace(".attn.k_norm.", ".attn.norm_k.")
    s = s.replace(".attn.out_proj.", ".attn.to_out.0.")
    s = s.replace(".mlp.fc2.", ".ff.net.2.")
    return s if had_dot else s[:-1]


def _set_submodule_attr(root, path: str, new_mod):
    parts = path.split(".")
    parent = root
    for p in parts[:-1]:
        parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
    last = parts[-1]
    if last.isdigit():
        parent[int(last)] = new_mod
    else:
        setattr(parent, last, new_mod)


def _get_submodule(root, path: str):
    cur = root
    for p in path.split("."):
        cur = cur[int(p)] if p.isdigit() else getattr(cur, p)
    return cur


def _plan_block_devices(num_blocks: int, block_sizes: list[int]) -> list:
    """Distribui blocos do transformer pelas GPUs disponíveis respeitando folga de VRAM."""
    import torch

    if not torch.cuda.is_available():
        return [torch.device("cpu")] * num_blocks

    n_gpus = torch.cuda.device_count()
    # Reserva ~4.8 GB livres por GPU para ativações do Flash/SDPA e buffers temporários de dequantização
    budgets = []
    for i in range(n_gpus):
        free_b, total_b = torch.cuda.mem_get_info(i)
        usable = max(0, min(free_b, total_b) - int(4.6 * 1e9))
        budgets.append(usable)

    assign = []
    gpu_idx = 0
    for i in range(num_blocks):
        sz = block_sizes[i]
        while gpu_idx < n_gpus and budgets[gpu_idx] < sz:
            gpu_idx += 1
        if gpu_idx < n_gpus:
            assign.append(torch.device(f"cuda:{gpu_idx}"))
            budgets[gpu_idx] -= sz
        else:
            assign.append(torch.device("cpu"))
    return assign


def load_single_transformer_model(base_repo: str, file_path: str, dtype, use_hooks: bool = True, subfolder: str = "transformer"):
    """Carrega checkpoint .safetensors único (incl. 10Eros hybrid-int8 ConvRot + AdaLN curve) em streaming."""
    import torch
    from diffusers import MiniMaxH3Transformer3DModel
    from safetensors import safe_open

    fp32_prefixes = ("proj_in.", "audio_proj_in.", "time_embedder.", "proj_out.", "audio_proj_out.")
    Int8ConvRotLinear = _make_int8_convrot_linear_cls()

    with safe_open(file_path, framework="pt", device="cpu") as f:
        raw_keys = list(f.keys())
        key_set = {_strip_prefix(k): k for k in raw_keys}

        is_comfy = ("video_patch_proj.weight" in key_set) or ("blocks.0.attn.qkv_proj.weight" in key_set)
        has_curve = "adaln_t_table" in key_set
        adaln_table = f.get_tensor(key_set["adaln_t_table"]) if has_curve else None

        sub_dir = subfolder if (not Path(base_repo).is_dir() or (Path(base_repo) / subfolder).is_dir()) else "transformer"
        cfg = MiniMaxH3Transformer3DModel.load_config(base_repo, subfolder=sub_dir)
        if has_curve:
            cfg["time_embed_dim"] = int(adaln_table.shape[1])

        with torch.device("meta"):
            tr = MiniMaxH3Transformer3DModel.from_config(cfg)

        if has_curve:
            _patch_curve_adaln(tr, adaln_table)

        # Descobre quais módulos lineares são int8_tensorwise / convrot
        quant_meta: dict[str, dict] = {}
        for sk_norm, raw_k in key_set.items():
            if sk_norm.endswith(".comfy_quant"):
                u8 = f.get_tensor(raw_k).cpu().numpy().tobytes().decode("utf-8")
                meta = json.loads(u8)
                mod_base = _map_comfy_key(sk_norm[: -len(".comfy_quant")])
                quant_meta[mod_base] = meta

        # Substitui lineares quantizados antes de carregar tensores
        for mod_base, meta in quant_meta.items():
            if meta.get("format") != "int8_tensorwise":
                continue
            convrot = bool(meta.get("convrot", False))
            gsize = int(meta.get("convrot_groupsize", 256))
            if mod_base.endswith(".attn.qkv_proj"):
                prefix = mod_base[: -len("qkv_proj")]
                for sub in ("to_q", "to_k", "to_v"):
                    orig = _get_submodule(tr, f"{prefix}{sub}")
                    _set_submodule_attr(
                        tr,
                        f"{prefix}{sub}",
                        Int8ConvRotLinear(orig.in_features, orig.out_features, orig.bias is not None, convrot, gsize),
                    )
            elif mod_base.endswith(".mlp.fc1"):
                target = mod_base.replace(".mlp.fc1", ".ff.net.0.proj")
                orig = _get_submodule(tr, target)
                _set_submodule_attr(
                    tr,
                    target,
                    Int8ConvRotLinear(orig.in_features, orig.out_features, orig.bias is not None, convrot, gsize),
                )
            else:
                orig = _get_submodule(tr, mod_base)
                _set_submodule_attr(
                    tr,
                    mod_base,
                    Int8ConvRotLinear(orig.in_features, orig.out_features, orig.bias is not None, convrot, gsize),
                )

        # Calcula tamanho por bloco para distribuir entre GPUs (ex.: T4 x2)
        num_blocks = len(tr.transformer_blocks)
        block_bytes = [0] * num_blocks
        for sk_norm, raw_k in key_set.items():
            if sk_norm.startswith("blocks.") and not sk_norm.endswith((".comfy_quant", ".input_scale", ".scale_input")):
                idx = int(sk_norm.split(".")[1])
                sl = f.get_slice(raw_k)
                shape = sl.get_shape()
                nel = 1
                for d in shape:
                    nel *= d
                dt_str = str(sl.get_dtype())
                bpe = 1 if "I8" in dt_str or "U8" in dt_str else (4 if "F32" in dt_str else 2)
                block_bytes[idx] += nel * bpe

        head_dev = torch.device("cuda:0") if use_hooks and torch.cuda.is_available() else torch.device("cpu")
        if use_hooks and torch.cuda.is_available():
            block_devs = _plan_block_devices(num_blocks, block_bytes)
            tail_dev = head_dev
        else:
            block_devs = [torch.device("cpu")] * num_blocks
            tail_dev = torch.device("cpu")

        # Carrega e converte tensores em streaming (baixo pico de RAM)
        assigned_state: dict[str, torch.Tensor] = {}

        def _target_device_for(tk: str) -> torch.device:
            if tk.startswith("transformer_blocks."):
                idx = int(tk.split(".")[1])
                return block_devs[idx]
            if tk.startswith(("norm_out.", "proj_out.", "audio_proj_out.")):
                return tail_dev
            return head_dev

        def _store(tk: str, t: torch.Tensor):
            dev = _target_device_for(tk)
            if t.dtype == torch.int8:
                assigned_state[tk] = t.to(dev)
            elif tk.endswith(".weight_scale"):
                assigned_state[tk] = t.to(dtype=torch.float32, device=dev)
            elif tk.startswith(fp32_prefixes):
                assigned_state[tk] = t.to(dtype=torch.float32, device=dev)
            elif t.is_floating_point():
                assigned_state[tk] = t.to(dtype=dtype, device=dev)
            else:
                assigned_state[tk] = t.to(dev)

        skip_exact = {"adaln_t_table", "adaln_basis", "adaln_mean", "rope.inv_freq"}
        skip_suffixes = (".comfy_quant", ".input_scale", ".scale_input")

        for raw_k in raw_keys:
            sk_norm = _strip_prefix(raw_k)
            if sk_norm in skip_exact or sk_norm.endswith(skip_suffixes):
                continue

            t = f.get_tensor(raw_k)
            tk = _map_comfy_key(sk_norm) if is_comfy else sk_norm

            if is_comfy and (sk_norm.endswith(".attn.qkv_proj.weight") or sk_norm.endswith(".attn.qkv_proj.weight_scale")):
                suf = "weight_scale" if sk_norm.endswith(".weight_scale") else "weight"
                prefix = tk[: -len(f"qkv_proj.{suf}")]
                q, k, v = t.chunk(3, dim=0)
                _store(f"{prefix}to_q.{suf}", q.contiguous())
                _store(f"{prefix}to_k.{suf}", k.contiguous())
                _store(f"{prefix}to_v.{suf}", v.contiguous())
            elif is_comfy and (sk_norm.endswith(".mlp.fc1.weight") or sk_norm.endswith(".mlp.fc1.weight_scale")):
                suf = "weight_scale" if sk_norm.endswith(".weight_scale") else "weight"
                target_k = tk.replace(f".mlp.fc1.{suf}", f".ff.net.0.proj.{suf}")
                gate, val = t.chunk(2, dim=0)
                _store(target_k, torch.cat([val, gate], dim=0).contiguous())
            else:
                _store(tk, t)

        # Garante buffers não persistentes (ex.: rope.inv_freq) no head_dev
        rope_dim = cfg.get("rope_freq_dim", 16)
        rope_theta = cfg.get("rope_theta", 10000.0)
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, 2 * rope_dim, 2, dtype=torch.float32) / (2 * rope_dim)))
        assigned_state["rope.inv_freq"] = inv_freq.to(head_dev)

        missing, unexpected = tr.load_state_dict(assigned_state, strict=False, assign=True)
        assigned_state.clear()
        gc.collect()

        # Garante buffer não persistente rope.inv_freq fora do dispositivo meta
        if hasattr(tr, "rope"):
            tr.rope.register_buffer("inv_freq", inv_freq.to(head_dev), persistent=False)

        # Move adaln_t_table do CurveTimeEmbedder para head_dev
        if has_curve:
            tr.time_embedder.to(head_dev)

        _materialize_meta_tensors(tr, Path(file_path).name, dtype=dtype, target_device=_target_device_for)

        on_gpu0 = sum(1 for d in block_devs if d.type == "cuda" and d.index == 0)
        on_gpu1 = sum(1 for d in block_devs if d.type == "cuda" and d.index == 1)
        on_cpu = sum(1 for d in block_devs if d.type == "cpu")
        print(
            f"[H3Engine] {Path(file_path).name} carregado "
            f"(faltando={len(missing)}, extras={len(unexpected)} | "
            f"blocos gpu0={on_gpu0}, gpu1={on_gpu1}, cpu={on_cpu})",
            flush=True,
        )

        if use_hooks and torch.cuda.is_available():
            stream_dev = torch.device(f"cuda:{torch.cuda.device_count() - 1}")
            _install_multi_gpu_hooks(tr, stream_dev if on_cpu > 0 else None)

    return tr


def _reorder_interleaved_qkv(weight, num_heads: int, head_dim: int):
    import torch

    grouped = weight.reshape(num_heads, 3 * head_dim, *weight.shape[1:])
    q, k, v = grouped.split(head_dim, dim=1)
    return torch.cat(
        [t.reshape(num_heads * head_dim, *weight.shape[1:]) for t in (q, k, v)],
        dim=0,
    ).contiguous()


def load_single_video_vae_model(base_repo: str, file_path: str, dtype):
    """Carrega Comfy-Org minimax_h3_video_vae_fp16.safetensors direto no AutoencoderKLMiniMaxH3."""
    import torch
    from diffusers import AutoencoderKLMiniMaxH3
    from safetensors import safe_open

    cfg = AutoencoderKLMiniMaxH3.load_config(base_repo, subfolder="vae")
    num_heads = int(cfg.get("decoder_num_attention_heads", 32))
    head_dim = int(cfg.get("decoder_attention_head_dim", 64))

    with torch.device("meta"):
        vae = AutoencoderKLMiniMaxH3.from_config(cfg)

    state = {}
    with safe_open(file_path, framework="pt", device="cpu") as f:
        for sk in f.keys():
            if sk == "decoder.mask_token":
                continue
            t = f.get_tensor(sk)
            if t.is_floating_point():
                keep_fp32 = (
                    sk.startswith(("encoder.", "quant_conv.", "decoder.x_embedder.", "decoder.norm_out."))
                    or any(part in sk for part in (".norm1.", ".norm2.", ".scale1", ".scale2"))
                )
                t = t.to(torch.float32 if keep_fp32 else dtype)
            if ".attn.to_qkv." in sk:
                reordered = _reorder_interleaved_qkv(t, num_heads, head_dim)
                q, k, v = reordered.chunk(3, dim=0)
                pref, suf = sk.split(".attn.to_qkv.")
                state[f"{pref}.attn.to_q.{suf}"] = q.contiguous()
                state[f"{pref}.attn.to_k.{suf}"] = k.contiguous()
                state[f"{pref}.attn.to_v.{suf}"] = v.contiguous()
                continue
            tk = sk
            if tk.startswith("encoder.down."):
                level, rest = tk[len("encoder.down.") :].split(".", 1)
                rest = rest.replace("block.", "resnets.", 1).replace("nin_shortcut.", "conv_shortcut.", 1)
                rest = rest.replace("downsample.", "downsamplers.0.", 1)
                tk = f"encoder.down_blocks.{level}.{rest}"
            tk = tk.replace("decoder.x_embedder.", "decoder.proj_in.")
            tk = tk.replace(".attn.to_out.", ".attn.to_out.0.")
            tk = tk.replace(".ff.w1.", ".ff.net.0.proj.")
            tk = tk.replace(".ff.w2.", ".ff.net.2.")
            if ".ff.w1." in sk:
                gate, up = t.chunk(2, dim=0)
                t = torch.cat([up, gate], dim=0).contiguous()
            state[tk] = t

    missing, unexpected = vae.load_state_dict(state, strict=False, assign=True)
    state.clear()
    gc.collect()
    # Recalcula buffer não persistente decoder.rope.inv_freq fora do dispositivo meta
    if hasattr(vae, "decoder") and hasattr(vae.decoder, "rope"):
        rope_dim = int(head_dim * float(cfg.get("decoder_rope_dim_ratio", 0.75)))
        rope_theta = float(cfg.get("decoder_rope_theta", 100.0))
        vae.decoder.rope = type(vae.decoder.rope)(rope_dim, theta=rope_theta)
    _materialize_meta_tensors(vae, "Video VAE", dtype=dtype)
    if hasattr(vae, "enable_tiling"):
        vae.enable_tiling()
    print(f"[H3Engine] Video VAE carregado: {Path(file_path).name} (faltando={len(missing)}, extras={len(unexpected)})", flush=True)
    return vae


def _materialize_meta_tensors(mod, label: str, dtype=None, target_device=None):
    """Materializa em CPU qualquer tensor/buffer residual em meta para evitar NotImplementedError em .to()."""
    import torch
    import torch.nn as nn

    fixed = []
    for mod_name, sub in mod.named_modules():
        for pname, p in list(sub._parameters.items()):
            if p is not None and getattr(p, "is_meta", False):
                dt = dtype if (dtype is not None and p.is_floating_point()) else p.dtype
                name = f"{mod_name}.{pname}" if mod_name else pname
                device = target_device(name) if target_device else "cpu"
                sub._parameters[pname] = nn.Parameter(torch.zeros(p.shape, dtype=dt, device=device), requires_grad=False)
                fixed.append(name)
        for bname, b in list(sub._buffers.items()):
            if b is not None and getattr(b, "is_meta", False):
                dt = dtype if (dtype is not None and b.is_floating_point()) else b.dtype
                name = f"{mod_name}.{bname}" if mod_name else bname
                device = target_device(name) if target_device else "cpu"
                sub._buffers[bname] = torch.zeros(b.shape, dtype=dt, device=device)
                fixed.append(name)
    if fixed:
        print(f"[H3Engine] Materializados {len(fixed)} tensores meta em {label}: {fixed[:8]}", flush=True)


def load_single_audio_vae_model(base_repo: str, file_path: str):
    """Carrega Comfy-Org minimax_h3_audio_vae_fp32.safetensors direto no AutoencoderKLMiniMaxH3Audio."""
    import torch
    from diffusers import AutoencoderKLMiniMaxH3Audio
    from safetensors import safe_open
    from torch.nn.utils import remove_weight_norm

    cfg = AutoencoderKLMiniMaxH3Audio.load_config(base_repo, subfolder="audio_vae")
    avae = AutoencoderKLMiniMaxH3Audio.from_config(cfg)
    # O checkpoint Comfy-Org já traz `weight` dobrado (sem weight_g/weight_v)
    for mod in avae.modules():
        try:
            remove_weight_norm(mod)
        except ValueError:
            pass

    state = {}
    with safe_open(file_path, framework="pt", device="cpu") as f:
        for sk in f.keys():
            t = f.get_tensor(sk)
            state[sk] = t.to(torch.float32) if t.is_floating_point() else t

    missing, unexpected = avae.load_state_dict(state, strict=False, assign=True)
    state.clear()
    gc.collect()
    _materialize_meta_tensors(avae, "Audio VAE", dtype=torch.float32)
    print(f"[H3Engine] Audio VAE carregado: {Path(file_path).name} (faltando={len(missing)}, extras={len(unexpected)})", flush=True)
    return avae


def _plan_te_block_devices(num_blocks: int, block_bytes: list[int], head_fixed_bytes: int = 0) -> list:
    """Distribui blocos do Qwen3-VL entre GPUs considerando visual+embed_tokens já alocados na GPU 0."""
    import torch

    if not torch.cuda.is_available():
        return [torch.device("cpu")] * num_blocks

    n_gpus = torch.cuda.device_count()
    budgets = []
    for i in range(n_gpus):
        free_b, total_b = torch.cuda.mem_get_info(i)
        reserve = int(4.6 * 1e9) if i == 0 else int(3.2 * 1e9)
        usable = max(0, min(free_b, total_b) - reserve)
        if i == 0:
            usable = max(0, usable - head_fixed_bytes)
        budgets.append(usable)

    assign = []
    gpu_idx = 0
    for i in range(num_blocks):
        sz = block_bytes[i]
        while gpu_idx < n_gpus and budgets[gpu_idx] < sz:
            gpu_idx += 1
        if gpu_idx < n_gpus:
            assign.append(torch.device(f"cuda:{gpu_idx}"))
            budgets[gpu_idx] -= sz
        else:
            assign.append(torch.device("cpu"))
    return assign


def _install_te_multi_gpu_hooks(layers, final_norm, cpu_stream_device):
    """Move ativações + kwargs (attention_mask, position_ids, position_embeddings) entre GPUs/CPU."""
    import torch

    def _module_device(mod):
        for p in mod.parameters(recurse=True):
            return p.device
        for b in mod.buffers(recurse=True):
            return b.device
        return torch.device("cpu")

    def _attach_gpu_move_hook(mod, target_dev):
        def _pre(m, args, kwargs):
            return _to_device(args, target_dev), _to_device(kwargs, target_dev)

        mod.register_forward_pre_hook(_pre, with_kwargs=True)

    def _attach_cpu_stream_hooks(mod, run_dev):
        def _pre(m, args, kwargs):
            m.to(run_dev)
            return _to_device(args, run_dev), _to_device(kwargs, run_dev)

        def _post(m, args, out):
            m.to("cpu")
            return out

        mod.register_forward_pre_hook(_pre, with_kwargs=True)
        mod.register_forward_hook(_post)

    for layer in (*layers, final_norm):
        dev = _module_device(layer)
        if dev.type == "cuda":
            _attach_gpu_move_hook(layer, dev)
        elif cpu_stream_device is not None:
            _attach_cpu_stream_hooks(layer, cpu_stream_device)


def load_single_text_encoder_model(base_repo: str, file_path: str, dtype, use_hooks: bool = True):
    """Carrega qwen3vl_32b_minimax_h3_(nvfp4_awq|int8_convrot).safetensors (50 camadas) em streaming."""
    import torch
    import torch.nn as nn
    from safetensors import safe_open
    from transformers import AutoConfig, Qwen3VLForConditionalGeneration

    Int8ConvRotLinear = _make_int8_convrot_linear_cls()
    NVFP4AWQLinear = _make_nvfp4_awq_linear_cls()
    Int8Embedding = _make_int8_embedding_cls()

    cfg = AutoConfig.from_pretrained(base_repo, subfolder="text_encoder")

    with safe_open(file_path, framework="pt", device="cpu") as f:
        raw_keys = list(f.keys())
        key_set = set(raw_keys)

        layer_ids = [int(k.split(".")[2]) for k in raw_keys if k.startswith("model.layers.")]
        num_layers_ckpt = (max(layer_ids) + 1) if layer_ids else 50
        cfg.text_config.num_hidden_layers = num_layers_ckpt
        cfg.text_config.tie_word_embeddings = False

        with torch.device("meta"):
            te = Qwen3VLForConditionalGeneration(cfg)

        has_lang_sub = hasattr(te.model, "language_model")
        lang_prefix = "model.language_model." if has_lang_sub else "model."
        lang_root = te.model.language_model if has_lang_sub else te.model

        # MiniMax-H3 lê hidden_states[50] sem RMSNorm final nem lm_head
        lang_root.norm = nn.Identity()
        te.lm_head = nn.Identity()

        # Recalcula buffers não persistentes de RoPE fora do dispositivo meta
        head_dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        if hasattr(lang_root, "rotary_emb"):
            lang_root.rotary_emb = type(lang_root.rotary_emb)(cfg.text_config).to(head_dev)
        if hasattr(te.model, "visual") and hasattr(te.model.visual, "rotary_pos_emb"):
            te.model.visual.rotary_pos_emb = type(te.model.visual.rotary_pos_emb)(cfg.vision_config).to(head_dev)

        def _ckpt_mod_to_model_path(mod_key: str) -> str:
            if mod_key == "model.embed_tokens":
                return f"{lang_prefix}embed_tokens"
            if mod_key.startswith("model.layers."):
                return f"{lang_prefix}layers." + mod_key[len("model.layers.") :]
            if mod_key.startswith("visual.") and hasattr(te.model, "visual"):
                return f"model.{mod_key}"
            return mod_key

        # Lê metadados .comfy_quant e substitui camadas quantizadas antes de carregar tensores
        for raw_k in raw_keys:
            if not raw_k.endswith(".comfy_quant"):
                continue
            mod_key = raw_k[: -len(".comfy_quant")]
            meta = json.loads(f.get_tensor(raw_k).cpu().numpy().tobytes().decode("utf-8"))
            fmt = meta.get("format", "")
            mod_path = _ckpt_mod_to_model_path(mod_key)
            orig = _get_submodule(te, mod_path)

            if mod_key == "model.embed_tokens" and fmt == "int8_tensorwise":
                _set_submodule_attr(te, mod_path, Int8Embedding(orig.num_embeddings, orig.embedding_dim, dtype))
            elif fmt == "nvfp4":
                has_pqs = f"{mod_key}.pre_quant_scale" in key_set
                _set_submodule_attr(
                    te,
                    mod_path,
                    NVFP4AWQLinear(orig.in_features, orig.out_features, orig.bias is not None, has_pqs),
                )
            elif fmt == "int8_tensorwise":
                convrot = bool(meta.get("convrot", False))
                gsize = int(meta.get("convrot_groupsize", 256))
                _set_submodule_attr(
                    te,
                    mod_path,
                    Int8ConvRotLinear(orig.in_features, orig.out_features, orig.bias is not None, convrot, gsize),
                )

        # Estima bytes por camada e bytes fixos (visual + embed_tokens) na GPU 0
        block_bytes = [0] * num_layers_ckpt
        head_fixed_bytes = 0
        for raw_k in raw_keys:
            if raw_k.endswith((".comfy_quant", ".input_scale", ".scale_input")):
                continue
            sl = f.get_slice(raw_k)
            nel = 1
            for d in sl.get_shape():
                nel *= d
            dt_str = str(sl.get_dtype())
            bpe = 1 if ("I8" in dt_str or "U8" in dt_str or "F8" in dt_str) else (4 if "F32" in dt_str else 2)
            nbytes = nel * bpe
            if raw_k.startswith("model.layers."):
                idx = int(raw_k.split(".")[2])
                block_bytes[idx] += nbytes
            else:
                head_fixed_bytes += nbytes

        if use_hooks and torch.cuda.is_available():
            block_devs = _plan_te_block_devices(num_layers_ckpt, block_bytes, head_fixed_bytes=head_fixed_bytes)
        else:
            block_devs = [torch.device("cpu")] * num_layers_ckpt
            head_dev = torch.device("cpu")

        def _ckpt_tensor_to_model_key(sk: str) -> str:
            if sk.startswith("model.embed_tokens."):
                return f"{lang_prefix}embed_tokens." + sk[len("model.embed_tokens.") :]
            if sk.startswith("model.layers."):
                return f"{lang_prefix}layers." + sk[len("model.layers.") :]
            if sk.startswith("visual.") and hasattr(te.model, "visual"):
                return f"model.{sk}"
            return sk

        def _target_device_for(sk: str) -> torch.device:
            if sk.startswith("model.layers."):
                return block_devs[int(sk.split(".")[2])]
            return head_dev

        state: dict[str, torch.Tensor] = {}
        f8_dtype = getattr(torch, "float8_e4m3fn", None)
        for raw_k in raw_keys:
            if raw_k.endswith((".comfy_quant", ".input_scale", ".scale_input")):
                continue
            t = f.get_tensor(raw_k)
            tk = _ckpt_tensor_to_model_key(raw_k)
            dev = _target_device_for(raw_k)

            if t.dtype in (torch.int8, torch.uint8) or (f8_dtype is not None and t.dtype == f8_dtype):
                state[tk] = t.to(dev)
            elif raw_k.endswith((".weight_scale", ".weight_scale_2")):
                state[tk] = t.to(dtype=torch.float32, device=dev)
            elif t.is_floating_point():
                state[tk] = t.to(dtype=dtype, device=dev)
            else:
                state[tk] = t.to(dev)

        missing, unexpected = te.load_state_dict(state, strict=False, assign=True)
        state.clear()
        gc.collect()

        # Passa pela checagem num_hidden_layers > 50 do diffusers encoders.py
        te.config.text_config.num_hidden_layers = max(64, num_layers_ckpt + 1)
        def target_meta_device(name):
            prefix = f"{lang_prefix}layers."
            if name.startswith(prefix):
                return block_devs[int(name.removeprefix(prefix).split(".")[0])]
            return head_dev

        _materialize_meta_tensors(te, Path(file_path).name, dtype=dtype, target_device=target_meta_device)

        on_gpu0 = sum(1 for d in block_devs if d.type == "cuda" and d.index == 0)
        on_gpu1 = sum(1 for d in block_devs if d.type == "cuda" and d.index == 1)
        on_cpu = sum(1 for d in block_devs if d.type == "cpu")
        print(
            f"[H3Engine] Text Encoder {Path(file_path).name} carregado "
            f"(faltando={len(missing)}, extras={len(unexpected)} | "
            f"camadas gpu0={on_gpu0}, gpu1={on_gpu1}, cpu={on_cpu})",
            flush=True,
        )

        if use_hooks and torch.cuda.is_available():
            stream_dev = torch.device(f"cuda:{torch.cuda.device_count() - 1}")
            _install_te_multi_gpu_hooks(lang_root.layers, lang_root.norm, stream_dev if on_cpu > 0 else None)

    return te


def _prepare_local_modular_repo(base_repo: str) -> str:
    """Se base_repo for diretório local, garante que modular_model_index.json aponte localmente (zero downloads)."""
    p = Path(base_repo)
    if not p.is_dir():
        return base_repo
    abs_p = str(p.resolve())
    for idx_name in ("modular_model_index.json", "model_index.json"):
        idx_file = p / idx_name
        if not idx_file.is_file():
            continue
        try:
            data = json.loads(idx_file.read_text(encoding="utf-8"))
            changed = False
            for val in data.values():
                if isinstance(val, list) and len(val) >= 3 and isinstance(val[2], dict):
                    sub = val[2].get("subfolder")
                    pm = val[2].get("pretrained_model_name_or_path")
                    if sub and (p / sub).is_dir() and pm != abs_p:
                        val[2]["pretrained_model_name_or_path"] = abs_p
                        changed = True
            if changed:
                idx_file.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except Exception:
            pass
    return abs_p


def _save_mp4_ffmpeg(video_frames, audio_tensor, sample_rate, output_path: Path, fps: int = FPS):
    """Fallback sem PyAV: exporta quadros + áudio estéreo para MP4 via ffmpeg."""
    import tempfile
    import wave
    import numpy as np

    if isinstance(video_frames, list):
        arr = np.stack([np.asarray(f.convert("RGB") if hasattr(f, "convert") else f) for f in video_frames], axis=0)
    else:
        t = video_frames
        if hasattr(t, "detach"):
            t = t.detach().cpu().numpy()
        arr = np.asarray(t)
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating) and arr.max() <= 1.5:
            arr = np.clip(arr * 255.0, 0, 255).round().astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)

    _, h, w, _ = arr.shape
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        ]
        if audio_tensor is not None and sample_rate:
            a = audio_tensor.detach().cpu().numpy() if hasattr(audio_tensor, "detach") else np.asarray(audio_tensor)
            if a.ndim == 1:
                a = a[None, :]
            a = np.clip(a, -1.0, 1.0)
            pcm = (a.T * 32767.0).round().astype("<i2")
            wav_path = Path(tmp) / "audio.wav"
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(int(pcm.shape[1]))
                wf.setsampwidth(2)
                wf.setframerate(int(sample_rate))
                wf.writeframes(pcm.tobytes())
            cmd += ["-i", str(wav_path), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(output_path)]
        else:
            cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", str(output_path)]

        proc = subprocess.run(cmd, input=arr.tobytes(), capture_output=True)
        if proc.returncode != 0:
            raise RuntimeError("ffmpeg falhou ao salvar MP4: " + proc.stderr.decode("utf-8", errors="ignore")[-400:])


class DemoEngine:
    name = "demo"
    description = "Modo demo (sem GPU): gera arquivos de teste para validar o fluxo."

    def run(self, job, out_dir: Path, progress):
        p = job["params"]
        seed = pick_seed(p.get("seed"))
        p["seed_used"] = seed
        out_dir.mkdir(parents=True, exist_ok=True)

        if p["mode"] == "image":
            from PIL import Image, ImageDraw

            w, h = snap32(p.get("width") or 768), snap32(p.get("height") or 768)
            p["width"], p["height"] = w, h
            rnd = random.Random(seed)
            c1 = tuple(rnd.randint(25, 220) for _ in range(3))
            c2 = tuple(rnd.randint(25, 220) for _ in range(3))
            img = Image.new("RGB", (w, h))
            d = ImageDraw.Draw(img)
            for y in range(h):
                t = y / max(1, h - 1)
                d.line([(0, y), (w, y)], fill=tuple(int(a + (b - a) * t) for a, b in zip(c1, c2)))
            for i in range(8):
                progress(i / 8, "gerando imagem (demo)…")
                time.sleep(0.15)
            name = f"{job['id']}.png"
            img.save(out_dir / name)
            return {"file": name, "kind": "image"}

        w = snap32(p.get("width") or 480)
        h = snap32(p.get("height") or 288)
        secs = max(1, min(15, float(p.get("seconds") or 5)))
        p["width"], p["height"] = w, h
        p["frames"] = snap_frames(secs)

        for i in range(10):
            progress(i / 10, "gerando vídeo (demo)…")
            time.sleep(0.2)
        name = f"{job['id']}.mp4"
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size={w}x{h}:rate={FPS}:duration={secs}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={300 + seed % 400}:duration={secs}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(out_dir / name),
        ]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError("ffmpeg falhou: " + r.stderr[-400:])
        return {"file": name, "kind": "video"}


def h3_stages(blocks):
    groups = {
        "text": {"before_encode", "text_encoder"},
        "encode": {"vae_encoder"},
        "denoise": {"before_denoise", "denoise", "after_denoise"},
        "decode": {"decode", "video_decode", "audio_decode"},
    }
    stages = {stage: [] for stage in groups}
    for name, block in blocks.sub_blocks.items():
        root = name.partition(".")[0]
        for stage, roots in groups.items():
            if root in roots:
                stages[stage].append(block)
    roots = {name.partition(".")[0] for name in blocks.sub_blocks}
    if not {"text_encoder", "denoise"}.issubset(roots) or not stages["decode"]:
        names = ", ".join(blocks.sub_blocks)
        raise RuntimeError(f"Pipeline H3 incompatível ({names}). Atualize o notebook e instale python/requirements.txt.")
    return stages


def _make_cpu_timestep_wrapper(orig_fn):
    def build_on_cpu(*args, **kwargs):
        import torch

        cpu = torch.device("cpu")
        return orig_fn(*_to_device(args, cpu), **_to_device(kwargs, cpu))

    build_on_cpu._h3_aligned = True
    return build_on_cpu


def _make_packed_sequence_wrapper(orig_fn):
    def build_packed_aligned(*args, **kwargs):
        import torch

        target_dev = _first_cuda_device((args, kwargs))
        if target_dev is None:
            kw_dev = kwargs.get("device")
            if kw_dev is not None:
                d = torch.device(kw_dev)
                if d.type == "cuda":
                    target_dev = d
        if target_dev is None:
            target_dev = torch.device("cpu")

        try:
            return orig_fn(
                *_to_device(args, target_dev),
                **_to_device(kwargs, target_dev),
            )
        except RuntimeError as exc:
            msg = str(exc)
            if not any(k in msg for k in ("same device", "Expected all tensors", "different devices", "indexed tensor")):
                raise
            cpu = torch.device("cpu")
            cpu_args = _to_device(args, cpu)
            cpu_kwargs = _to_device(kwargs, cpu)
            if "device" in cpu_kwargs and cpu_kwargs["device"] is not None:
                cpu_kwargs["device"] = cpu
            out = orig_fn(*cpu_args, **cpu_kwargs)
            return _to_device(out, target_dev)

    build_packed_aligned._h3_aligned = True
    return build_packed_aligned


def _wrap_block_method(target, attr_name: str, make_wrapper):
    import inspect

    cls = target if isinstance(target, type) else type(target)
    static_attr = inspect.getattr_static(cls, attr_name, None)
    if static_attr is not None:
        if isinstance(static_attr, staticmethod):
            raw_fn = static_attr.__func__
            if callable(raw_fn) and not getattr(raw_fn, "_h3_aligned", False):
                setattr(cls, attr_name, staticmethod(make_wrapper(raw_fn)))
        elif isinstance(static_attr, classmethod):
            raw_fn = static_attr.__func__
            if callable(raw_fn) and not getattr(raw_fn, "_h3_aligned", False):
                setattr(cls, attr_name, classmethod(make_wrapper(raw_fn)))
        elif callable(static_attr) and not getattr(static_attr, "_h3_aligned", False):
            setattr(cls, attr_name, make_wrapper(static_attr))

    if not isinstance(target, type):
        inst_dict = getattr(target, "__dict__", None)
        if isinstance(inst_dict, dict) and attr_name in inst_dict:
            inst_fn = inst_dict[attr_name]
            if callable(inst_fn) and not getattr(inst_fn, "_h3_aligned", False):
                setattr(target, attr_name, make_wrapper(inst_fn))


def align_timestep_indices(block, _visited=None):
    if _visited is None:
        _visited = set()
        try:
            import importlib

            bd_mod = importlib.import_module("diffusers.modular_pipelines.minimax_h3.before_denoise")
            for obj in vars(bd_mod).values():
                if isinstance(obj, type):
                    _wrap_block_method(obj, "build_row_timesteps", _make_cpu_timestep_wrapper)
                    _wrap_block_method(obj, "build_packed_sequence", _make_packed_sequence_wrapper)
        except Exception:
            pass

    if block is None or id(block) in _visited:
        return
    _visited.add(id(block))

    if hasattr(block, "build_row_timesteps"):
        _wrap_block_method(block, "build_row_timesteps", _make_cpu_timestep_wrapper)
    if hasattr(block, "build_packed_sequence"):
        _wrap_block_method(block, "build_packed_sequence", _make_packed_sequence_wrapper)

    for attr in ("sub_blocks", "_sub_blocks", "blocks"):
        col = getattr(block, attr, None)
        if isinstance(col, dict):
            for child in col.values():
                align_timestep_indices(child, _visited)
        elif isinstance(col, (list, tuple)):
            for child in col:
                align_timestep_indices(child, _visited)


def _safetensors_catalog(directory):
    if not directory or not directory.is_dir():
        return {}
    root = directory.resolve()
    return {
        file.name: file.resolve() for file in sorted(root.glob("*.safetensors"))
        if file.is_file() and file.resolve().parent == root and not file.with_suffix(file.suffix + ".aria2").exists()
    }


def _lora_targets(transformer, filename):
    from safetensors.torch import load_file

    groups = {}
    for key, tensor in load_file(str(filename)).items():
        match = re.fullmatch(r"(.+)\.(lora_A\.weight|lora_B\.weight|lora_down\.weight|lora_up\.weight|alpha)", key)
        if not match:
            raise ValueError(f"{Path(filename).name}: formato LoRA não suportado (use LoRA linear H3).")
        source, part = match.groups()
        groups.setdefault(source, {})[part.split(".")[0]] = tensor

    modules = dict(transformer.named_modules())
    for source, weights in groups.items():
        down = weights.get("lora_A", weights.get("lora_down"))
        up = weights.get("lora_B", weights.get("lora_up"))
        if down is None or up is None or down.ndim != 2 or up.ndim != 2 or not down.shape[0] or up.shape[1] != down.shape[0]:
            raise ValueError(f"LoRA H3 sem um par linear válido em {source}.")
        name = _map_comfy_key(_strip_prefix(source))
        alpha = float(weights["alpha"].item()) / down.shape[0] if "alpha" in weights else 1.0
        if name.endswith(".attn.qkv_proj"):
            prefix = name.removesuffix("qkv_proj")
            targets = zip((f"{prefix}{part}" for part in ("to_q", "to_k", "to_v")), up.chunk(3))
        elif name.endswith(".mlp.fc1"):
            targets = [(name.replace(".mlp.fc1", ".ff.net.0.proj"), up.roll(up.shape[0] // 2, dims=0))]
        else:
            targets = [(name, up)]
        for target, up_weight in targets:
            if target.startswith("time_embedder.") and hasattr(getattr(transformer, "time_embedder", None), "adaln_t_table"):
                continue
            module = modules.get(target)
            if (module is None or getattr(module, "in_features", None) != down.shape[1]
                    or getattr(module, "out_features", None) != up_weight.shape[0]):
                raise ValueError(f"LoRA incompatível com este checkpoint: {target}.")
            yield module, down, up_weight, alpha
    if not groups:
        raise ValueError("Arquivo LoRA vazio.")


@contextmanager
def apply_loras(transformer, specs):
    if not specs:
        yield
        return
    from torch.nn.functional import linear

    handles = []

    def delta_hook(down, up, scale):
        cache = {}

        def apply_delta(_module, args, output):
            placement = (output.device, output.dtype)
            if placement not in cache:
                cache[placement] = down.to(*placement), up.to(*placement)
            adapter_down, adapter_up = cache[placement]
            return output + scale * linear(linear(args[0].to(*placement), adapter_down), adapter_up)

        return apply_delta

    try:
        for filename, strength in specs:
            if strength:
                for module, down, up, alpha in _lora_targets(transformer, filename):
                    handles.append(module.register_forward_hook(delta_hook(down, up, strength * alpha)))
        yield
    finally:
        for handle in handles:
            handle.remove()


class H3Engine:
    name = "h3"

    def __init__(self):
        self.base_repo = _prepare_local_modular_repo(os.environ.get("H3_REPO", "MiniMaxAI/MiniMax-H3"))
        self.text_repo = os.environ.get("H3_TEXT_REPO", "").strip()
        self.text_file = os.environ.get("H3_TEXT_FILE", "").strip()
        self.vae_file = os.environ.get("H3_VAE_FILE", "").strip()
        self.audio_vae_file = os.environ.get("H3_AUDIO_VAE_FILE", "").strip()
        self.transformer_file = os.environ.get("H3_TRANSFORMER_FILE", "").strip()
        self.model_dir = Path(os.environ["H3_MODELS_DIR"]) if os.environ.get("H3_MODELS_DIR") else (Path(self.transformer_file).parent if self.transformer_file else None)
        self.lora_dir = Path(os.environ.get("H3_LORAS_DIR", "")) if os.environ.get("H3_LORAS_DIR") else None
        self.image_repo = os.environ.get("H3_IMAGE_REPO", "").strip()
        self.offload = os.environ.get("H3_OFFLOAD", "group")
        self.low_ram = use_low_ram_mode()
        self.repo = Path(self.transformer_file).name if self.transformer_file else self.base_repo
        default_steps_env = os.environ.get("H3_DEFAULT_STEPS", "").strip()
        self.default_steps = int(default_steps_env) if default_steps_env else None
        self.description = (
            f"MiniMax-H3 ({self.repo})"
            if self.transformer_file
            else f"MiniMax-H3 ({self.base_repo}) via diffusers."
        )
        self.pipe = None
        self.manager = None
        self.loaded = None

    def _models(self):
        models = _safetensors_catalog(self.model_dir)
        if self.transformer_file and Path(self.transformer_file).is_file():
            file = Path(self.transformer_file)
            models[file.name] = file
        return models

    def catalog(self):
        return {
            "models": [{"id": name, "modes": ["ref2va"] if "ref2va" in name.lower() else ["t2va", "fl2va"],
                        "steps": self.default_steps or (8 if "turbo" in name.lower() else None)} for name in self._models()],
            "loras": list(_safetensors_catalog(self.lora_dir)),
            "defaultModel": Path(self.transformer_file).name if self.transformer_file else None,
            "imageEnabled": bool(self.image_repo),
            "samplers": ["h3-euler"],
        }

    def _resolve_loras(self, specs):
        local = _safetensors_catalog(self.lora_dir)
        resolved = []
        for spec in specs:
            if spec["scale"] == 0:
                continue
            source = spec["source"]
            if source in local:
                resolved.append((local[source], spec["scale"]))
                continue
            match = re.fullmatch(r"([\w.-]+/[\w.-]+)::([\w./-]+\.safetensors)", source)
            if not match or any(part in {"", ".", ".."} for part in match[2].split("/")):
                raise ValueError("Selecione um LoRA do catálogo ou informe autor/repo::arquivo.safetensors.")
            from huggingface_hub import hf_hub_download

            resolved.append((hf_hub_download(repo_id=match[1], filename=match[2]), spec["scale"]))
        return resolved

    def _configure_schedulers(self, pipe, params):
        for name, key in (("scheduler", "video_shift"), ("audio_scheduler", "audio_shift")):
            scheduler = getattr(pipe, name)
            shift = params.get(key)
            scheduler.set_shift(shift if shift is not None else scheduler.config.shift)

    def _unload(self):
        self.pipe = None
        self.manager = None
        self.loaded = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                for i in range(torch.cuda.device_count()):
                    with torch.cuda.device(i):
                        torch.cuda.empty_cache()
        except Exception:
            pass

    def _free_gpu(self):
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                for i in range(torch.cuda.device_count()):
                    with torch.cuda.device(i):
                        torch.cuda.empty_cache()
        except Exception:
            pass

    def _load_text_encoder(self, pipe, dtype):
        if self.text_file and os.path.isfile(self.text_file):
            te = load_single_text_encoder_model(self.base_repo, self.text_file, dtype, use_hooks=True)
            pipe.update_components(text_encoder=te)
        elif self.text_repo:
            import torch
            from transformers import AutoConfig, Qwen3VLForConditionalGeneration

            cfg = AutoConfig.from_pretrained(self.text_repo)
            qcfg = getattr(cfg, "quantization_config", None)
            if isinstance(qcfg, dict) and qcfg.get("quant_method") == "bitsandbytes":
                qcfg["bnb_4bit_compute_dtype"] = "float16" if dtype == torch.float16 else "bfloat16"

            te = Qwen3VLForConditionalGeneration.from_pretrained(
                self.text_repo,
                config=cfg,
                device_map="auto" if torch.cuda.is_available() else None,
                low_cpu_mem_usage=True,
            )
            pipe.update_components(text_encoder=te)
        else:
            pipe.load_components(names=["text_encoder"], dtype=dtype)

    def _load_vaes(self, pipe, workflow, dtype):
        import torch

        need = set(getattr(pipe, "component_names", []) or [])
        fallback = []
        if "vae" in need:
            if self.vae_file and os.path.isfile(self.vae_file):
                pipe.update_components(vae=load_single_video_vae_model(self.base_repo, self.vae_file, dtype))
            else:
                fallback.append("vae")
        if "audio_vae" in need:
            if self.audio_vae_file and os.path.isfile(self.audio_vae_file):
                pipe.update_components(audio_vae=load_single_audio_vae_model(self.base_repo, self.audio_vae_file))
            else:
                fallback.append("audio_vae")
        if fallback:
            pipe.load_components(names=fallback, dtype={"vae": dtype, "audio_vae": torch.float32})

    def _populate_state(self, pipe, kwargs):
        from diffusers.modular_pipelines import PipelineState

        state = PipelineState()
        passed = kwargs.copy()
        for param in pipe._blocks.inputs:
            name = param.name
            default = param.default
            ktype = param.kwargs_type
            if name in passed:
                state.set(name, passed.pop(name), ktype)
            elif ktype is not None and ktype in passed:
                kdict = passed.pop(ktype)
                for k, v in kdict.items():
                    state.set(k, v, ktype)
            elif name is not None and name not in state.values and default is not None:
                state.set(name, default, ktype)
        return state

    def _run_stage_blocks(self, pipe, state, blocks):
        import torch

        with torch.no_grad():
            for block in blocks:
                pipe, state = block(pipe, state)
        return pipe, state

    def _run_low_ram(self, workflow, kwargs, checkpoint, lora_specs, params, progress):
        """Executa MiniMax-H3 por estágios (TextEncoder -> VaeEncode -> Transformer -> VaeDecode) para caber em 29 GB RAM."""
        import torch
        from diffusers import ModularPipeline

        dtype = pick_dtype()
        if dtype == torch.bfloat16:
            _install_t4_bf16_sdpa()
        exec_dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        self._unload()

        pipe = ModularPipeline.from_pretrained(self.base_repo, workflow=workflow)
        stages = h3_stages(pipe.blocks)
        for stage_blocks in stages.values():
            for b in stage_blocks:
                align_timestep_indices(b)
        if hasattr(pipe, "_blocks"):
            align_timestep_indices(pipe._blocks)
        align_timestep_indices(pipe.blocks)
        light_names = [n for n in ("tokenizer", "processor", "scheduler", "audio_scheduler", "image_processor", "video_processor") if n in getattr(pipe, "component_names", [])]
        if light_names:
            pipe.load_components(names=light_names, dtype=dtype)
        self._configure_schedulers(pipe, params)

        state = self._populate_state(pipe, kwargs)

        # 1. Prepara prompt / referências e codifica texto (Qwen3-VL-32B em bf16 para evitar overflow em fp16)
        te_dtype = torch.bfloat16 if (dtype == torch.float16 and _supports_bf16()) else dtype
        print(f"[H3Engine] Estágio 1/4: Text Encoder ({te_dtype})", flush=True)
        progress(0.03, "carregando codificador Qwen3-VL…")
        self._load_text_encoder(pipe, te_dtype)
        if not (self.text_repo or self.text_file) and torch.cuda.is_available():
            from diffusers.hooks import apply_group_offloading

            apply_group_offloading(
                pipe.text_encoder.model,
                offload_type="leaf_level",
                onload_device=exec_dev,
                offload_device=torch.device("cpu"),
                use_stream=True,
            )

        progress(0.08, "codificando prompt…")
        pipe, state = self._run_stage_blocks(pipe, state, stages["text"])
        _move_pipeline_state(state, torch.device("cpu"))
        for k in ("prompt_embeds", "text_embeds", "encoder_hidden_states", "prompt_embeds_mask", "text_token_tags"):
            t = state.values.get(k)
            if isinstance(t, torch.Tensor) and t.numel() > 0:
                if t.is_floating_point():
                    tf = t.float()
                    print(
                        f"[H3Engine] {k}: shape={tuple(t.shape)} dtype={t.dtype} "
                        f"min={tf.min().item():.3g} max={tf.max().item():.3g} finite={torch.isfinite(tf).all().item()}",
                        flush=True,
                    )
                else:
                    print(
                        f"[H3Engine] {k}: shape={tuple(t.shape)} dtype={t.dtype} "
                        f"nonzero={int(t.bool().sum().item())}",
                        flush=True,
                    )
        if te_dtype != dtype:
            def _cast_to_dtype(obj):
                if isinstance(obj, torch.Tensor) and obj.is_floating_point() and obj.dtype != dtype:
                    return (obj.clamp(-65500.0, 65500.0) if dtype == torch.float16 else obj).to(dtype)
                if isinstance(obj, tuple):
                    return tuple(_cast_to_dtype(x) for x in obj)
                if isinstance(obj, list):
                    return [_cast_to_dtype(x) for x in obj]
                if isinstance(obj, dict):
                    return {key: _cast_to_dtype(val) for key, val in obj.items()}
                return obj

            if hasattr(state, "values") and isinstance(state.values, dict):
                state.values.update(_cast_to_dtype(state.values))
            if hasattr(state, "intermediates") and isinstance(state.intermediates, dict):
                state.intermediates.update(_cast_to_dtype(state.intermediates))

        pipe.update_components(text_encoder=None)
        self._free_gpu()

        # 2. Codifica keyframes / referências no VAE (somente fl2va / ref2va)
        if workflow != "t2va" and stages["encode"]:
            print("[H3Engine] Estágio 2/4: VAE Encoder", flush=True)
            progress(0.14, "codificando quadros/referências no VAE…")
            self._load_vaes(pipe, workflow, dtype)
            if hasattr(pipe, "vae") and pipe.vae is not None:
                if hasattr(pipe.vae, "enable_tiling"):
                    pipe.vae.enable_tiling()
                if torch.cuda.is_available():
                    pipe.vae.to(exec_dev)
            if hasattr(pipe, "audio_vae") and pipe.audio_vae is not None and torch.cuda.is_available():
                pipe.audio_vae.to(exec_dev)
            pipe, state = self._run_stage_blocks(pipe, state, stages["encode"])
            _move_pipeline_state(state, torch.device("cpu"))
            pipe.update_components(vae=None, audio_vae=None)
            self._free_gpu()

        # 3. Denoising com checkpoint MiniMax-H3 / Dasiwa / PinkCherry / 10Eros
        model_name = checkpoint.name if checkpoint else self.repo
        v_shift = getattr(getattr(pipe, "scheduler", None), "config", None)
        v_shift_val = params.get("video_shift") if params.get("video_shift") is not None else getattr(v_shift, "shift", None)
        a_shift = getattr(getattr(pipe, "audio_scheduler", None), "config", None)
        a_shift_val = params.get("audio_shift") if params.get("audio_shift") is not None else getattr(a_shift, "shift", None)
        lora_desc = ", ".join(f"{Path(p).name}@{s}" for p, s in lora_specs) if lora_specs else "nenhum"
        res_desc = f"{kwargs.get('width')}x{kwargs.get('height')}" if kwargs.get("width") and kwargs.get("height") else "auto"
        kf_desc = (
            "+".join(k for k, present in (("start", bool(kwargs.get("image"))), ("end", bool(kwargs.get("last_image")))) if present) or "none"
            if workflow == "fl2va" else workflow
        )
        print(
            f"[H3Engine] Estágio 3/4: Denoise ({model_name}) | modo={workflow} keyframes={kf_desc} res={res_desc} "
            f"frames={kwargs.get('num_frames')} steps={params.get('steps') or 'padrão'} "
            f"shift=(v:{v_shift_val}, a:{a_shift_val}) loras=[{lora_desc}]",
            flush=True,
        )
        if "turbo" in model_name.lower() and any(
            ("turbo" in Path(p).name.lower() or "lightx2v" in Path(p).name.lower()) and s != 0
            for p, s in lora_specs
        ):
            print(
                "[H3Engine] AVISO: LoRA Turbo/LightX2V empilhado sobre checkpoint Turbo pode distorcer movimento e degradar a fala.",
                flush=True,
            )
        progress(0.18, f"carregando {model_name} na GPU…")
        transformer_name = "transformer_ref" if workflow == "ref2va" else "transformer"
        if checkpoint:
            tr = load_single_transformer_model(
                self.base_repo,
                str(checkpoint),
                dtype,
                use_hooks=True,
                subfolder=transformer_name,
            )
            pipe.update_components(**{transformer_name: tr})
        else:
            pipe.load_components(names=[transformer_name], dtype=dtype)
            tr = getattr(pipe, transformer_name)
            tr.enable_group_offload(onload_device=exec_dev, offload_device=torch.device("cpu"),
                                    offload_type="block_level", num_blocks_per_group=1)

        _move_pipeline_state(state, exec_dev)
        with apply_loras(tr, lora_specs):
            progress(0.25, "gerando vídeo + áudio…")
            pipe, state = self._run_stage_blocks(pipe, state, stages["denoise"])
        _move_pipeline_state(state, torch.device("cpu"))
        for k in ("latents", "audio_latents"):
            t = state.values.get(k)
            if isinstance(t, torch.Tensor) and t.numel() > 0:
                tf = t.float()
                print(
                    f"[H3Engine] {k}: shape={tuple(t.shape)} dtype={t.dtype} "
                    f"min={tf.min().item():.3g} max={tf.max().item():.3g} finite={torch.isfinite(tf).all().item()}",
                    flush=True,
                )

        pipe.update_components(**{transformer_name: None})
        del tr
        self._free_gpu()

        # 4. Decodificação final de Vídeo + Áudio
        print("[H3Engine] Estágio 4/4: VAE Decode", flush=True)
        progress(0.88, "decodificando vídeo e áudio no VAE…")
        self._load_vaes(pipe, workflow, dtype)
        if hasattr(pipe, "vae") and pipe.vae is not None:
            if hasattr(pipe.vae, "enable_tiling"):
                pipe.vae.enable_tiling()
            if torch.cuda.is_available():
                pipe.vae.to(exec_dev)
        if hasattr(pipe, "audio_vae") and pipe.audio_vae is not None and torch.cuda.is_available():
            pipe.audio_vae.to(exec_dev)

        for k in ("latents", "audio_latents"):
            if k in state.values and isinstance(state.values[k], torch.Tensor):
                state.values[k] = state.values[k].to(exec_dev)

        pipe, state = self._run_stage_blocks(pipe, state, stages["decode"])

        res = {
            "videos": state.values.get("videos"),
            "audio": state.values.get("audio"),
            "sampling_rate": state.values.get("sampling_rate"),
        }
        pipe.update_components(vae=None, audio_vae=None)
        self._free_gpu()
        return res

    def _ensure(self, workflow, progress):
        if self.loaded == workflow:
            return
        progress(0.0, f"carregando modelo ({workflow})… a primeira vez demora")
        self._unload()
        import torch
        from diffusers import ComponentsManager, ModularPipeline

        dtype = pick_dtype()
        if dtype == torch.bfloat16:
            _install_t4_bf16_sdpa()
        kw = {}
        if self.offload == "auto":
            self.manager = ComponentsManager()
            kw["components_manager"] = self.manager

        if workflow == "image":
            target_repo = self.image_repo or self.base_repo
            pipe = ModularPipeline.from_pretrained(target_repo, **kw)
            pipe.load_components(dtype=dtype)
        else:
            pipe = ModularPipeline.from_pretrained(self.base_repo, workflow=workflow, **kw)
            has_custom = bool(
                (self.transformer_file and os.path.isfile(self.transformer_file))
                or (self.text_file and os.path.isfile(self.text_file))
                or self.text_repo
                or self.vae_file
                or self.audio_vae_file
            )
            if has_custom:
                progress(0.02, f"carregando componentes base e {self.repo}…")
                comp_names = getattr(pipe, "component_names", None)
                if comp_names:
                    skip = set()
                    if self.transformer_file and os.path.isfile(self.transformer_file):
                        skip.update({"transformer", "transformer_ref"})
                    if self.text_repo or self.text_file:
                        skip.add("text_encoder")
                    if self.vae_file:
                        skip.add("vae")
                    if self.audio_vae_file:
                        skip.add("audio_vae")
                    support_names = [n for n in comp_names if n not in skip]
                    if support_names:
                        pipe.load_components(names=support_names, dtype=dtype)
                if self.text_file or self.text_repo:
                    self._load_text_encoder(pipe, dtype)
                if self.vae_file or self.audio_vae_file:
                    self._load_vaes(pipe, workflow, dtype)
                if self.transformer_file and os.path.isfile(self.transformer_file):
                    tr = load_single_transformer_model(
                        self.base_repo,
                        self.transformer_file,
                        dtype,
                        use_hooks=(self.offload == "none"),
                        subfolder="transformer_ref" if workflow == "ref2va" else "transformer",
                    )
                    if workflow == "ref2va":
                        pipe.update_components(transformer_ref=tr)
                    else:
                        pipe.update_components(transformer=tr)
            else:
                pipe.load_components(workflow=workflow, dtype=dtype)

        if self.offload == "auto":
            self.manager.enable_auto_cpu_offload(device="cuda", memory_reserve_margin="12GB")
        elif self.offload == "group":
            from diffusers.hooks import apply_group_offloading

            dev = dict(
                onload_device=torch.device("cuda"),
                offload_device=torch.device("cpu"),
                use_stream=True,
            )
            tr = getattr(pipe, "transformer_ref", None) if workflow == "ref2va" else None
            tr = tr if tr is not None else getattr(pipe, "transformer", None)
            if tr is not None and not self.transformer_file:
                tr.requires_grad_(False)
                tr.enable_group_offload(offload_type="block_level", num_blocks_per_group=1, **dev)
            if hasattr(pipe, "text_encoder") and pipe.text_encoder is not None and not (self.text_repo or self.text_file):
                pipe.text_encoder.requires_grad_(False)
                apply_group_offloading(pipe.text_encoder.model, offload_type="leaf_level", **dev)
            if hasattr(pipe, "vae") and pipe.vae is not None:
                if hasattr(pipe.vae, "enable_tiling"):
                    pipe.vae.enable_tiling()
                pipe.vae.to("cuda")
            if hasattr(pipe, "audio_vae") and pipe.audio_vae is not None:
                pipe.audio_vae.to("cuda")
        else:
            if not self.transformer_file:
                pipe.to("cuda")

        if workflow != "image" and hasattr(pipe, "blocks"):
            align_timestep_indices(pipe.blocks)
        self.pipe, self.loaded = pipe, workflow

    def run(self, job, out_dir: Path, progress):
        import torch

        p = job["params"]
        mode = p["mode"]
        if not torch.cuda.is_available():
            raise RuntimeError("O motor H3 precisa de uma GPU CUDA. Ative a GPU no notebook.")
        seed = pick_seed(p.get("seed"))
        p["seed_used"] = seed

        if mode == "image":
            if not self.image_repo:
                raise RuntimeError(
                    "Defina H3_IMAGE_REPO com um repositório compatível para imagens ou use os modos de vídeo do MiniMax-H3."
                )
            self._ensure("image", progress)
            w, h = snap32(p.get("width") or 768), snap32(p.get("height") or 768)
            p["width"], p["height"] = w, h
            kwargs = dict(
                prompt=p["prompt"],
                width=w,
                height=h,
                generator=torch.Generator().manual_seed(seed),
            )
            if p.get("steps"):
                kwargs["num_inference_steps"] = int(p["steps"])
            elif self.default_steps:
                kwargs["num_inference_steps"] = self.default_steps
            if p.get("guidance") is not None:
                if not any(param.name == "guidance_scale" for param in self.pipe.blocks.inputs):
                    raise ValueError("O pipeline de imagem selecionado não expõe CFG.")
                kwargs["guidance_scale"] = p["guidance"]
            progress(0.1, "gerando imagem…")
            result = self.pipe(**kwargs)
            img = result.images[0] if hasattr(result, "images") else result["images"][0]
            out_dir.mkdir(parents=True, exist_ok=True)
            name = f"{job['id']}.png"
            img.save(out_dir / name)
            return {"file": name, "kind": "image"}

        workflow = {"t2va": "t2va", "fl2va": "fl2va", "ref2va": "ref2va"}[mode]
        selected = p.get("model") or (Path(self.transformer_file).name if self.transformer_file else None)
        checkpoint = self._models().get(selected) if selected else None
        if selected and checkpoint is None:
            raise ValueError("Checkpoint indisponível. Atualize o catálogo no Estúdio.")
        if checkpoint and (("ref2va" in selected.lower()) != (workflow == "ref2va")):
            raise ValueError("Selecione um checkpoint compatível com o modo; Referências exige um checkpoint ref2va.")
        p["model"] = selected
        p["sampler"] = "h3-euler"
        p["guidance"] = 1.0

        frames = snap_frames(p.get("seconds") or 5)
        p["frames"] = frames
        kwargs = dict(
            prompt=p["prompt"],
            num_frames=frames,
            generator=torch.Generator().manual_seed(seed),
        )
        if p.get("width") and p.get("height"):
            w, h = snap32(p["width"]), snap32(p["height"])
            p["width"], p["height"] = w, h
            kwargs["width"], kwargs["height"] = w, h
        steps = p.get("steps") or self.default_steps or (8 if selected and "turbo" in selected.lower() else None)
        if steps:
            p["steps"] = steps
            kwargs["num_inference_steps"] = steps + 1

        files = job["files"]
        if mode == "fl2va":
            from diffusers.utils import load_image

            if files.get("image"):
                kwargs["image"] = load_image(files["image"])
            if files.get("last_image"):
                kwargs["last_image"] = load_image(files["last_image"])
            if "image" not in kwargs and "last_image" not in kwargs:
                raise RuntimeError("Envie ao menos o primeiro ou o último quadro.")
        elif mode == "ref2va":
            from diffusers.modular_pipelines.minimax_h3 import (
                MiniMaxH3AudioReference,
                MiniMaxH3ImageReference,
                MiniMaxH3VideoReference,
            )

            cls = {
                "image": MiniMaxH3ImageReference,
                "video": MiniMaxH3VideoReference,
                "audio": MiniMaxH3AudioReference,
            }
            refs = [cls[r["kind"]].from_file(r["path"]) for r in files.get("refs", [])]
            if not refs:
                raise RuntimeError("Envie ao menos uma referência (imagem, vídeo ou áudio).")
            kwargs["references"] = refs

        lora_specs = self._resolve_loras(p.get("loras", []))

        if self.low_ram or checkpoint or self.text_file or self.text_repo or self.vae_file or self.audio_vae_file:
            results = self._run_low_ram(workflow, kwargs, checkpoint, lora_specs, p, progress)
        else:
            self._ensure(workflow, progress)
            self._configure_schedulers(self.pipe, p)
            kwargs["output"] = ["videos", "audio", "sampling_rate"]
            lora_desc = ", ".join(f"{Path(lp).name}@{ls}" for lp, ls in lora_specs) if lora_specs else "nenhum"
            print(
                f"[H3Engine] Denoise ({self.repo}) | modo={workflow} frames={frames} "
                f"steps={p.get('steps') or 'padrão'} loras=[{lora_desc}]",
                flush=True,
            )
            transformer = getattr(self.pipe, "transformer_ref" if workflow == "ref2va" else "transformer")
            with apply_loras(transformer, lora_specs):
                progress(0.05, "gerando vídeo + áudio…")
                results = self.pipe(**kwargs)

        progress(0.97, "salvando mp4…")
        out_dir.mkdir(parents=True, exist_ok=True)
        name = f"{job['id']}.mp4"
        video_frames = results["videos"][0]
        if hasattr(video_frames, "detach"):
            video_frames = video_frames.detach().float().cpu()
        audio_tensor = results["audio"][0] if results.get("audio") is not None else None
        if audio_tensor is not None and hasattr(audio_tensor, "detach"):
            audio_tensor = audio_tensor.detach().float().cpu()
        sr = results.get("sampling_rate")
        if audio_tensor is not None and hasattr(audio_tensor, "numel") and audio_tensor.numel() > 0:
            print(
                f"[H3Engine] Áudio exportado: shape={tuple(audio_tensor.shape)} sr={sr} "
                f"min={audio_tensor.min().item():.3g} max={audio_tensor.max().item():.3g}",
                flush=True,
            )
        try:
            from diffusers.utils.export_utils import encode_video

            encode_video(
                video_frames,
                fps=FPS,
                output_path=str(out_dir / name),
                audio=audio_tensor,
                audio_sample_rate=sr,
            )
        except Exception as enc_err:
            print(f"[H3Engine] Fallback ffmpeg para exportar MP4 ({enc_err})", flush=True)
            _save_mp4_ffmpeg(video_frames, audio_tensor, sr, out_dir / name, FPS)
        return {"file": name, "kind": "video"}


def make_engine():
    want = os.environ.get("H3_ENGINE", "auto").lower()
    if want == "demo":
        return DemoEngine()
    if want == "h3":
        return H3Engine()
    try:
        import diffusers  # noqa: F401
        import torch

        if torch.cuda.is_available():
            return H3Engine()
    except Exception:
        pass
    return DemoEngine()
