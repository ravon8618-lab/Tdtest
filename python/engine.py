"""Motores de geração do H3 Studio.

DemoEngine       -> gera arquivos de teste (ffmpeg/PIL) sem GPU.
Wan2GPH3Engine   -> executa MiniMax-H3 via DeepBeepMeep/Wan2GP (INT8 ConvRot + Qwen3-VL GGUF
                    com Tensor Parallel 2x T4, mmgp offload profile 4 e decode paralelo em 2 GPUs).
H3Engine         -> fallback legado via diffusers (ModularPipeline).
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
    """O H3 aceita num_frames = 17*n + 5 (73 frames ~ 3s, 124 frames ~ 5s a 24 fps)."""
    target = max(3 * FPS, min(15 * FPS, round(seconds * FPS)))
    n = max(4, min((15 * FPS - 5) // 17, math.ceil((target - 5) / 17)))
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


_W2G_LORA_CATALOG = {
    "Realism People (fal)": {
        "repo": "fal/MiniMax-H3-Realism-People-LoRA",
        "file": "h3-realism-people-t2v-i2v-r2v.safetensors",
        "scale": 1.0,
        "trigger": "r34l1sm",
    },
    "Camera Motion": {
        "repo": "Jojocodex/minimax-h3-Camera-Motion-lora",
        "file": "camera_motion_h3_lora_v1_3000_pruned.safetensors",
        "scale": 0.9,
        "trigger": "camera motion",
    },
    "360° Orbit (FLF2V)": {
        "repo": "pablodawson/MiniMax-H3-360-Orbit-LoRA",
        "file": "minimax_h3_flf2v_lora_v1.safetensors",
        "scale": 1.0,
        "trigger": "One frozen instant. Only the camera moves. In a continuous 360 orbit.",
    },
    "Weapon Combat (BUNNY)": {
        "repo": "JOKER141/MiniMax-H3-Weapon-Combat-LoRA",
        "file": "Bunny_weapon_combatV1.safetensors",
        "scale": 1.0,
        "trigger": "BUNNY",
    },
    "Spatial & Physics": {
        "repo": "Jojocodex/minimax-h3-spatial-physics-lora",
        "file": "wushu_spatial_physics_clean_3000_pruned.safetensors",
        "scale": 0.4,
        "trigger": "",
    },
    "Natural Face & Speech": {
        "repo": "vpakarinen/natural-face-speech-h3-lora",
        "file": "natural_face_speech_h3_lora_v2_500.safetensors",
        "scale": 0.7,
        "trigger": "",
    },
    "Studio 1939 Animation": {
        "repo": "lovis93/studio-1939-old-animation-lora-minimax-h3",
        "file": "studio1939-light.safetensors",
        "scale": 1.0,
        "trigger": "gulliv3r,",
    },
    "Anime Motion": {
        "repo": "prithivMLmods/MiniMax-H3-I2V-Anime-Motion-LoRA",
        "file": "MiniMax-H3-I2V-Anime-Motion-LoRA-1400.safetensors",
        "scale": 1.0,
        "trigger": "Anime-Motion",
    },
    "VHS Tape (1980s)": {
        "repo": "KennethFal/vh5tape-vhs-lora-minimax-h3",
        "file": "vh5tape.safetensors",
        "scale": 1.0,
        "trigger": "vh5tape, worn VHS tape recording with visible tape damage.",
    },
}

_STRUCTURED_H3_RE = re.compile(r"(integrated_multimodal_description:|detailed_description:|subject_definitions:)")


def _discover_wan2gp_dir() -> str:
    candidates = [
        os.environ.get("H3_WAN2GP_DIR", "").strip(),
        "/tmp/.sys_core/.runtime_lib/Wan2GP",
        "/content/.sys_core/.runtime_lib/Wan2GP",
        str(Path(__file__).resolve().parent.parent / "Wan2GP"),
    ]
    for cand in candidates:
        if cand and Path(cand).is_dir() and (Path(cand) / "models" / "minimax_h3").is_dir():
            return str(Path(cand).resolve())
    return ""


def _load_h3_settings_file():
    candidates = [
        os.environ.get("H3_SETTINGS_FILE", "").strip(),
        "/tmp/.sys_core/.runtime_lib/h3_settings.json",
        "/content/.sys_core/.runtime_lib/h3_settings.json",
    ]
    for cand in candidates:
        if cand and Path(cand).is_file():
            try:
                data = json.loads(Path(cand).read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    for k, v in data.items():
                        if isinstance(v, str) and v and k not in os.environ:
                            os.environ[k] = v
                    break
            except Exception:
                pass


def _is_non_dit_safetensor(path: Path) -> bool:
    name = path.name.lower()
    return (
        "video_vae" in name
        or "audio_vae" in name
        or "qwen3vl" in name
        or "text_encoder" in name
        or name.endswith(("_vae_fp16.safetensors", "_vae_fp32.safetensors", "_vae_int8.safetensors"))
    )


def _scan_safetensors_recursive(directory: Path | None, *, exclude_non_dit: bool = False) -> dict[str, Path]:
    if not directory or not directory.is_dir():
        return {}
    root = directory.resolve()
    items: dict[str, Path] = {}
    for file in sorted(root.rglob("*.safetensors")):
        if not file.is_file():
            continue
        if Path(str(file) + ".aria2").exists():
            continue
        if exclude_non_dit and _is_non_dit_safetensor(file):
            continue
        rel = file.relative_to(root).as_posix()
        items[rel] = file.resolve()
    return items


class Wan2GPH3Engine:
    """Motor MiniMax-H3 usando DeepBeepMeep/Wan2GP (INT8 ConvRot + Qwen3-VL GGUF + Tensor Parallel)."""

    name = "h3"

    def __init__(self, wan2gp_dir: str):
        import threading

        _load_h3_settings_file()
        self.wan2gp_dir = wan2gp_dir
        on_kaggle = os.path.isdir("/kaggle/working")
        default_base = "/tmp/.sys_core" if on_kaggle else ("/content/.sys_core" if os.path.isdir("/content") else "/tmp/.sys_core")
        self.base_dir = os.environ.get("H3_BASE_DIR", default_base)
        self.app_dir = os.environ.get("H3_APP_DIR", f"{self.base_dir}/.runtime_lib")
        self.store_dir = os.environ.get("H3_STORE_DIR", f"{self.base_dir}/.data_vault")
        self.models_dir = Path(os.environ.get("H3_MODELS_DIR") or f"{self.store_dir}/.models")
        self.lora_dir = Path(os.environ.get("H3_LORAS_DIR") or os.environ.get("H3_LORA_DIR") or f"{self.store_dir}/.loras")
        self.input_dir = Path(os.environ.get("H3_INPUT_DIR") or "/dev/shm/input")
        self.temp_dir = Path(os.environ.get("H3_TEMP_DIR") or "/dev/shm/temp")
        self.hf_home = os.environ.get("H3_HF_HOME") or f"{self.store_dir}/.hf_cache"

        self.dit_file = (os.environ.get("H3_DIT_FILE") or os.environ.get("H3_TRANSFORMER_FILE") or "").strip()
        self.te_file = (os.environ.get("H3_TE_FILE") or os.environ.get("H3_TEXT_FILE") or "qwen3vl-32B-MiniMax-H3-Q4_K_M.gguf").strip()
        self.turbo_lora = os.environ.get("H3_TURBO_LORA", "").strip()
        self.custom_base = os.environ.get("H3_CUSTOM_BASE", "fl2va").strip().lower()
        steps_env = (os.environ.get("H3_CUSTOM_STEPS") or os.environ.get("H3_DEFAULT_STEPS") or "").strip()
        self.default_steps = int(steps_env) if steps_env.isdigit() else 8
        self.pin_te = os.environ.get("H3_PIN_TE", "1") == "1"
        self.image_repo = os.environ.get("H3_IMAGE_REPO", "").strip()
        self.repo = Path(self.dit_file).name if self.dit_file else "MiniMax-H3 (Wan2GP)"
        self.offload = "mmgp-profile-4"
        self.description = f"MiniMax-H3 Wan2GP Tensor-Parallel ({self.repo})"

        self._load_lock = threading.Lock()
        self._loaded_key: tuple[str, str] | None = None
        self._rt: dict = {}

    def _models(self) -> dict[str, Path]:
        models = _scan_safetensors_recursive(self.models_dir, exclude_non_dit=True)
        extra_dir = Path(self.store_dir) / "models" / "diffusion_models"
        if extra_dir.is_dir():
            for rel, path in _scan_safetensors_recursive(extra_dir, exclude_non_dit=True).items():
                models.setdefault(rel, path)
        if self.dit_file:
            cand = Path(self.dit_file)
            if not cand.is_absolute():
                cand = self.models_dir / self.dit_file
            if cand.is_file():
                try:
                    key = cand.resolve().relative_to(self.models_dir.resolve()).as_posix()
                except Exception:
                    key = cand.name
                models[key] = cand.resolve()
        return models

    def _default_model_id(self) -> str | None:
        models = self._models()
        if not models:
            return None
        if self.dit_file:
            norm = self.dit_file.replace("\\", "/")
            if norm in models:
                return norm
            base = Path(norm).name
            for k in models:
                if Path(k).name == base:
                    return k
        return next(iter(models))

    def _local_loras(self) -> dict[str, Path]:
        loras = _scan_safetensors_recursive(self.lora_dir, exclude_non_dit=False)
        extra_dir = Path(self.store_dir) / "models" / "loras"
        if extra_dir.is_dir():
            for rel, path in _scan_safetensors_recursive(extra_dir, exclude_non_dit=False).items():
                loras.setdefault(rel, path)
        return loras

    def _is_turbo_ckpt(self, model_id: str) -> bool:
        low = model_id.lower()
        return any(tag in low for tag in ("turbo", "fused", "dmad", "pdmd"))

    def _model_type_for(self, model_id: str, mode: str) -> str:
        low = model_id.lower()
        if mode == "ref2va" or "ref2va" in low or (model_id == self._default_model_id() and self.custom_base == "ref2va"):
            return "minimax_h3_ref2va_pruned"
        return "minimax_h3_fl2va_pruned"

    def catalog(self):
        default_id = self._default_model_id()
        model_list = []
        for name in self._models():
            low = name.lower()
            is_ref = "ref2va" in low or (name == default_id and self.custom_base == "ref2va")
            modes = ["ref2va"] if is_ref else ["t2va", "fl2va"]
            default_ckpt_steps = 4 if ("4step" in low or "dmad" in low or "pdmd" in low) else 8
            steps = self.default_steps if name == default_id else default_ckpt_steps
            model_list.append({"id": name, "modes": modes, "steps": steps})
        local_loras = list(self._local_loras())
        preset_loras = [k for k in _W2G_LORA_CATALOG if k not in local_loras]
        samplers = ["res_multistep", "euler"] if self.custom_base == "ref2va" else ["euler", "res_multistep"]
        return {
            "models": model_list,
            "loras": local_loras + preset_loras,
            "defaultModel": default_id,
            "imageEnabled": bool(self.image_repo),
            "samplers": samplers,
        }

    def _resolve_model_path(self, model_id: str | None) -> tuple[str, Path]:
        models = self._models()
        if not models:
            raise RuntimeError(f"Nenhum checkpoint .safetensors encontrado em {self.models_dir}.")
        chosen = model_id or self._default_model_id()
        if chosen in models:
            return chosen, models[chosen]
        base = Path(chosen).name if chosen else ""
        for k, v in models.items():
            if Path(k).name == base:
                return k, v
        raise ValueError("Checkpoint indisponível. Atualize o catálogo no Estúdio.")

    def _resolve_te_path(self) -> str:
        candidates = [
            self.models_dir / "Qwen3-VL-32B-Instruct" / self.te_file,
            self.models_dir / self.te_file,
        ]
        if Path(self.te_file).is_file():
            candidates.insert(0, Path(self.te_file))
        for cand in candidates:
            if cand.is_file():
                return str(cand.resolve())
        for found in sorted(self.models_dir.rglob("*.gguf")):
            if found.is_file():
                return str(found.resolve())
        raise FileNotFoundError(f"Text Encoder GGUF não encontrado em {self.models_dir} ({self.te_file}).")

    def _fetch_lora(self, source: str) -> str:
        local = self._local_loras()
        if source in local:
            return str(local[source])
        base = Path(source).name
        for k, p in local.items():
            if Path(k).name == base:
                return str(p)
        if source in _W2G_LORA_CATALOG:
            entry = _W2G_LORA_CATALOG[source]
            from huggingface_hub import hf_hub_download

            return hf_hub_download(repo_id=entry["repo"], filename=entry["file"], local_dir=str(self.lora_dir))
        match = re.fullmatch(r"([\w.-]+/[\w.-]+)::([\w./-]+\.safetensors)", source)
        if match and not any(part in {"", ".", ".."} for part in match[2].split("/")):
            from huggingface_hub import hf_hub_download

            return hf_hub_download(repo_id=match[1], filename=match[2], local_dir=str(self.lora_dir))
        if source.startswith(("http://", "https://")):
            import urllib.request

            m = re.match(r"https?://huggingface\.co/([^/]+/[^/]+)/(?:resolve|blob)/[^/]+/(.+?)(?:\?.*)?$", source)
            if m:
                from huggingface_hub import hf_hub_download

                return hf_hub_download(
                    repo_id=m.group(1),
                    filename=urllib.request.unquote(m.group(2)),
                    local_dir=str(self.lora_dir),
                )
            self.lora_dir.mkdir(parents=True, exist_ok=True)
            name = re.sub(r"[^A-Za-z0-9._-]", "_", os.path.basename(source.split("?")[0])) or "custom_lora.safetensors"
            if not name.endswith(".safetensors"):
                name += ".safetensors"
            dest = self.lora_dir / name
            if not dest.is_file():
                part = str(dest) + ".part"
                urllib.request.urlretrieve(source, part)
                os.replace(part, str(dest))
            return str(dest)
        raise ValueError("Use um LoRA do catálogo, um preset, autor/repo::arquivo.safetensors ou URL .safetensors.")

    @staticmethod
    def _drop_file_cache(*roots):
        for root in roots:
            if not root or not os.path.isdir(root):
                continue
            for dirpath, _, files in os.walk(root, followlinks=True):
                for name in files:
                    try:
                        fd = os.open(os.path.join(dirpath, name), os.O_RDONLY)
                        try:
                            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                        finally:
                            os.close(fd)
                    except (OSError, AttributeError):
                        pass

    def _unload(self):
        import torch

        rt = self._rt
        if not rt:
            return
        try:
            lr = rt.get("lora_runtime")
            if lr is not None:
                for h in list(lr.handles.values()):
                    h.remove()
                lr.handles.clear()
                lr.loaded.clear()
                lr.active.clear()
        except Exception:
            pass
        try:
            aux_offload = rt.get("aux_offload")
            if aux_offload is not None:
                aux_offload.unload_all()
                if hasattr(aux_offload, "release"):
                    aux_offload.release()
        except Exception:
            pass
        for buf in rt.get("host_registered", []):
            try:
                torch.cuda.cudart().cudaHostUnregister(buf.data_ptr())
            except Exception:
                pass
        rt.clear()
        self._loaded_key = None
        gc.collect()
        if torch.cuda.is_available():
            for idx in range(torch.cuda.device_count()):
                with torch.cuda.device(idx):
                    torch.cuda.empty_cache()

    def _ensure_loaded(self, ckpt_path: Path, model_type: str, progress):
        key = (str(ckpt_path.resolve()), model_type)
        with self._load_lock:
            if self._loaded_key == key and self._rt.get("pipeline") is not None:
                return
            self._unload()

            import copy
            import functools
            import shutil
            import sys
            import threading
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("O motor H3 precisa de uma GPU CUDA. Ative a GPU no notebook.")

            self.input_dir.mkdir(parents=True, exist_ok=True)
            self.temp_dir.mkdir(parents=True, exist_ok=True)
            self.models_dir.mkdir(parents=True, exist_ok=True)
            self.lora_dir.mkdir(parents=True, exist_ok=True)

            os.environ["HF_HOME"] = self.hf_home
            os.environ["TMPDIR"] = str(self.temp_dir)
            os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
            os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
            os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

            if self.wan2gp_dir not in sys.path:
                sys.path.insert(0, self.wan2gp_dir)
            os.chdir(self.wan2gp_dir)

            n_gpus = torch.cuda.device_count()
            multi_gpu = n_gpus >= 2
            dit_dev = torch.device("cuda", 0)
            main_dev = torch.device("cuda", 1) if multi_gpu else torch.device("cuda", 0)
            devices = (dit_dev, main_dev) if multi_gpu else (main_dev,)
            torch.cuda.set_device(main_dev)

            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(True)
            torch.backends.cuda.enable_math_sdp(True)
            torch.backends.cudnn.benchmark = False

            props = torch.cuda.get_device_properties(0)
            if props.major < 8 and not getattr(torch.nn.Conv2d._conv_forward, "_h3_turing_fp32", False):
                def _conv_fp32_on_turing(original):
                    def forward(self_m, inp, weight, bias):
                        if inp.is_cuda and inp.dtype == torch.bfloat16:
                            bias32 = None if bias is None else bias.float()
                            return original(self_m, inp.float(), weight.float(), bias32).to(torch.bfloat16)
                        return original(self_m, inp, weight, bias)
                    forward._h3_turing_fp32 = True
                    return forward

                for conv_cls in (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d):
                    conv_cls._conv_forward = _conv_fp32_on_turing(conv_cls._conv_forward)

            progress(0.03, f"carregando Wan2GP ({ckpt_path.name})…")

            from mmgp import offload, quant_router

            try:
                quant_router.unregister_handler(".fp8_quanto_bridge")
            except Exception:
                pass
            for handler_name in ("shared.qtypes.int8_convrot", "shared.qtypes.gguf"):
                quant_router.register_handler(handler_name)
            from shared.qtypes import gguf as gguf_handler

            quant_router.register_file_extension("gguf", gguf_handler)

            from shared.kernels import int8_backend

            try:
                int8_backend.configure("auto", 1)
            except Exception as exc:
                print(f"[Wan2GP] INT8 kernels indisponíveis, usando fallback PyTorch: {exc}", flush=True)
            int8_backend._SCRATCH_BYTES = 128 * 1024 * 1024
            int8_label = {"kitchen": "Comfy Kitchen INT8 tensor cores", "triton": "Triton INT8 kernels"}.get(
                int8_backend._backend, "PyTorch INT8 fallback"
            )
            offload.shared_state["_attention"] = "sdpa"

            from shared.utils import files_locator as fl

            fl.set_checkpoints_paths([str(self.models_dir), str(self.lora_dir), "ckpts", "."])

            import models.minimax_h3.minimax_h3_main as h3_main
            import models.minimax_h3.transformer as h3_transformer
            from models.minimax_h3 import pipeline as h3_pipeline
            from models.minimax_h3.minimax_h3_handler import family_handler
            from models.minimax_h3.minimax_h3_main import VIDEO_VAE_INT8_FILE
            from models.minimax_h3.transformer import MLP as H3MLP, Attention as H3Attention, _gated_residual, _norm_modulate, _take
            from shared.qtypes.int8_convrot import _rotate_activation

            h3_main._load_latent_upscaler = lambda *args, **kwargs: None

            if not getattr(h3_main._strip_wrappers, "_h3_stripped", False):
                orig_strip_wrappers = h3_main._strip_wrappers

                def _strip_wrappers(state_dict, *args, **kwargs):
                    for k in [key for key in state_dict if key.endswith(("adaln_basis", "adaln_mean"))]:
                        state_dict.pop(k)
                    return orig_strip_wrappers(state_dict, *args, **kwargs)

                _strip_wrappers._h3_stripped = True
                h3_main._strip_wrappers = _strip_wrappers

            def _gemm_seconds(dtype, m=512, k=5120, n=25600, reps=3):
                a = torch.randn(m, k, device=main_dev, dtype=dtype)
                b = torch.randn(n, k, device=main_dev, dtype=dtype)
                torch.nn.functional.linear(a, b)
                torch.cuda.synchronize(main_dev)
                t = time.time()
                for _ in range(reps):
                    torch.nn.functional.linear(a, b)
                torch.cuda.synchronize(main_dev)
                return (time.time() - t) / reps

            try:
                bf16_s, fp32_s = _gemm_seconds(torch.bfloat16), _gemm_seconds(torch.float32)
                te_dtype = torch.float32 if fp32_s < bf16_s else torch.bfloat16
                print(
                    f"[Wan2GP] Text encoder GEMM ({props.name}): BF16 {bf16_s * 1000:.0f} ms, FP32 {fp32_s * 1000:.0f} ms -> "
                    f"{'FP32' if te_dtype == torch.float32 else 'BF16'}",
                    flush=True,
                )
            except Exception as exc:
                te_dtype = torch.bfloat16
                print(f"[Wan2GP] GEMM benchmark falhou ({exc}); usando BF16 no text encoder", flush=True)
            torch.cuda.empty_cache()

            if not getattr(h3_main._load_text_encoder, "_h3_te_patched", False):
                orig_load_te = h3_main._load_text_encoder

                def _patched_load_te(filename, _dtype):
                    return orig_load_te(filename, te_dtype)

                _patched_load_te._h3_te_patched = True
                h3_main._load_text_encoder = _patched_load_te

            te_path = self._resolve_te_path()
            model_def = family_handler.query_model_def(model_type, {})
            model_def["qkv_splitting"] = False

            custom_vvae = self.models_dir / "MiniMax-H3" / "minimax_h3_video_vae_int8_convrot.safetensors"
            std_vvae = self.models_dir / "minimax_h3" / "minimax_h3_video_vae_int8_convrot.safetensors"
            if (self.models_dir / VIDEO_VAE_INT8_FILE).is_file():
                model_def["video_vae_file"] = VIDEO_VAE_INT8_FILE
            elif custom_vvae.is_file():
                model_def["video_vae_file"] = "MiniMax-H3/minimax_h3_video_vae_int8_convrot.safetensors"
            elif std_vvae.is_file():
                model_def["video_vae_file"] = "minimax_h3/minimax_h3_video_vae_int8_convrot.safetensors"

            custom_avae = self.models_dir / "MiniMax-H3" / "minimax_h3_audio_vae_fp32.safetensors"
            std_avae = self.models_dir / "MiniMax-H3-audio_vae_fp32.safetensors"
            if custom_avae.is_file() and not std_avae.exists():
                try:
                    std_avae.symlink_to(custom_avae)
                except OSError:
                    try:
                        os.link(custom_avae, std_avae)
                    except OSError:
                        pass
            if "audio_vae_file" in model_def and custom_avae.is_file():
                model_def["audio_vae_file"] = "MiniMax-H3/minimax_h3_audio_vae_fp32.safetensors"

            def _weight_norm_specs(module):
                specs = {}
                for mod_name, sub in module.named_modules():
                    p = getattr(sub, "parametrizations", None)
                    if p is not None and "weight" in p:
                        wn = p["weight"]
                        dim = getattr(wn[0], "dim", 0)
                        orig0 = getattr(wn, "original0", None)
                        shape0 = tuple(orig0.shape) if orig0 is not None else None
                        specs[mod_name] = (dim, shape0)
                return specs

            def _split_weight_norm(w, dim, shape0):
                if dim is None:
                    g = torch.linalg.vector_norm(w.float()).to(w.dtype)
                else:
                    dims = tuple(i for i in range(w.ndim) if i != dim)
                    g = torch.linalg.vector_norm(w.float(), dim=dims, keepdim=True).to(w.dtype)
                if shape0 is not None and tuple(g.shape) != shape0:
                    for cand_dim in range(w.ndim):
                        if shape0[cand_dim] == w.shape[cand_dim]:
                            cand_dims = tuple(i for i in range(w.ndim) if i != cand_dim)
                            cand_g = torch.linalg.vector_norm(w.float(), dim=cand_dims, keepdim=True).to(w.dtype)
                            if tuple(cand_g.shape) == shape0:
                                g = cand_g
                                break
                    else:
                        g = g.reshape(shape0)
                return g, w

            def _maybe_convert_avae_file(module, path_val):
                from safetensors import safe_open
                from safetensors.torch import load_file, save_file

                p = Path(path_val)
                if not p.is_file() or p.suffix.lower() != ".safetensors":
                    return path_val
                specs = _weight_norm_specs(module)
                if not specs:
                    return path_val
                with safe_open(str(p), framework="pt", device="cpu") as f:
                    keys = set(f.keys())
                needs = [m for m in specs if f"{m}.parametrizations.weight.original0" not in keys and f"{m}.weight" in keys]
                if not needs:
                    return path_val
                out_path = self.models_dir / "MiniMax-H3-audio_vae_fp32.wan2gp.safetensors"
                if out_path.is_file():
                    with safe_open(str(out_path), framework="pt", device="cpu") as f:
                        if all(f"{m}.parametrizations.weight.original0" in f.keys() for m in needs):
                            return str(out_path)
                print("[Wan2GP] Convertendo Audio VAE (weight_norm) para formato Wan2GP...", flush=True)
                sd = load_file(str(p), device="cpu")
                for mod_name in needs:
                    dim, shape0 = specs[mod_name]
                    w = sd.pop(f"{mod_name}.weight")
                    g, v = _split_weight_norm(w, dim, shape0)
                    sd[f"{mod_name}.parametrizations.weight.original0"] = g
                    sd[f"{mod_name}.parametrizations.weight.original1"] = v
                tmp_path = str(out_path) + ".tmp"
                save_file(sd, tmp_path)
                os.replace(tmp_path, str(out_path))
                return str(out_path)

            def _convert_avae_arg(module, arg):
                if isinstance(arg, (str, Path)):
                    res = _maybe_convert_avae_file(module, arg)
                    return Path(res) if isinstance(arg, Path) else res
                if isinstance(arg, list):
                    return [_convert_avae_arg(module, item) for item in arg]
                if isinstance(arg, tuple):
                    return tuple(_convert_avae_arg(module, item) for item in arg)
                return arg

            orig_load_sd = torch.nn.Module.load_state_dict

            def _patched_load_sd(self_m, state_dict, *args, **kwargs):
                specs = _weight_norm_specs(self_m)
                if specs and isinstance(state_dict, dict):
                    needs = [m for m in specs if f"{m}.parametrizations.weight.original0" not in state_dict and f"{m}.weight" in state_dict]
                    if needs:
                        state_dict = dict(state_dict)
                        for mod_name in needs:
                            dim, shape0 = specs[mod_name]
                            w = state_dict.pop(f"{mod_name}.weight")
                            g, v = _split_weight_norm(w, dim, shape0)
                            state_dict[f"{mod_name}.parametrizations.weight.original0"] = g
                            state_dict[f"{mod_name}.parametrizations.weight.original1"] = v
                return orig_load_sd(self_m, state_dict, *args, **kwargs)

            offload_originals = {}
            for fn_name in ("fast_load_transformers_model", "load_model_data", "load_transformers_model"):
                orig_fn = getattr(offload, fn_name, None)
                if callable(orig_fn):
                    offload_originals[fn_name] = orig_fn

                    def _make_offload_wrapper(base_fn):
                        def _wrapped(*args, **kwargs):
                            mod = next((a for a in args if isinstance(a, torch.nn.Module)), None)
                            if mod is None:
                                mod = next((v for v in kwargs.values() if isinstance(v, torch.nn.Module)), None)
                            if mod is not None and _weight_norm_specs(mod):
                                args = tuple(_convert_avae_arg(mod, a) for a in args)
                                kwargs = {k: _convert_avae_arg(mod, v) for k, v in kwargs.items()}
                            return base_fn(*args, **kwargs)
                        return _wrapped

                    setattr(offload, fn_name, _make_offload_wrapper(orig_fn))

            print(f"[Wan2GP] Carregando {ckpt_path.name} ({model_type}) + {Path(te_path).name}...", flush=True)
            torch.nn.Module.load_state_dict = _patched_load_sd
            try:
                pipeline, _ = family_handler.load_model(
                    model_filename=[str(ckpt_path)],
                    model_type=model_type,
                    base_model_type=model_type,
                    model_def=model_def,
                    dtype=torch.bfloat16,
                    VAE_dtype=torch.float32,
                    text_encoder_filename=te_path,
                )
            finally:
                torch.nn.Module.load_state_dict = orig_load_sd
                for fn_name, orig_fn in offload_originals.items():
                    setattr(offload, fn_name, orig_fn)
            transformer = pipeline.transformer
            transformer.cache = None

            for mod in transformer.modules():
                lock = getattr(mod, "_lock_dtype", None)
                if lock is not None and isinstance(mod, torch.nn.Linear) and mod.weight.dtype.is_floating_point:
                    mod.to(lock)

            tp_cache = {"rope": None, "rope_copy": None, "temb": None, "temb_copy": None, "src": None, "replica": None}
            long_video = {"on": False, "rows": 8192}

            def _row_chunks(n):
                step = long_video["rows"]
                return [(a, min(n, a + step)) for a in range(0, n, step)]

            def _slice_segments(segments, a, b):
                return [(max(s0, a) - a, min(s1, b) - a, row) for s0, s1, row in segments if min(s1, b) > max(s0, a)]

            def _apply_rope(query, key, rope):
                pairs = rope.shape[-2]
                cosine, sine = rope[..., 0], rope[..., 1]
                scratch = torch.empty_like(query[..., :pairs])
                for tensor in (query, key):
                    first, second = tensor[..., :pairs], tensor[..., pairs:2 * pairs]
                    scratch.copy_(first)
                    first.mul_(cosine).addcmul_(second, sine, value=-1)
                    second.mul_(cosine).addcmul_(scratch, sine)

            class Int8Shard(torch.nn.Module):
                def __init__(self_m, linear, device, rows=None, cols=None):
                    super().__init__()
                    data, scale = linear.weight._data, linear.weight._scale.reshape(-1)
                    if rows is not None:
                        data, scale = data.index_select(0, rows), scale.index_select(0, rows)
                    if cols is not None:
                        data = data[:, cols]
                    self_m.register_buffer("qdata", data.contiguous().to(device, copy=True), persistent=False)
                    self_m.register_buffer("qscale", scale.float().contiguous().to(device, copy=True), persistent=False)
                    self_m.group = int(getattr(linear, "_convrot_group_size", 0) or 0)
                    self_m.out_features, self_m.in_features = self_m.qdata.shape

                def forward(self_m, x):
                    x2 = x.reshape(-1, self_m.in_features)
                    if int8_backend.kitchen_enabled() and self_m.group == 256 and x2.is_cuda:
                        out = int8_backend._linear_impl(x2, self_m.qdata, self_m.qscale, None, True)
                    else:
                        weight = self_m.qdata.to(x2.dtype) * self_m.qscale.to(x2.dtype)[:, None]
                        out = torch.nn.functional.linear(_rotate_activation(x2, self_m.group), weight)
                    return out.reshape(*x.shape[:-1], self_m.out_features)

            class DenseShard(torch.nn.Module):
                def __init__(self_m, linear, device, rows=None, cols=None):
                    super().__init__()
                    w = linear.weight.detach()
                    if rows is not None:
                        w = w.index_select(0, rows)
                    if cols is not None:
                        w = w[:, cols]
                    b = linear.bias.detach() if getattr(linear, "bias", None) is not None else None
                    if b is not None and rows is not None:
                        b = b.index_select(0, rows)
                    self_m.register_buffer("weight", w.contiguous().to(device, copy=True), persistent=False)
                    if b is not None:
                        self_m.register_buffer("bias", b.contiguous().to(device, copy=True), persistent=False)
                    else:
                        self_m.bias = None
                    self_m.out_features, self_m.in_features = self_m.weight.shape

                def forward(self_m, x):
                    b = self_m.bias.to(x.dtype) if self_m.bias is not None else None
                    return torch.nn.functional.linear(x, self_m.weight.to(x.dtype), b)

            def _make_shard(linear, device, rows=None, cols=None):
                if hasattr(linear.weight, "_data") and hasattr(linear.weight, "_scale"):
                    return Int8Shard(linear, device, rows=rows, cols=cols)
                return DenseShard(linear, device, rows=rows, cols=cols)

            def _copy_to(value, dev, slot):
                if value is None:
                    return None
                first = value[0] if isinstance(value, tuple) else value
                if first.device == dev:
                    return value
                if tp_cache[slot] is not first:
                    tp_cache[slot] = first
                    tp_cache[slot + "_copy"] = tuple(v.to(dev) for v in value) if isinstance(value, tuple) else value.to(dev)
                return tp_cache[slot + "_copy"]

            def _all_reduce_residual(hiddens, partials, gates, segments):
                incoming = [
                    partials[1].to(devices[0], non_blocking=True, copy=True),
                    partials[0].to(devices[1], non_blocking=True, copy=True),
                ]
                out = []
                for s, dev in enumerate(devices):
                    with torch.cuda.device(dev):
                        branch = partials[s].add_(incoming[s])
                        out.append(_gated_residual([hiddens[s]], [gates[s]], [branch], segments))
                return out

            def _sliced_attention(shard, hidden, mod, segments, rope):
                attn = shard.attn
                rows, heads, dim = hidden.shape[0], attn.heads, attn.head_dim
                inner = heads * dim
                if isinstance(rope, tuple):
                    rope = rope[0]
                q, k, v = (torch.empty(1, rows, heads, dim, device=hidden.device, dtype=torch.float16) for _ in range(3))
                for a, b in _row_chunks(rows):
                    h = _norm_modulate(shard.norm1, hidden[a:b], [mod[0], mod[1]], _slice_segments(segments, a, b))
                    qkv = attn.qkv_proj(h)
                    del h
                    query, key, value = (t.view(1, b - a, heads, dim) for t in qkv.split(inner, dim=-1))
                    query, key = attn.q_norm(query), attn.k_norm(key)
                    if rope is not None:
                        _apply_rope(query, key, rope[:, a:b])
                    q[:, a:b].copy_(query)
                    k[:, a:b].copy_(key)
                    v[:, a:b].copy_(value)
                    del qkv, query, key, value
                qkv_list = [q, k, v]
                del q, k, v
                out = h3_transformer.pay_attention(qkv_list, recycle_q=True)[0]
                partial = torch.empty_like(hidden)
                for a, b in _row_chunks(rows):
                    partial[a:b] = attn.out_proj(out[a:b].reshape(b - a, inner).to(hidden.dtype))
                return partial

            def _sliced_mlp(shard, hidden, mod, segments):
                partial = torch.empty_like(hidden)
                for a, b in _row_chunks(hidden.shape[0]):
                    h = _norm_modulate(shard.norm2, hidden[a:b], [mod[3], mod[4]], _slice_segments(segments, a, b))
                    partial[a:b] = shard.mlp([h])
                return partial

            def _all_reduce_sliced(hiddens, partials, gates, segments):
                for a, b in _row_chunks(hiddens[0].shape[0]):
                    incoming = [
                        partials[1][a:b].to(devices[0], non_blocking=True, copy=True),
                        partials[0][a:b].to(devices[1], non_blocking=True, copy=True),
                    ]
                    for s, dev in enumerate(devices):
                        with torch.cuda.device(dev):
                            partials[s][a:b].add_(incoming[s])
                    del incoming
                out = []
                for s, dev in enumerate(devices):
                    with torch.cuda.device(dev):
                        out.append(_gated_residual([hiddens[s]], [gates[s]], [partials[s]], segments))
                return out

            class TPBlock(torch.nn.Module):
                def __init__(self_m, block):
                    super().__init__()
                    attn, mlp = block.attn, block.mlp
                    heads, head_dim = attn.heads, attn.head_dim
                    inner, ffn, hidden = heads * head_dim, mlp.ffn, mlp.hidden
                    half_inner, half_ffn = inner // 2, ffn // 2
                    self_m.splits = []
                    shards = []
                    for s, dev in enumerate(devices):
                        h_idx = torch.arange(s * half_inner, (s + 1) * half_inner)
                        f_idx = torch.arange(s * half_ffn, (s + 1) * half_ffn)
                        qkv_rows = torch.cat((h_idx, h_idx + inner, h_idx + 2 * inner))
                        fc1_rows = torch.cat((f_idx, f_idx + ffn))
                        out_cols = slice(s * half_inner, (s + 1) * half_inner)
                        fc2_cols = slice(s * half_ffn, (s + 1) * half_ffn)
                        self_m.splits.append({"qkv": qkv_rows, "fc1": fc1_rows, "out": out_cols, "fc2": fc2_cols})
                        with torch.device("meta"):
                            sattn = H3Attention(hidden, heads // 2, head_dim, attn.q_norm.eps, dtype=torch.bfloat16)
                            smlp = H3MLP(hidden, half_ffn, mlp.chunk_size, dtype=torch.bfloat16)
                        sattn.qkv_proj = _make_shard(attn.qkv_proj, dev, rows=qkv_rows)
                        sattn.out_proj = _make_shard(attn.out_proj, dev, cols=out_cols)
                        sattn.q_norm = copy.deepcopy(attn.q_norm).to(dev)
                        sattn.k_norm = copy.deepcopy(attn.k_norm).to(dev)
                        smlp.fc1 = _make_shard(mlp.fc1, dev, rows=fc1_rows)
                        smlp.fc2 = _make_shard(mlp.fc2, dev, cols=fc2_cols)
                        shard = torch.nn.Module()
                        shard.attn, shard.mlp = sattn, smlp
                        shard.norm1 = copy.deepcopy(block.norm1).to(dev)
                        shard.norm2 = copy.deepcopy(block.norm2).to(dev)
                        shard.adaln_proj = copy.deepcopy(block.adaln_proj).to(dev)
                        shards.append(shard)
                    self_m.shards = torch.nn.ModuleList(shards)
                    self_m.dims = {"qkv": (hidden, 3 * inner), "out": (inner, hidden), "fc1": (hidden, 2 * ffn), "fc2": (ffn, hidden)}

                @property
                def attn(self_m):
                    return self_m.shards[1].attn

                def forward(self_m, x_list, temb, segments, rope, residual_signature_elements=0):
                    if residual_signature_elements:
                        raise RuntimeError("First Block Cache não é suportado pelo DiT Tensor-Parallel.")
                    hidden = _take(x_list)
                    hidden = hidden if hidden.device == main_dev else hidden.to(main_dev)
                    replica = tp_cache["replica"] if tp_cache["src"] is hidden else hidden.to(dit_dev, copy=True)
                    hiddens = [replica, hidden]
                    tembs = [_copy_to(temb, dit_dev, "temb"), temb]
                    ropes = [_copy_to(rope, dit_dev, "rope"), rope]
                    if long_video["on"]:
                        return self_m._forward_sliced(hiddens, tembs, ropes, segments)
                    mods, partials = [], []
                    for s, dev in enumerate(devices):
                        shard = self_m.shards[s]
                        with torch.cuda.device(dev):
                            mod = shard.adaln_proj(tembs[s])
                            mods.append(mod)
                            h = _norm_modulate(shard.norm1, hiddens[s], [mod[0], mod[1]], segments)
                            partials.append(shard.attn([h], rope=ropes[s]))
                    hiddens = _all_reduce_residual(hiddens, partials, [m[2] for m in mods], segments)
                    partials = []
                    for s, dev in enumerate(devices):
                        shard = self_m.shards[s]
                        with torch.cuda.device(dev):
                            h = _norm_modulate(shard.norm2, hiddens[s], [mods[s][3], mods[s][4]], segments)
                            partials.append(shard.mlp([h]))
                    hiddens = _all_reduce_residual(hiddens, partials, [m[5] for m in mods], segments)
                    tp_cache["src"], tp_cache["replica"] = hiddens[1], hiddens[0]
                    return hiddens[1]

                def _forward_sliced(self_m, hiddens, tembs, ropes, segments):
                    mods, partials = [], []
                    for s, dev in enumerate(devices):
                        with torch.cuda.device(dev):
                            mods.append(self_m.shards[s].adaln_proj(tembs[s]))
                            partials.append(_sliced_attention(self_m.shards[s], hiddens[s], mods[s], segments, ropes[s]))
                    hiddens = _all_reduce_sliced(hiddens, partials, [m[2] for m in mods], segments)
                    partials = []
                    for s, dev in enumerate(devices):
                        with torch.cuda.device(dev):
                            partials.append(_sliced_mlp(self_m.shards[s], hiddens[s], mods[s], segments))
                    hiddens = _all_reduce_sliced(hiddens, partials, [m[5] for m in mods], segments)
                    tp_cache["src"], tp_cache["replica"] = hiddens[1], hiddens[0]
                    return hiddens[1]

            num_blocks = len(transformer.blocks)
            if multi_gpu:
                progress(0.08, f"dividindo {num_blocks} blocos DiT entre 2 GPUs…")
                for i in range(num_blocks):
                    transformer.blocks[i] = TPBlock(transformer.blocks[i])
                for name, child in transformer.named_children():
                    if name not in ("blocks", "token_refiner"):
                        child.to(main_dev)
                for name, buf in list(transformer.named_buffers(recurse=False)):
                    transformer._buffers[name] = buf.to(main_dev)
                gc.collect()
            else:
                print("[Wan2GP] Apenas 1 GPU detectada; usando offload mmgp sem split TP.", flush=True)

            host_registered = []
            pinned_bytes = {}

            def _dont_fork(ptr, nbytes):
                try:
                    import ctypes
                    page = os.sysconf("SC_PAGE_SIZE")
                    start = -(-ptr // page) * page
                    end = (ptr + nbytes) // page * page
                    if end > start:
                        ctypes.CDLL("libc.so.6").madvise(ctypes.c_void_p(start), ctypes.c_size_t(end - start), 10)
                except Exception:
                    pass

            def pinned_empty_exact(nbytes):
                t = torch.empty(nbytes, dtype=torch.uint8)
                torch.cuda.check_error(torch.cuda.cudart().cudaHostRegister(t.data_ptr(), nbytes, 0))
                _dont_fork(t.data_ptr(), nbytes)
                host_registered.append(t)
                return t

            torch_empty_orig = torch.empty

            def _empty_exact_pinned(*size, pin_memory=False, **kwargs):
                n = size[0] if len(size) == 1 and isinstance(size[0], int) else 0
                if pin_memory and n > 0 and n & (n - 1) and kwargs.get("dtype") == torch.uint8:
                    try:
                        return pinned_empty_exact(n)
                    except Exception:
                        pass
                return torch_empty_orig(*size, pin_memory=pin_memory, **kwargs)

            refiner = transformer.token_refiner
            ref_list = list(refiner.parameters())
            ref_offsets, ref_total = [], 0
            for p_ref in ref_list:
                ref_offsets.append(ref_total)
                ref_total += -(-p_ref.numel() * p_ref.element_size() // 64) * 64
            try:
                ref_buf = pinned_empty_exact(ref_total)
                refiner_params = []
                for p_ref, off in zip(ref_list, ref_offsets):
                    cpu_view = ref_buf[off:off + p_ref.numel() * p_ref.element_size()].view(p_ref.dtype).view(p_ref.shape)
                    cpu_view.copy_(p_ref.data)
                    refiner_params.append((p_ref, cpu_view))
            except Exception as exc:
                print(f"[Wan2GP] Pinning exato indisponível ({exc}); usando pin_memory padrão", flush=True)
                refiner_params = [(p_ref, p_ref.data.to("cpu").pin_memory()) for p_ref in ref_list]
            pinned_bytes["token refiner"] = ref_total
            for p_ref, cpu_view in refiner_params:
                p_ref.data = cpu_view

            orig_preprocess_text = transformer.preprocess_text_embeds

            def _preprocess_text_embeds(text_states):
                if text_states.shape[-1] == transformer.hidden_size:
                    return text_states
                for p_ref, cpu_view in refiner_params:
                    p_ref.data = cpu_view.to(main_dev, non_blocking=True)
                try:
                    return orig_preprocess_text(text_states.to(main_dev))
                finally:
                    for p_ref, cpu_view in refiner_params:
                        p_ref.data = cpu_view

            transformer.preprocess_text_embeds = _preprocess_text_embeds

            pipeline.audio_vae._convertWeightsFloatTo = None
            aux_pipe = {
                "text_encoder": pipeline.text_encoder.language_model,
                "vision_encoder": pipeline.text_encoder.visual,
                "vae": pipeline.video_decoder,
                "video_encoder": pipeline.video_encoder,
                "audio_vae": pipeline.audio_vae,
            }
            if not multi_gpu:
                aux_pipe["transformer"] = transformer
            pipeline.video_decoder._budget = 0
            if te_dtype == torch.float32:
                pipeline.text_encoder.language_model._convertWeightsFloatTo = None
                pipeline.text_encoder.visual._convertWeightsFloatTo = None

            pin_targets = (["text_encoder"] if self.pin_te else []) + ["vae"]
            progress(0.11, "fixando text encoder e VAE na RAM…")
            try:
                torch.empty = _empty_exact_pinned
                try:
                    aux_offload = offload.profile(
                        aux_pipe,
                        profile_no=4,
                        quantizeTransformer=False,
                        convertWeightsFloatTo=torch.bfloat16,
                        pinnedMemory=pin_targets,
                        asyncTransfers=True,
                        verboseLevel=-1,
                        budgets={"text_encoder": 1500, "vision_encoder": 0, "*": 3000},
                    )
                finally:
                    torch.empty = torch_empty_orig
            except Exception as exc:
                print(f"[Wan2GP] Pinning falhou ({exc}); usando RAM normal", flush=True)
                aux_offload = offload.profile(
                    aux_pipe,
                    profile_no=4,
                    quantizeTransformer=False,
                    convertWeightsFloatTo=torch.bfloat16,
                    pinnedMemory=False,
                    asyncTransfers=True,
                    verboseLevel=-1,
                    budgets={"text_encoder": 1500, "vision_encoder": 0, "*": 3000},
                )
            pipeline.set_offload_handoff(aux_offload, None)
            pinned_bytes["video decoder"] = getattr(aux_pipe["vae"], "_pinned_bytes", 0)
            if hasattr(torch._C, "_host_emptyCache"):
                torch._C._host_emptyCache()
            gc.collect()
            for d in devices:
                with torch.cuda.device(d):
                    torch.cuda.empty_cache()

            lora_prefixes = ("model.diffusion_model.", "diffusion_model.", "base_model.model.", "transformer.", "model.")
            lora_suffixes = {
                ".default.weight": ".weight",
                ".lora.A.weight": ".lora_A.weight",
                ".lora.B.weight": ".lora_B.weight",
                ".lora.down.weight": ".lora_down.weight",
                ".lora.up.weight": ".lora_up.weight",
            }
            lora_rows = 8192

            class LoraRuntime:
                def __init__(self_l, model, mtype):
                    self_l.model = model
                    self_l.model_type = mtype
                    self_l.targets = {}
                    for name, module in model.named_modules():
                        if isinstance(module, torch.nn.Linear) and not name.startswith("blocks."):
                            w = getattr(module, "weight", None)
                            dev = main_dev if name.startswith("token_refiner") or w is None or not getattr(w, "is_cuda", False) else w.device
                            dt = torch.float32 if (w is not None and getattr(w, "dtype", None) == torch.float32) else torch.bfloat16
                            self_l.targets[name] = (module.in_features, module.out_features, [(module, dev, dt, None, None)])
                    if multi_gpu:
                        for i, block in enumerate(model.blocks):
                            for short, attr, kind in (
                                ("qkv", "attn.qkv_proj", "rows"),
                                ("out", "attn.out_proj", "cols"),
                                ("fc1", "mlp.fc1", "rows"),
                                ("fc2", "mlp.fc2", "cols"),
                            ):
                                parts = [
                                    (
                                        functools.reduce(getattr, attr.split("."), block.shards[s]),
                                        devices[s],
                                        torch.bfloat16,
                                        kind,
                                        block.splits[s][short],
                                    )
                                    for s in range(2)
                                ]
                                self_l.targets[f"blocks.{i}.{attr}"] = (*block.dims[short], parts)
                            adaln = [(block.shards[s].adaln_proj.linear, devices[s], torch.float32, None, None) for s in range(2)]
                            first = adaln[0][0]
                            self_l.targets[f"blocks.{i}.adaln_proj.linear"] = (first.in_features, first.out_features, adaln)
                    else:
                        for name, module in model.named_modules():
                            if name.startswith("blocks.") and hasattr(module, "in_features") and hasattr(module, "out_features"):
                                dt = torch.float32 if name.endswith("adaln_proj.linear") else torch.bfloat16
                                self_l.targets[name] = (module.in_features, module.out_features, [(module, main_dev, dt, None, None)])
                    self_l.loaded = {}
                    self_l.strength = {}
                    self_l.active = {}
                    self_l.handles = {}

                def _normalize(self_l, state_dict):
                    out = {}
                    for k_raw, value in state_dict.items():
                        k_norm = k_raw
                        for prefix in lora_prefixes:
                            if k_norm.startswith(prefix):
                                k_norm = k_norm[len(prefix):]
                                break
                        for src, dst in lora_suffixes.items():
                            if k_norm.endswith(src):
                                k_norm = k_norm[:-len(src)] + dst
                                break
                        out[k_norm] = value
                    return self_l.model.preprocess_loras(self_l.model_type, out)

                def _iter_groups(self_l, path):
                    from safetensors import safe_open

                    with safe_open(path, framework="pt", device="cpu") as f:
                        batches = {}
                        for k in f.keys():
                            m = re.search(r"blocks[._](\d+)[._]", k)
                            batches.setdefault(("refiner" if "refiner" in k else "block", int(m.group(1))) if m else ("other", 0), []).append(k)
                        for keys in batches.values():
                            groups = {}
                            for k, v in self_l._normalize({k: f.get_tensor(k) for k in keys}).items():
                                for down, up in (("lora_A.weight", "lora_B.weight"), ("lora_down.weight", "lora_up.weight")):
                                    if k.endswith("." + down):
                                        groups.setdefault(k[:-len(down) - 1], {})["A"] = v
                                    elif k.endswith("." + up):
                                        groups.setdefault(k[:-len(up) - 1], {})["B"] = v
                                if k.endswith(".alpha"):
                                    groups.setdefault(k[:-len(".alpha")], {})["alpha"] = float(v.item() if torch.is_tensor(v) else v)
                                elif k.endswith(".diff_b"):
                                    groups.setdefault(k[:-len(".diff_b")], {})["diff_b"] = v
                            yield from groups.items()

                @staticmethod
                def _segments(A, B):
                    r3, o3 = A.shape[0], B.shape[0]
                    if r3 % 3 == 0 and o3 % 3 == 0 and r3 >= 3:
                        r, o = r3 // 3, o3 // 3
                        off = [B[i * o:(i + 1) * o, j * r:(j + 1) * r] for i in range(3) for j in range(3) if i != j]
                        if all(not bool(t.any()) for t in off):
                            return [(A[i * r:(i + 1) * r], B[i * o:(i + 1) * o, i * r:(i + 1) * r], i * o, (i + 1) * o) for i in range(3)]
                    return [(A, B, 0, o3)]

                def load(self_l, key_name, path):
                    adapters, layers, skipped = [], 0, 0
                    for name, g in self_l._iter_groups(path):
                        target = self_l.targets.get(name)
                        A, B, diff_b = g.get("A"), g.get("B"), g.get("diff_b")
                        if target is None or (A is None) != (B is None) or (A is None and diff_b is None):
                            skipped += 1
                            continue
                        in_f, out_f, parts = target
                        if A is not None and (A.shape[1] != in_f or B.shape[0] != out_f or A.shape[0] != B.shape[1]):
                            skipped += 1
                            continue
                        alpha_scale = g["alpha"] / A.shape[0] if A is not None and "alpha" in g else 1.0
                        segments = self_l._segments(A, B) if A is not None else []
                        for n, (module, dev, dt, kind, index) in enumerate(parts):
                            segs, d = [], diff_b
                            if dt == torch.bfloat16:
                                dt = torch.float16
                            for a, b, o0, o1 in segments:
                                if kind == "rows":
                                    pos = ((index >= o0) & (index < o1)).nonzero().flatten()
                                    if not len(pos):
                                        continue
                                    b, o0, o1 = b.index_select(0, index[pos] - o0), int(pos[0]), int(pos[-1]) + 1
                                elif kind == "cols":
                                    a = a[:, index]
                                segs.append((a.to(dev, dt).contiguous(), b.to(dev, dt).contiguous(), o0, o1))
                            if kind == "rows" and diff_b is not None:
                                d = diff_b.index_select(0, index)
                            elif kind == "cols":
                                d = diff_b if n == 0 else None
                            adapters.append((module, segs, alpha_scale, None if d is None else d.to(dev, dt)))
                        layers += 1
                    if not adapters:
                        raise ValueError(f"Nenhuma camada deste LoRA corresponde ao MiniMax H3 ({skipped} grupos verificados).")
                    self_l.loaded[key_name] = adapters
                    print(f"[Wan2GP] LoRA '{key_name}': {layers} camadas carregadas", flush=True)

                def _hook(self_l, module_id):
                    def hook(_module, args, output):
                        adapters = self_l.active.get(module_id)
                        if not adapters:
                            return output
                        x = args[0]
                        x2 = x.reshape(-1, x.shape[-1])
                        out2 = output.view(-1, output.shape[-1])
                        for key_name, segments, alpha_scale, diff_b in adapters:
                            s = self_l.strength.get(key_name, 0.0) * alpha_scale
                            if s == 0.0:
                                continue
                            if segments and segments[0][0].dtype == torch.float16:
                                pre = 1.0 / 512 if x2.shape[-1] > 8192 else 1.0 / 64
                                for start in range(0, x2.shape[0], lora_rows):
                                    end = min(x2.shape[0], start + lora_rows)
                                    xs = (x2[start:end] * pre).to(torch.float16)
                                    for a16, b16, o0, o1 in segments:
                                        delta = (xs @ a16.t()) @ b16.t()
                                        out2[start:end, o0:o1].add_(delta.to(out2.dtype), alpha=s / pre)
                                        del delta
                                    del xs
                            elif segments:
                                for start in range(0, x2.shape[0], lora_rows):
                                    end = min(x2.shape[0], start + lora_rows)
                                    xf = x2[start:end].float()
                                    for a32, b32, o0, o1 in segments:
                                        out2[start:end, o0:o1].add_(((xf @ a32.float().t()) @ b32.float().t()).mul_(s).to(out2.dtype))
                                    del xf
                            if diff_b is not None:
                                out2.add_(diff_b, alpha=s)
                        return output
                    return hook

                def apply(self_l, selections):
                    for k_old in [k for k in self_l.loaded if k not in selections]:
                        del self_l.loaded[k_old]
                    for k_new, (path, strength) in selections.items():
                        if k_new not in self_l.loaded:
                            self_l.load(k_new, path)
                        self_l.strength[k_new] = float(strength)
                    self_l.active, modules = {}, {}
                    for k_name, adapters in self_l.loaded.items():
                        for module, segments, alpha_scale, diff_b in adapters:
                            self_l.active.setdefault(id(module), []).append((k_name, segments, alpha_scale, diff_b))
                            modules[id(module)] = module
                    for module_id in list(self_l.handles):
                        if module_id not in self_l.active:
                            self_l.handles.pop(module_id).remove()
                    for module_id, module in modules.items():
                        if module_id not in self_l.handles:
                            self_l.handles[module_id] = module.register_forward_hook(self_l._hook(module_id))
                    gc.collect()
                    for dev in devices:
                        with torch.cuda.device(dev):
                            torch.cuda.empty_cache()

            lora_runtime = LoraRuntime(transformer, model_type)

            import shared.attention as w2g_attention

            orig_pay_attention = w2g_attention.pay_attention
            attention_mode = {"dit": "sdpa"}
            attn_chunk_bytes = 640 * 2**20

            def gemm_attention(q, k, v):
                batch, length, heads, dim = q.shape
                keys = k.shape[1]
                rows = max(64, min(length, attn_chunk_bytes // (4 * heads * keys)))
                out = torch.empty_like(q)
                q = q * (dim ** -0.5)
                for b in range(batch):
                    q_b, k_t, v_b = q[b].transpose(0, 1), k[b].permute(1, 2, 0), v[b].transpose(0, 1)
                    for start in range(0, length, rows):
                        probs = torch.softmax(torch.matmul(q_b[:, start:start + rows], k_t), dim=-1)
                        out[b, start:start + rows] = torch.matmul(probs, v_b).transpose(0, 1)
                        del probs
                return out

            def _fast_pay_attention(qkv_list, *args, **kwargs):
                if (
                    attention_mode["dit"] != "gemm"
                    or args
                    or kwargs.get("attention_mask") is not None
                    or kwargs.get("causal")
                    or kwargs.get("q_lens") is not None
                    or kwargs.get("k_lens") is not None
                ):
                    return orig_pay_attention(qkv_list, *args, **kwargs)
                q, k, v = qkv_list
                qkv_list.clear()
                out_dtype = q.dtype
                q, k, v = [t if t.dtype == torch.float16 else t.to(torch.float16) for t in (q, k, v)]
                return gemm_attention(q, k, v).to(out_dtype)

            h3_transformer.pay_attention = _fast_pay_attention

            try:
                def _time_it(fn, reps=2):
                    fn()
                    torch.cuda.synchronize(dit_dev)
                    t = time.time()
                    for _ in range(reps):
                        fn()
                    torch.cuda.synchronize(dit_dev)
                    return (time.time() - t) / reps

                with torch.cuda.device(dit_dev):
                    q, k, v = (torch.randn(1, 16384, 28, 128, device=dit_dev, dtype=torch.float16) for _ in range(3))
                    sdpa_fn = lambda: orig_pay_attention([q, k, v], force_attention="sdpa")
                    gemm_fn = lambda: gemm_attention(q, k, v)
                    ref_t, got_t = sdpa_fn().float(), gemm_fn().float()
                    err = ((got_t - ref_t).norm() / ref_t.norm()).item()
                    t_sdpa, t_gemm = _time_it(sdpa_fn), _time_it(gemm_fn)
                    del q, k, v, ref_t, got_t
                    torch.cuda.empty_cache()
                attention_mode["dit"] = "gemm" if t_gemm < 0.95 * t_sdpa and err < 1e-2 else "sdpa"
                print(
                    f"[Wan2GP] DiT attention: SDPA {t_sdpa * 1000:.0f} ms vs GEMM {t_gemm * 1000:.0f} ms -> {attention_mode['dit'].upper()}",
                    flush=True,
                )
            except Exception as exc:
                attention_mode["dit"] = "sdpa"
                print(f"[Wan2GP] Attention benchmark falhou ({exc}); usando SDPA", flush=True)

            vae_tile_group = {}
            vae_tile_bytes = 100 * 2**20

            def _tile_grouped(decoder):
                full_forward = decoder.forward

                def forward(hidden_states, *args, **kwargs):
                    dev_idx = hidden_states.device.index if hidden_states.is_cuda else 0
                    tiles = hidden_states.shape[0]
                    while True:
                        n = min(vae_tile_group.get(dev_idx, tiles), tiles)
                        try:
                            if n >= tiles:
                                return full_forward(hidden_states, *args, **kwargs)
                            return torch.cat([full_forward(hidden_states[i:i + n], *args, **kwargs) for i in range(0, tiles, n)])
                        except torch.OutOfMemoryError:
                            if n <= 1:
                                raise
                            vae_tile_group[dev_idx] = max(1, n // 2)
                            with torch.cuda.device(hidden_states.device):
                                torch.cuda.synchronize()
                                gc.collect()
                                torch.cuda.empty_cache()

                decoder.forward = forward

            _tile_grouped(pipeline.vae.decoder)

            vae_b = None
            if multi_gpu:
                vae_file_arg = model_def.get("video_vae_file") or VIDEO_VAE_INT8_FILE
                vae_b = h3_main._load_video_vae(vae_file_arg, False)
                vae_b.encoder = vae_b.quant_conv = None
                vae_b_parts = torch.nn.ModuleDict({"post_quant_conv": vae_b.post_quant_conv, "decoder": vae_b.decoder})
                vae_b_slots = []
                source_modules = dict(pipeline.video_decoder.named_modules())
                for name, module in vae_b_parts.named_modules():
                    for store in ("_parameters", "_buffers"):
                        for skey, sval in getattr(module, store).items():
                            if sval is not None:
                                vae_b_slots.append((module, store, skey, source_modules[name]))

                def _vae_b_attach(device):
                    for module, store, skey, source in vae_b_slots:
                        val = getattr(source, store)[skey].to(device, non_blocking=True)
                        if store == "_parameters":
                            val = torch.nn.Parameter(val, requires_grad=False)
                        getattr(module, store)[skey] = val

                def _vae_b_release():
                    for module, store, skey, _ in vae_b_slots:
                        getattr(module, store)[skey] = None

                _vae_b_release()
                _tile_grouped(vae_b.decoder)
                gc.collect()

                def _plan_tile_groups():
                    resident = any(p.is_cuda for p in pipeline.video_decoder.parameters())
                    for dev in devices:
                        with torch.cuda.device(dev):
                            torch.cuda.synchronize()
                            torch.cuda.empty_cache()
                        free = torch.cuda.mem_get_info(dev)[0]
                        if dev == main_dev and not resident:
                            free -= pinned_bytes.get("video decoder", 0)
                        vae_tile_group[dev.index] = max(1, int((free - 512 * 2**20) // vae_tile_bytes))

                orig_vae_decode = pipeline.vae._decode
                parallel_vae_cfg = {"enabled": True, "verified": False}

                def parallel_vae_decode(z):
                    vae = pipeline.vae
                    chunk_tokens, token_drop = vae.tokens_chunk_size, vae.config.token_drop
                    ratio = vae.temporal_compression_ratio
                    chunk_frames = chunk_tokens * ratio
                    if z.shape[2] == 1:
                        return orig_vae_decode(z)
                    num_tokens = z.shape[2] + token_drop
                    pad_tokens = (-num_tokens) % chunk_tokens
                    num_chunks = (num_tokens + pad_tokens) // chunk_tokens - int(token_drop > 0)
                    if num_chunks < 2 or not parallel_vae_cfg["enabled"]:
                        return orig_vae_decode(z)
                    if pad_tokens > 0:
                        z = torch.cat([z, z[:, :, -1:].repeat(1, 1, pad_tokens, 1, 1)], dim=2)
                    intra_tail = vae.config.clip_length % ratio
                    tokens_before_pad = z.shape[2] - pad_tokens
                    pad_frames = sum(
                        intra_tail if intra_tail and (tokens_before_pad + i) % chunk_tokens == 0 else ratio
                        for i in range(pad_tokens)
                    )
                    output_frames = num_chunks * (chunk_frames - vae.frame_pre_padding) + vae.frame_overlap - pad_frames

                    vae_b.use_tiling = vae.use_tiling
                    for attr in ("tile_sample_min_height", "tile_sample_min_width", "tile_sample_min_overlap_height", "tile_sample_min_overlap_width"):
                        setattr(vae_b, attr, getattr(vae, attr))

                    clips, check, errors = [None] * num_chunks, {}, []

                    def decode_one(dev, model, idx):
                        start = idx * chunk_tokens
                        clip = model._decode_clip(z[:, :, start:start + chunk_tokens + vae.token_overlap].to(dev))
                        return clip.to("cpu")

                    def work(dev, model, indices):
                        try:
                            with torch.cuda.device(dev), torch.inference_mode():
                                for idx in indices:
                                    if pipeline._interrupt:
                                        return
                                    if idx < 0:
                                        check["clip"] = decode_one(dev, model, 0)
                                        continue
                                    clips[idx] = decode_one(dev, model, idx)
                        except BaseException as exc:
                            errors.append(exc)

                    with torch.cuda.device(dit_dev):
                        torch.cuda.empty_cache()
                        _vae_b_attach(dit_dev)
                    _plan_tile_groups()
                    gpu0_clips = list(range(1, num_chunks, 2))
                    if not parallel_vae_cfg["verified"]:
                        gpu0_clips = [-1] + gpu0_clips
                    try:
                        helper = threading.Thread(target=work, args=(dit_dev, vae_b, gpu0_clips))
                        helper.start()
                        work(main_dev, vae, list(range(0, num_chunks, 2)))
                        helper.join()
                    finally:
                        try:
                            for dev in devices:
                                torch.cuda.synchronize(dev)
                        except Exception as exc:
                            errors.append(exc)
                        _vae_b_release()
                        if not errors:
                            with torch.cuda.device(dit_dev):
                                torch.cuda.empty_cache()
                    if errors:
                        raise errors[0]
                    if pipeline._interrupt:
                        from models.minimax_h3.interrupt import GenerationInterrupted
                        raise GenerationInterrupted
                    if not parallel_vae_cfg["verified"] and "clip" in check:
                        a_t, b_t = check["clip"].float(), clips[0].float()
                        mismatch = ((a_t - b_t).norm() / b_t.norm().clamp_min(1e-6)).item()
                        parallel_vae_cfg["verified"] = True
                        if mismatch > 1e-2:
                            parallel_vae_cfg["enabled"] = False
                            with torch.cuda.device(main_dev), torch.inference_mode():
                                for idx in range(1, num_chunks, 2):
                                    clips[idx] = decode_one(main_dev, vae, idx)

                    decoded, write_position, overlap = None, 0, None
                    for idx in range(num_chunks):
                        clip = clips[idx].float()
                        clips[idx] = None
                        for j in range(int(token_drop > 0) + 1):
                            chunk = clip[:, :, j * chunk_frames:(j + 1) * chunk_frames][:, :, vae.frame_pre_padding:]
                            if j == 0:
                                if overlap is not None:
                                    chunk = vae._blend(overlap, chunk, vae.frame_overlap, dim=-3)
                                copy_frames = min(chunk.shape[2], output_frames - write_position)
                                if copy_frames > 0:
                                    chunk = vae._prepare_decoded_chunk(chunk[:, :, :copy_frames])
                                    if decoded is None:
                                        decoded = torch.empty(*chunk.shape[:2], output_frames, *chunk.shape[3:], dtype=torch.float16)
                                    decoded[:, :, write_position:write_position + copy_frames].copy_(chunk)
                                    write_position += copy_frames
                            else:
                                overlap = chunk.contiguous()
                    if overlap is not None and write_position < output_frames:
                        copy_frames = min(overlap.shape[2], output_frames - write_position)
                        chunk = vae._prepare_decoded_chunk(overlap[:, :, :copy_frames])
                        decoded[:, :, write_position:write_position + copy_frames].copy_(chunk)
                        write_position += copy_frames
                    if write_position != output_frames:
                        raise RuntimeError(f"MiniMax H3 VAE decodificou {write_position} frames, esperado {output_frames}.")
                    return decoded

                pipeline.vae._decode = parallel_vae_decode

            self._drop_file_cache(str(self.models_dir))

            self._rt = {
                "pipeline": pipeline,
                "h3_pipeline": h3_pipeline,
                "aux_offload": aux_offload,
                "lora_runtime": lora_runtime,
                "devices": devices,
                "dit_dev": dit_dev,
                "main_dev": main_dev,
                "tp_cache": tp_cache,
                "long_video": long_video,
                "host_registered": host_registered,
                "vae_b": vae_b,
            }
            self._loaded_key = key
            print(f"[Wan2GP] Motor pronto ({int8_label}, GPUs={n_gpus})", flush=True)

    @staticmethod
    def _build_h3_prompt(raw_prompt: str, duration_s: float, has_start: bool, has_end: bool, n_refs: int, has_voice: bool, triggers: list[str]) -> str:
        scene = (raw_prompt or "").strip()
        extra = [t.strip() for t in triggers if t and t.strip().lower() not in scene.lower()]
        if _STRUCTURED_H3_RE.search(scene):
            return (" ".join(extra) + "\n" + scene).strip() if extra else scene
        trigger = "".join(t + (" " if t[-1] in ".,;:" else ", ") for t in extra)
        secs = f"{duration_s:.1f}".rstrip("0").rstrip(".")
        anchors = []
        pictures = 0
        if has_start:
            pictures += 1
            anchors.append(f"For the target video, at 0.00 seconds into the target video, <Picture {pictures}> (from [Shot 1]) is fully referenced.")
        if has_end:
            pictures += 1
            anchors.append(f"For the target video, at {duration_s:.2f} seconds into the target video, <Picture {pictures}> (from [Shot 1]) is fully referenced.")
        if not n_refs:
            lead = "Continue directly from <Picture 1>, preserving its subject, composition and lighting. " if has_start else ""
            body = (
                f"integrated_multimodal_description: [Shot 1] {trigger}A {secs}-second cinematic single take. {lead}{scene}\n"
                "overall_soundscape: Natural ambient sound that matches the scene and the visible action.\n"
                "non_diegetic_music: N/A"
            )
            return "\n".join(anchors + [body])
        subjects, retention = [], []
        for i in range(n_refs):
            picture = pictures + i + 1
            subjects.append(
                f"<Subject {i + 1}> is the subject in <Picture {picture}>, preserving their exact identity, appearance, proportions, clothing and distinctive details."
            )
            retention.append(
                f"<Subject {i + 1}> (appears in [Shot 1]): fully_preserved - identity and appearance are retained; the setting, action, camera and lighting are new."
            )
        if has_voice:
            retention.append("<Audio 1>: reference - the voice timbre and delivery of <Subject 1> follow <Audio 1>.")
        task = "[reference generation + audio reference]" if has_voice else "[reference generation]"
        return "\n".join(anchors + [
            "subject_definitions:", *subjects,
            "summary:", f"{task} {scene}",
            "retention_analysis:", *retention,
            "detailed_description:",
            f"{trigger}The target video is a {secs}-second cinematic single take. [Shot 1] {scene} Identities, motion and lighting remain stable and physically coherent.",
            "overall_soundscape: Natural ambient sound that matches the scene and the visible action.",
            "non_diegetic_music: N/A",
        ])

    def _audio_to_wav(self, path: str) -> tuple[str, float]:
        import soundfile as sf

        self.input_dir.mkdir(parents=True, exist_ok=True)
        out = str(self.input_dir / f"voice_{int(time.time() * 1000)}.wav")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-ac", "2", "-ar", "32000", out], check=True)
        return out, sf.info(out).duration

    @staticmethod
    def _save_mp4_ram(video, audio, sample_rate, out_path: Path, fps: int = FPS):
        import numpy as np
        import soundfile as sf
        import torch

        _, t, h, w = video.shape
        wav = str(out_path)[:-4] + ".wav"
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-"]
        if audio is not None:
            sf.write(wav, np.asarray(audio, dtype=np.float32), int(sample_rate or 32000))
            cmd += ["-i", wav, "-c:a", "aac", "-b:a", "192k"]
        cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-shortest", str(out_path)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        try:
            for start in range(0, t, 16):
                frames = video[:, start:start + 16].to(torch.float32, copy=True).clamp_(-1, 1).add_(1).mul_(127.5).round_()
                proc.stdin.write(frames.to(torch.uint8).permute(1, 2, 3, 0).contiguous().numpy().tobytes())
            proc.stdin.close()
        except BrokenPipeError:
            pass
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg falhou com código {proc.returncode}")
        if os.path.exists(wav):
            os.remove(wav)

    def run(self, job, out_dir: Path, progress):
        import torch
        from PIL import Image

        p = job["params"]
        mode = p["mode"]
        if mode == "image":
            raise RuntimeError("Este motor Wan2GP executa apenas geração de vídeo+áudio (t2va, fl2va, ref2va).")

        model_id, ckpt_path = self._resolve_model_path(p.get("model"))
        model_type = self._model_type_for(model_id, mode)
        if mode == "ref2va" and model_type != "minimax_h3_ref2va_pruned":
            raise ValueError("Referências exige um checkpoint ref2va (ex.: minimax_h3_ref2va_pruned ou H3_CUSTOM_BASE=ref2va).")
        if mode != "ref2va" and model_type == "minimax_h3_ref2va_pruned":
            raise ValueError("Este checkpoint é ref2va; escolha um checkpoint fl2va/hybrid ou use o modo Referências.")

        self._ensure_loaded(ckpt_path, model_type, progress)
        rt = self._rt
        pipeline = rt["pipeline"]
        h3_pipeline = rt["h3_pipeline"]
        aux_offload = rt["aux_offload"]
        lora_runtime = rt["lora_runtime"]
        devices = rt["devices"]
        main_dev = rt["main_dev"]
        tp_cache = rt["tp_cache"]
        long_video = rt["long_video"]

        seed = pick_seed(p.get("seed"))
        p["seed_used"] = seed
        p["model"] = model_id
        p["guidance"] = 1.0

        sampler = p.get("sampler") or ("res_multistep" if model_type == "minimax_h3_ref2va_pruned" else "euler")
        if sampler == "h3-euler":
            sampler = "euler"
        p["sampler"] = sampler

        frames = snap_frames(p.get("seconds") or 5)
        p["frames"] = frames

        low_ckpt = model_id.lower()
        ckpt_default_steps = 4 if ("4step" in low_ckpt or "dmad" in low_ckpt or "pdmd" in low_ckpt) else 8
        steps = int(p.get("steps") or (self.default_steps if model_id == self._default_model_id() else ckpt_default_steps) or ckpt_default_steps)
        p["steps"] = steps

        shift = float(p.get("video_shift") if p.get("video_shift") is not None else 12.0)
        p["video_shift"] = shift

        files = job["files"]
        start_img = Image.open(files["image"]).convert("RGB") if files.get("image") else None
        end_img = Image.open(files["last_image"]).convert("RGB") if files.get("last_image") else None
        if mode == "fl2va" and start_img is None and end_img is None:
            raise RuntimeError("Envie ao menos o quadro inicial (Start Frame).")

        ref_imgs = []
        voice_path = None
        if mode == "ref2va":
            for r in files.get("refs", []):
                if r["kind"] == "image":
                    ref_imgs.append(Image.open(r["path"]).convert("RGB"))
                elif r["kind"] == "audio" and voice_path is None:
                    voice_path, voice_len = self._audio_to_wav(r["path"])
                    if voice_len < 2.0:
                        raise ValueError(f"A referência de voz precisa ter pelo menos 2 segundos (recebido {voice_len:.1f}s).")
            if not ref_imgs:
                raise RuntimeError("Envie ao menos uma imagem de referência no modo ref2va.")

        ref_pic = start_img or end_img or (ref_imgs[0] if ref_imgs else None)
        if p.get("width") and p.get("height"):
            w, h = snap32(p["width"]), snap32(p["height"])
        else:
            area = 832 * 480
            ratio = (ref_pic.width / ref_pic.height) if ref_pic is not None else (16.0 / 9.0)
            w = max(256, round(math.sqrt(area * ratio) / 32) * 32)
            h = max(256, round(area / w / 32) * 32)
        p["width"], p["height"] = w, h

        progress(0.14, "aplicando LoRAs…")
        selections = {}
        triggers = []
        user_loras = p.get("loras") or []
        user_has_turbo = any(
            float(item.get("scale", 1.0)) != 0.0
            and any(tag in str(item.get("source", "")).lower() for tag in ("turbo", "lightx2v", "pdmd", "dmad"))
            for item in user_loras
        )
        if not self._is_turbo_ckpt(model_id) and not user_has_turbo:
            if model_type == "minimax_h3_ref2va_pruned":
                turbo_spec = "08443u0/05432::loras/minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors"
            else:
                raw_turbo = self.turbo_lora or "loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"
                turbo_spec = raw_turbo if ("::" in raw_turbo or raw_turbo.startswith(("http://", "https://")) or (self.lora_dir / raw_turbo).is_file()) else f"08443u0/05432::{raw_turbo}"
            try:
                turbo_path = Path(self._fetch_lora(turbo_spec))
                if turbo_path.is_file():
                    selections["turbo_distill"] = (str(turbo_path), 1.0)
            except Exception as exc:
                print(f"[Wan2GP] Aviso: não foi possível carregar LoRA turbo padrão ({exc}).", flush=True)
        if self._is_turbo_ckpt(model_id) and user_has_turbo:
            print("[Wan2GP] AVISO: LoRA Turbo/LightX2V empilhado sobre checkpoint já Turbo pode degradar vídeo e áudio.", flush=True)

        for idx, item in enumerate(user_loras):
            scale = float(item.get("scale", 1.0))
            src = str(item.get("source", "")).strip()
            if not src or scale == 0.0:
                continue
            path = self._fetch_lora(src)
            selections[f"user_{idx}:{Path(path).name}"] = (path, scale)
            if src in _W2G_LORA_CATALOG and _W2G_LORA_CATALOG[src]["trigger"]:
                triggers.append(_W2G_LORA_CATALOG[src]["trigger"])

        try:
            with torch.cuda.device(main_dev):
                lora_runtime.apply(selections)

                images_in_prompt = int(start_img is not None) + int(end_img is not None) + len(ref_imgs)
                per_frame = (h // 32) * (w // 32)
                video_rows = h3_pipeline.video_latent_frames(frames) * per_frame
                audio_rows = round(frames / 24.0 * 40.0) * 2
                text_rows = 1200 + images_in_prompt * per_frame
                rows = video_rows + audio_rows + images_in_prompt * per_frame + text_rows

                aux_offload.unload_all()
                gc.collect()
                frees = []
                for dev in devices:
                    with torch.cuda.device(dev):
                        torch.cuda.empty_cache()
                    frees.append(torch.cuda.mem_get_info(dev)[0])

                def _needed(lv=False):
                    return rows * (48 if lv else 110) * 1024 + 700 * 1024**2

                long_video["on"] = _needed(False) > min(frees)
                if _needed(long_video["on"]) > min(frees):
                    raise torch.OutOfMemoryError(
                        f"{w}×{h} por {frames} frames exige ~{_needed(True) / 1024**3:.1f} GB livres por GPU, "
                        f"mas só há {min(frees) / 1024**3:.1f} GB livres."
                    )

                final_prompt = self._build_h3_prompt(
                    p["prompt"],
                    frames / 24.0,
                    start_img is not None,
                    end_img is not None,
                    len(ref_imgs),
                    voice_path is not None,
                    triggers,
                )

                phase = {"name": "prep", "step_t": time.time(), "total": steps}

                def callback(step, latent=None, is_start=False, override_num_inference_steps=None, progress_unit=None, progress_title=None, **kwargs):
                    now = time.time()
                    if progress_unit == "layers":
                        total = override_num_inference_steps or 50
                        progress(0.16 + 0.12 * min(1.0, (step + 1) / total), f"codificando prompt ({max(0, step + 1)}/{total})…")
                        return
                    if progress_unit == "tiles":
                        total = override_num_inference_steps or 1
                        decoding = "Decod" in (progress_title or "")
                        base_f = 0.85 if decoding else 0.28
                        span_f = 0.11 if decoding else 0.04
                        msg = "decodificando VAE" if decoding else "codificando imagem"
                        progress(base_f + span_f * min(1.0, (step + 1) / total), f"{msg} ({max(0, step + 1)}/{total})…")
                        return
                    if is_start:
                        phase.update(name="denoise", step_t=now, total=override_num_inference_steps or steps)
                        progress(0.32, f"gerando vídeo + áudio (passo 0/{phase['total']})…")
                        return
                    total = phase.get("total", steps)
                    dt = now - phase["step_t"]
                    phase["step_t"] = now
                    done = step + 1
                    progress(0.32 + 0.52 * min(1.0, done / max(1, total)), f"passo {done}/{total} ({dt:.1f}s/it)…")

                gen_kwargs = dict(
                    input_prompt=final_prompt,
                    frame_num=frames,
                    height=h,
                    width=w,
                    sampling_steps=int(steps),
                    seed=int(seed),
                    shift=float(shift),
                    sample_solver=sampler,
                    fps=FPS,
                    guide_phases=1,
                    callback=callback,
                    image_refs_relative_size=100,
                    video_prompt_type="I" if ref_imgs else "",
                    audio_prompt_type="",
                )
                if start_img is not None:
                    gen_kwargs["image_start"] = h3_pipeline._pil_to_video(start_img)
                if end_img is not None:
                    gen_kwargs["image_end"] = h3_pipeline._pil_to_video(end_img)
                if ref_imgs:
                    gen_kwargs["input_ref_images"] = ref_imgs
                if voice_path:
                    gen_kwargs.update(audio_guide=voice_path, audio_prompt_type="A")

                print(
                    f"[Wan2GP] {mode} | {w}x{h} | {frames} frames | {steps} steps {sampler} | shift={shift} | seed={seed} | long_video={long_video['on']}",
                    flush=True,
                )
                pipeline._interrupt = False
                with torch.inference_mode():
                    result = pipeline.generate(**gen_kwargs)
                if result is None:
                    raise RuntimeError("Geração interrompida.")

                progress(0.96, "salvando MP4…")
                out_dir.mkdir(parents=True, exist_ok=True)
                name = f"{job['id']}.mp4"
                self._save_mp4_ram(result["x"], result.get("audio"), result.get("audio_sampling_rate", 32000), out_dir / name, fps=FPS)
                self._drop_file_cache(str(self.lora_dir))
                return {"file": name, "kind": "video"}
        finally:
            if voice_path and os.path.exists(voice_path):
                try:
                    os.remove(voice_path)
                except OSError:
                    pass
            for k in tp_cache:
                tp_cache[k] = None
            gc.collect()
            for dev in devices:
                with torch.cuda.device(dev):
                    torch.cuda.empty_cache()


def make_engine():
    want = os.environ.get("H3_ENGINE", "auto").lower()
    if want == "demo":
        return DemoEngine()
    w2g_dir = _discover_wan2gp_dir()
    if w2g_dir:
        try:
            import torch

            if want == "h3" or torch.cuda.is_available():
                return Wan2GPH3Engine(w2g_dir)
        except Exception:
            if want == "h3":
                return Wan2GPH3Engine(w2g_dir)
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
