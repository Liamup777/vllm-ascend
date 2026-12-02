#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#

import json
import os
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from vllm import envs
from vllm.logger import logger

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.utils import (
    ASCEND_QUANTIZATION_METHOD,
    COMPRESSED_TENSORS_METHOD,
    FP8_METHOD,
    enable_sfa,
)

# TODO(zzzzzz198): Currently three formats(float8_e8m0fnu, float4_e2m1fn_x2, hifloat8) have to be
# specified for some operators like GMM in Ascend950, while float8_e4m3fn does not. Remove these
# filterations when operators allow to pass data with these three dtypes directly.
QUANT_DTYPES = (torch_npu.float4_e2m1fn_x2, torch_npu.hifloat8)
SCALE_DTYPES = (torch_npu.float8_e8m0fnu,)


def is_fused_moe_layer(layer: torch.nn.Module) -> bool:
    from vllm.model_executor.layers.fused_moe import MoERunner, RoutedExperts

    return isinstance(layer, (MoERunner, RoutedExperts))


def get_dynamic_mx_quant_scale_alg(vllm_config=None) -> int:
    """Select the MX scale algorithm used by DynamicMxQuantV3.

    ``scale_alg=0`` derives a shared exponent directly from the block's
    maximum absolute value. ``scale_alg=1`` first maps that maximum to the
    destination FP8 range, then rounds the E8M0 scale exponent up to avoid
    quantization overflow. MiniMax M3 checkpoints require the latter.
    """
    if not get_current_hardware_profile().supports(HardwareCapability.DYNAMIC_MX_QUANT_SCALE_ALG_ONE):
        return 0

    if vllm_config is None:
        from vllm.forward_context import get_forward_context, is_forward_context_available

        if is_forward_context_available():
            scale_alg = get_forward_context().additional_kwargs.get("dynamic_mx_quant_scale_alg")
            if scale_alg is not None:
                return scale_alg

        from vllm.config import get_current_vllm_config

        vllm_config = get_current_vllm_config()

    model_config = vllm_config.model_config
    architectures = getattr(model_config, "architectures", None) or ()
    if isinstance(architectures, str):
        architectures = (architectures,)
    hf_text_config = getattr(model_config, "hf_text_config", None)
    model_type = getattr(hf_text_config, "model_type", None)
    if (
        any(isinstance(architecture, str) and architecture.startswith("MiniMaxM3") for architecture in architectures)
        or model_type == "minimax_m3"
    ):
        return 1
    return 0


def get_model_file(
    model: str | Path,
    filename: str,
    revision: str | None = None,
) -> Path | None:
    """Get a file from local model directory or download from remote repo.

    This function handles both local paths and remote repository IDs,
    automatically downloading files from HuggingFace Hub or ModelScope
    if they are not already cached.

    Args:
        model: Local directory path or HuggingFace/ModelScope repo id.
        filename: Name of the file to retrieve (e.g., "config.json").
        revision: Optional revision (branch, tag, or commit hash) for remote repos.

    Returns:
        Path to the file if found, None otherwise.
    """
    # Check if it's a local path
    model_path = Path(model) if isinstance(model, str) else model
    if model_path.exists():
        file_path = model_path / filename
        return file_path if file_path.exists() else None

    # Remote repo: try to download from HF Hub or ModelScope
    try:
        if envs.VLLM_USE_MODELSCOPE:
            from modelscope.hub.file_download import model_file_download  # type: ignore[import-untyped]

            downloaded_path = model_file_download(
                model_id=str(model),
                file_path=filename,
                revision=revision,
            )
            return Path(downloaded_path)
        else:
            from huggingface_hub import hf_hub_download

            downloaded_path = hf_hub_download(
                repo_id=str(model),
                filename=filename,
                revision=revision,
            )
            return Path(downloaded_path)
    except Exception as e:
        logger.warning("Could not download %s from %s: %s", filename, model, e)
        return None


def detect_quantization_method(model: str, revision: str | None = None) -> str | None:
    """Auto-detect the quantization method from model files.

    This function performs a lightweight check (JSON files only — no
    .safetensors or .bin inspection) to determine which quantization
    method was used to produce the weights in *model*.

    Works with both local directories (``/path/to/model``) and remote
    repository identifiers (``org/model-name``).  For remote repos the
    lookup goes through the HuggingFace / ModelScope cache, downloading
    config files if not already cached.

    Detection priority:
        1. **ModelSlim (Ascend)** – ``quant_model_description.json`` exists.
        2. **LLM-Compressor (compressed-tensors)** – ``config.json`` contains
           a ``quantization_config`` section with
           ``"quant_method": "compressed-tensors"``.
        3. **None** – neither condition is met; the caller should fall back to
           the default (float) behaviour.

    Args:
        model: Local directory path **or** HuggingFace / ModelScope repo id.
        revision: Optional model revision (branch, tag, or commit id).

    Returns:
        ``"ascend"`` for ModelSlim models,
        ``"compressed-tensors"`` for LLM-Compressor models,
        or ``None`` if no quantization signature is found.
    """
    from vllm_ascend.quantization.configs.modelslim_config import MODELSLIM_CONFIG_FILENAME

    # Case 1: ModelSlim — look for quant_model_description.json
    modelslim_path = get_model_file(model, MODELSLIM_CONFIG_FILENAME, revision=revision)
    if modelslim_path is not None:
        return ASCEND_QUANTIZATION_METHOD

    # Case 2: LLM-Compressor — look for compressed-tensors in config.json
    config_path = get_model_file(model, "config.json", revision=revision)
    if config_path is not None:
        try:
            with open(config_path) as f:
                config = json.load(f)
            quant_cfg = config.get("quantization_config")
            if isinstance(quant_cfg, dict):
                quant_method = quant_cfg.get("quant_method", "")
                if quant_method == COMPRESSED_TENSORS_METHOD:
                    return COMPRESSED_TENSORS_METHOD
            if isinstance(quant_cfg, dict):
                quant_method = quant_cfg.get("quant_method", "")
                if quant_method == FP8_METHOD:
                    return FP8_METHOD
        except (json.JSONDecodeError, OSError):
            pass

    # Case 3: No quantization signature found.
    return None


def maybe_auto_detect_quantization(vllm_config) -> None:
    """Auto-detect and apply the quantization method on *vllm_config*.

    This should be called during engine initialisation (from
    ``NPUPlatform.check_and_update_config``) **after** ``VllmConfig`` has been
    created but **before** heavy weights are loaded.

    Because ``check_and_update_config`` runs *after*
    ``VllmConfig.__post_init__`` has already evaluated
    ``_get_quantization_config`` (which returned ``None`` when
    ``model_config.quantization`` was not set), we must:

    1. Set ``model_config.quantization`` to the detected value.
    2. Recreate ``vllm_config.quant_config`` so that the quantization
       pipeline (``get_quant_config`` → ``QuantizationConfig`` →
       ``get_quant_method`` for every layer) is properly initialised.

    Rules:
        * If the user explicitly set ``--quantization``, that value is
          respected.  A warning is emitted when the detected method differs.
        * If no ``--quantization`` was given, the detected method (if any) is
          applied automatically.

    Args:
        vllm_config: A ``vllm.config.VllmConfig`` instance (mutable).
    """
    model_config = vllm_config.model_config
    model = model_config.model
    revision = model_config.revision
    user_quant = model_config.quantization
    detected = detect_quantization_method(model, revision=revision)

    if detected is None:
        logger.info(
            'No quantization signature detected from model files for "%s". '
            "The model will be loaded as float. "
            'To force a quantization method, pass "--quantization <method>" explicitly.',
            model,
        )
        return

    if user_quant is not None:
        # User explicitly specified a quantization method.
        if user_quant != detected:
            logger.warning(
                "Auto-detected quantization method '%s' from model "
                "files for '%s', but user explicitly specified "
                "'--quantization %s'. Respecting the user-specified "
                "value. If you encounter errors during model loading, "
                "consider using '--quantization %s' instead.",
                detected,
                model,
                user_quant,
                detected,
            )
        return

    # No user-specified quantization — apply auto-detected value.
    model_config.quantization = detected
    logger.info(
        "Auto-detected quantization method '%s' from model files "
        "for '%s'. To override, pass '--quantization <method>' explicitly.",
        detected,
        model,
    )

    # Recreate quant_config on VllmConfig.  The original __post_init__
    # already ran _get_quantization_config(), but at that point
    # model_config.quantization was None so it returned None.  Now that
    # we've set it, we need to build the actual QuantizationConfig so the
    # downstream model-loading code can use it.
    from vllm.config import VllmConfig as _VllmConfig

    vllm_config.quant_config = _VllmConfig._get_quantization_config(model_config, vllm_config.load_config)


def enable_fa_quant(vllm_config, layer_name=None) -> bool:
    model_config = getattr(vllm_config, "model_config", None)
    if model_config is None or not model_config.use_mla:
        return False
    if enable_sfa(vllm_config):
        return False
    cache_config = getattr(vllm_config, "cache_config", None)
    if cache_config is None or cache_config.cache_dtype not in ["fp8", "int8"]:
        return False
    is_kv_consumer = vllm_config.kv_transfer_config is not None and vllm_config.kv_transfer_config.is_kv_consumer
    if not is_kv_consumer and not get_current_hardware_profile().supports(HardwareCapability.FP8_ATTENTION):
        return False
    if vllm_config.quant_config is not None and getattr(vllm_config.quant_config, "enable_fa_quant", False):
        if layer_name is not None:
            # Determine whether quantization is enabled at each layer.
            return vllm_config.quant_config.enabling_fa_quant(vllm_config, layer_name)
        else:
            return True
    raise ValueError(
        "The current MLA‑related models adopt static quantization. "
        "KV quantization is configured via `--kv‑cache‑dtype` upon service startup, "
        "and the corresponding quantized weights are required."
    )


# =====================================================================
# HiF4 (W4A4_HIFP4) pseudo-quantization support
# Added by port from vllm-ascend c4a16 branch
# =====================================================================
from vllm.triton_utils import HAS_TRITON  # noqa: E402

HIF4_QUANT_TYPE = "W4A4_HIFP4"
_HIF4_BLOCK_SIZE = 64
_HIF4_DEQUANT_GROUPS_PER_CHUNK = 16384
_HIF4_SCALE_MIN_EXP = -48

# Layout of the 32-bit HiF4 ``weight_scale`` word.
#
# ``legacy``: msmodelslim before commit 10056b09.  Memory bytes are
#     [Lv3 byte0, Lv3 byte1, Lv2, Lv1], and every E1 flag byte is packed
#     most-significant bit first (entry i -> bit 7 - i).
# ``device``: MindStudio-ModelSlim_HIF4 from 10056b09 on (the layout the
#     Ascend dequant operators read).  Memory bytes are
#     [Lv1, Lv2, Lv3 byte0, Lv3 byte1], and E1 flags are packed least
#     significant bit first (entry i -> bit i).
#
# The decode kernels below implement ``legacy``; ``device`` checkpoints are
# repacked once at load time by ``convert_hif4_scale_layout``.
HIF4_SCALE_LAYOUT = os.environ.get("HIF4_SCALE_LAYOUT", "legacy").strip().lower()
if HIF4_SCALE_LAYOUT not in ("legacy", "device"):
    raise ValueError(f"HIF4_SCALE_LAYOUT must be 'legacy' or 'device', got {HIF4_SCALE_LAYOUT!r}")


def _reverse_bits_u8(x: torch.Tensor) -> torch.Tensor:
    """Reverse the eight bits of each uint8 element."""
    x = ((x & 0x55) << 1) | ((x >> 1) & 0x55)
    x = ((x & 0x33) << 2) | ((x >> 2) & 0x33)
    return ((x & 0x0F) << 4) | ((x >> 4) & 0x0F)


@torch.no_grad()
def convert_hif4_scale_layout(scale: torch.Tensor) -> torch.Tensor:
    """Repack ``device``-layout HiF4 scale words into the ``legacy`` order.

    The two layouts carry the same four bytes and the same E1 bitmaps, so the
    conversion is a byte permutation plus a bit reversal of the three E1
    bytes.  It runs once per tensor at weight-load time; the decode kernels
    then only ever see the legacy word order.
    """
    if HIF4_SCALE_LAYOUT != "device" or scale.numel() == 0:
        return scale
    if scale.dtype != torch.float32:
        raise ValueError(f"HiF4 scale words must be float32, got {scale.dtype}")
    words = scale.contiguous().view(torch.int32)
    lv1 = (words & 0xFF).to(torch.uint8)
    lv2 = _reverse_bits_u8(((words >> 8) & 0xFF).to(torch.uint8))
    lv3_lo = _reverse_bits_u8(((words >> 16) & 0xFF).to(torch.uint8))
    lv3_hi = _reverse_bits_u8(((words >> 24) & 0xFF).to(torch.uint8))
    # Little-endian words: [byte0, byte1, byte2, byte3] -> [Lv3 lo, Lv3 hi, Lv2, Lv1].
    legacy_bytes = torch.stack((lv3_lo, lv3_hi, lv2, lv1), dim=-1)
    return legacy_bytes.contiguous().view(torch.float32).reshape(scale.shape)


def quant_dequant_hif4(x, quant_type="hifx4", axe=-1):
    """Simulate a HiF4 quantize-dequantize round trip along ``axe``."""
    del quant_type
    if x.ndim == 0:
        raise ValueError("HiF4 pseudo quantization requires a tensor with at least one dimension")
    if not -x.ndim <= axe < x.ndim:
        raise IndexError(f"HiF4 quantization axis {axe} is out of range for a {x.ndim}D tensor")
    if not x.is_floating_point():
        raise TypeError(f"HiF4 pseudo quantization requires a floating-point tensor, got {x.dtype}")
    if x.numel() == 0:
        return x

    axis = axe % x.ndim
    original_size = x.shape[axis]
    # Serving fast path: one fused kernel instead of the ~20-op reference chain.
    if (
        HAS_TRITON
        and x.device.type == "npu"
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and axis == x.ndim - 1
        and original_size % _HIF4_BLOCK_SIZE == 0
        # The fused kernel wins on decode-sized batches; the torch chain
        # vectorizes better once the batch is large (prefill).
        and x.numel() <= 4_000_000
    ):
        from vllm_ascend.ops.triton.hif4_dequant import quant_dequant_hif4_triton

        return quant_dequant_hif4_triton(x)
    x_last = x.movedim(axis, -1) if axis != x.ndim - 1 else x
    padding = (-original_size) % _HIF4_BLOCK_SIZE
    if padding:
        pad_shape = (*x_last.shape[:-1], padding)
        x_last = torch.cat((x_last, x_last.new_zeros(pad_shape)), dim=-1)

    qdq_out = _quantize_hif4_kernel(x_last, -1)[..., :original_size]
    if axis != x.ndim - 1:
        qdq_out = qdq_out.movedim(-1, axis)
    return qdq_out.to(x.dtype)


def _quantize_hif4_kernel(x, qdim):
    if x.shape[qdim] % _HIF4_BLOCK_SIZE != 0:
        raise ValueError(f"HiF4 quantization dimension must be divisible by {_HIF4_BLOCK_SIZE}, got {x.shape[qdim]}")
    x = x.unflatten(qdim, (-1, 8, 2, 4))
    man_bits = 3
    x_unsigned = torch.abs(x)
    sign = torch.sign(x)

    max_lv3 = torch.max(x_unsigned, dim=qdim, keepdim=True)[0]
    max_lv2 = torch.max(max_lv3, dim=qdim - 1, keepdim=True)[0]
    max_lv1 = torch.max(max_lv2, dim=qdim - 2, keepdim=True)[0]

    div7 = torch.ones_like(max_lv1) / 7.0
    div7 = div7.to(torch.bfloat16).to(x.dtype)
    scale_factor = (max_lv1 * div7).float()
    min_scale = max(2.0**_HIF4_SCALE_MIN_EXP, torch.finfo(x.dtype).tiny)
    scale_factor = scale_factor.clamp_min(min_scale)

    e_sf = torch.floor(torch.log2(scale_factor))
    mant_sf = scale_factor / 2**e_sf * 2**7
    scale_factor = torch.round(mant_sf) / 2**7 * 2**e_sf

    e_sf = torch.floor(torch.log2(scale_factor))
    scale_factor = torch.round(scale_factor * torch.exp2(2 - e_sf)) * torch.exp2(e_sf - 2)

    rec_sf = (1.0 / scale_factor).to(torch.bfloat16).to(x.dtype)
    scale_lv2 = max_lv2 * rec_sf
    scale_lv2 = torch.exp2((scale_lv2.clip(0, 4) / 4).floor())
    scale_lv3 = torch.exp2(((max_lv3 * rec_sf / scale_lv2).clip(0, 2) / 2).floor())

    mant = x_unsigned / scale_lv2 / scale_lv3 * rec_sf
    mant = torch.floor(mant * 2 ** (man_bits - 1) + 0.5) / 2 ** (man_bits - 1)
    upper_bound = 2 - 2 ** (-man_bits + 1)
    mant = torch.clamp_max(mant, max=upper_bound)

    out = sign * mant * scale_lv2 * scale_lv3 * scale_factor
    out = out.flatten(qdim - 3, qdim)
    return out


def _unpack_uint8_to_bits_graph(u8_tensor):
    bits = (
        u8_tensor.unsqueeze(-1)
        .bitwise_and(torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.uint8, device=u8_tensor.device))
        .ne(0)
    )
    return bits.to(torch.float32) + 1.0


def _decode_e6m2_bits_graph(f_u8, bias=48):
    exp = ((f_u8 >> 2) & 0x3F).float() - bias
    mant = (f_u8 & 0x03).float() * 0.25 + 1.0
    return mant * torch.exp2(exp)


def unpack_hif4_scale_from_fp32_graph(weight, packed_scale_fp32, bias=48):
    weight_ori = weight.shape
    weight = weight.unflatten(-1, (-1, 8, 2, 4))

    leading_shape = packed_scale_fp32.shape[:-1]
    G = packed_scale_fp32.shape[-1]
    packed_int32 = packed_scale_fp32.view(torch.int32)

    f_u8 = (packed_int32 >> 24) & 0xFF
    l2_u8 = (packed_int32 >> 16) & 0xFF
    l3_u16 = packed_int32 & 0xFFFF

    l3_u8 = torch.stack((l3_u16 & 0xFF, (l3_u16 >> 8) & 0xFF), dim=-1)
    del packed_int32, l3_u16

    scale_factor_raw = _decode_e6m2_bits_graph(f_u8, bias=bias)
    scale_lv2_raw = _unpack_uint8_to_bits_graph(l2_u8)
    scale_lv3_raw = _unpack_uint8_to_bits_graph(l3_u8)
    del f_u8, l2_u8, l3_u8

    scale_factor = scale_factor_raw.reshape(*scale_factor_raw.shape, 1, 1, 1)
    scale_lv2 = scale_lv2_raw.reshape(*scale_lv2_raw.shape, 1, 1)
    scale_lv3 = scale_lv3_raw.reshape(*leading_shape, G, 8, 2, 1)
    del scale_factor_raw, scale_lv2_raw, scale_lv3_raw

    weight = weight * scale_factor * scale_lv2 * scale_lv3
    weight = weight.reshape(weight_ori)
    return weight.to(torch.bfloat16)


def unpack_dynamic_hif4_tensor(packed_tensor):
    init_shape = packed_tensor.shape
    device = packed_tensor.device
    target_shape = init_shape[:-1] + (init_shape[-1] * 2,)
    result = torch.empty(target_shape, dtype=torch.float32, device=device)
    packed_int8 = packed_tensor.to(torch.uint8)

    low_indices = packed_int8 & 0x0F
    low_sign = (low_indices >> 3) & 0x01
    low_abs = (low_indices & 0x07).to(torch.float32) * 0.25
    low_sign_multiplier = 1.0 - 2.0 * low_sign.to(torch.float32)
    result[..., 0::2] = low_abs * low_sign_multiplier

    high_indices = (packed_int8 >> 4) & 0x0F
    high_sign = (high_indices >> 3) & 0x01
    high_abs = (high_indices & 0x07).to(torch.float32) * 0.25
    high_sign_multiplier = 1.0 - 2.0 * high_sign.to(torch.float32)
    result[..., 1::2] = high_abs * high_sign_multiplier
    return result


@torch.no_grad()
def dequantize_hif4_weight(
    packed_weight,
    packed_scale,
    groups_per_chunk=_HIF4_DEQUANT_GROUPS_PER_CHUNK,
    *,
    expert_ids=None,
    use_triton=True,
    diagnostic_name=None,
):
    """Decode one packed HiF4 weight tensor to BF16.

    ``packed_scale`` is expected in the checkpoint's native word order; when
    ``HIF4_SCALE_LAYOUT=device`` it is repacked to the legacy order here.
    """
    packed_scale = convert_hif4_scale_layout(packed_scale)
    packed_group_size = _HIF4_BLOCK_SIZE // 2
    if groups_per_chunk <= 0:
        raise ValueError("groups_per_chunk must be positive")
    if packed_weight.dtype != torch.uint8 or packed_scale.dtype != torch.float32:
        raise ValueError("HiF4 requires uint8 weights and float32 packed scales")
    if packed_weight.ndim < 2 or packed_weight.shape[-1] % packed_group_size:
        raise ValueError("HiF4 weight rows must contain complete 64-value groups")
    expected_scale_shape = (*packed_weight.shape[:-1], packed_weight.shape[-1] // packed_group_size)
    if tuple(packed_scale.shape) != expected_scale_shape or packed_scale.device != packed_weight.device:
        raise ValueError("HiF4 scale shape/device must match the packed weight")

    if expert_ids is not None:
        if (
            packed_weight.ndim != 3
            or expert_ids.ndim != 1
            or expert_ids.dtype not in (torch.int32, torch.int64)
            or expert_ids.device != packed_weight.device
        ):
            raise ValueError("HiF4 expert IDs require a 3D weight and a 1D integer tensor on the same device")

    fused = (
        use_triton
        and HAS_TRITON
        and packed_weight.device.type == "npu"
        and packed_weight.is_contiguous()
        and packed_scale.is_contiguous()
    )
    if fused:
        from vllm_ascend.ops.triton.hif4_dequant import dequantize_hif4_triton

        return dequantize_hif4_triton(packed_weight, packed_scale, expert_ids)

    if expert_ids is not None:
        packed_weight = packed_weight.index_select(0, expert_ids)
        packed_scale = packed_scale.index_select(0, expert_ids)

    weight_groups = packed_weight.reshape(-1, packed_group_size)
    scale_groups = packed_scale.reshape(-1, 1)
    output = torch.empty((weight_groups.shape[0], _HIF4_BLOCK_SIZE), dtype=torch.bfloat16, device=packed_weight.device)
    for start in range(0, weight_groups.shape[0], groups_per_chunk):
        end = min(start + groups_per_chunk, weight_groups.shape[0])
        unpacked = unpack_dynamic_hif4_tensor(weight_groups[start:end])
        output[start:end].copy_(unpack_hif4_scale_from_fp32_graph(unpacked, scale_groups[start:end]))
        del unpacked
    return output.reshape(*packed_weight.shape[:-1], packed_weight.shape[-1] * 2)
