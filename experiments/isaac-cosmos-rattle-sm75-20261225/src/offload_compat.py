"""Experimental offline inference compatibility, not NVIDIA validated."""
import os
import torch
from torch import nn
from flashdreams.core.attention import NativeAttention


def run_staged(block, device, fn, enabled):
    if not enabled:
        return fn()
    if torch.is_grad_enabled():
        raise RuntimeError("offload is inference only")
    if any(p.device.type != "cpu" for p in block.parameters()):
        raise RuntimeError("offload block not CPU-resident")
    block.to(device=device)
    try:
        return fn()
    finally:
        # Immutable inference weights; synchronous restoration preserves storage
        # residency and avoids asynchronous use-after-move.
        block.to(device="cpu")


def select_native_single_rank(blocks, backend):
    if backend not in ("math", "efficient"):
        raise ValueError("explicit single-rank math or efficient attention only")
    for block in blocks:
        for attn in (block.self_attn, block.cross_attn):
            if getattr(attn.attn_op, "device_mesh", None) is not None:
                raise RuntimeError("context parallel unsupported")
            attn.attn_op = NativeAttention(qkv_format="bshd", backend=backend)


def low_memory_pipeline_to(pipeline, device):
    t = pipeline.diffusion_model.transformer
    cfg = t.config
    if (
        type(pipeline).__name__ != "CosmoshPipeline"
        or cfg.cp_size != 1
        or cfg.use_cuda_graph
        or cfg.compile_network
        or cfg.guidance_scale != 1
    ):
        raise RuntimeError("isolated eager single-rank no-CFG CosmosH only")
    if cfg.dtype != torch.float16:
        raise RuntimeError("experimental FP16 path only")
    for component in (pipeline.image_encoder, pipeline.decoder):
        if (
            component.config.use_cuda_graph
            or component.config.use_compile
            or component.config.dtype != torch.float16
        ):
            raise RuntimeError("disable VAE graphs/compile and set FP16 explicitly")
    network = t.network
    blocks = network.blocks
    if any(p.device.type != "cpu" for p in pipeline.parameters()):
        raise RuntimeError("pipeline must be loaded on CPU first")
    network.blocks = nn.ModuleList()
    try:
        pipeline = pipeline.to(device=device).eval()
    finally:
        network.blocks = blocks
    network._stage_cpu_blocks = True
    select_native_single_rank(
        blocks, os.environ.get("COSMOSH_EXPERIMENTAL_SDPA", "efficient")
    )
    assert all(p.device.type == "cpu" for b in blocks for p in b.parameters())
    return pipeline
