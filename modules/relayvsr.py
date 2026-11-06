import torch

import comfy.model_management
import comfy.model_patcher
import comfy.utils

from ..vendor.refvsr_inference.checkpoints import load_checkpoints
from ..vendor.refvsr_inference.models.wan.sampling import WanVSRPipeline
from ..vendor.refvsr_inference.runtime.streaming import CollaborativeFrameStream, InputFrame


PRECISIONS = {"bf16": torch.bfloat16, "fp16": torch.float16}
SCALE = 4
# Peak activation VRAM on top of the weights measured ~1.8 KB per output pixel (624x360 input, bf16).
ACTIVATION_BYTES_PER_OUTPUT_PIXEL = 2048


class RelayVSRModel(torch.nn.Module):
    def __init__(self, wan, flash, compute_dtype):
        super().__init__()
        self.wan = wan
        self.flash = flash
        self.compute_dtype = compute_dtype


def load_relayvsr(wan_path, flash_path, precision):
    dtype = PRECISIONS[precision]
    offload_device = comfy.model_management.unet_offload_device()
    wan, flash = load_checkpoints(wan_path, flash_path, device=offload_device, dtype=dtype)
    return comfy.model_patcher.ModelPatcher(
        RelayVSRModel(wan, flash, dtype),
        load_device=comfy.model_management.get_torch_device(),
        offload_device=offload_device,
    )


def _input_frames(images):
    for index in range(images.shape[0]):
        rgb = images[index, ..., :3].mul(255).round_().clamp_(0, 255).to(torch.uint8)
        yield InputFrame(index, rgb.movedim(-1, 0).contiguous())


def upscale_frames(patcher, images, window_size, seed, prompt=None):
    frames, height, width = images.shape[:3]
    memory_required = height * width * SCALE * SCALE * ACTIVATION_BYTES_PER_OUTPUT_PIXEL
    comfy.model_management.load_models_gpu([patcher], memory_required=memory_required, force_full_load=True)

    model = patcher.model
    device = patcher.load_device
    dtype = model.compute_dtype
    wan, flash = model.wan, model.flash
    if prompt is None:
        prompt_embeds = wan.prompt_embeds
    else:
        prompt_embeds = prompt[0][0]
        if prompt_embeds.shape[-1] != wan.config.text_dim:
            raise ValueError(
                f"RelayVSR prompt needs Wan umT5-XXL conditioning ({wan.config.text_dim} features), "
                f"got {prompt_embeds.shape[-1]}. Load the text encoder with CLIPLoader type 'wan'."
            )
        prompt_embeds = prompt_embeds.to(device=device, dtype=dtype)
    sampler = WanVSRPipeline(
        scheduler_config={"num_train_timesteps": 1000, "shift": 5.0},
        sampling={
            "execution_mode": "streaming",
            "num_inference_steps": 1,
            "timesteps": [1000],
            "guidance_scale": 1.0,
            "seed": seed,
            "kv_cache_window_size": wan.temporal_context_frames,
        },
    )
    sampler.prepare_streaming(model=wan, prompt_embeds=prompt_embeds, device=device, compute_dtype=dtype)
    stream = CollaborativeFrameStream(
        wan_model=wan,
        flash_model=flash,
        wan_pipeline=sampler,
        prompt_embeds=prompt_embeds,
        device=device,
        compute_dtype=dtype,
        window_size=window_size,
        seed=seed,
    )

    out = torch.empty(
        (frames, height * SCALE, width * SCALE, 3),
        dtype=comfy.model_management.intermediate_dtype(),
        device=comfy.model_management.intermediate_device(),
    )
    pbar = comfy.utils.ProgressBar(frames)
    try:
        for result in stream.frames(_input_frames(images)):
            frame = result.rgb[0].movedim(0, -1).to(out.dtype)
            out[result.index].copy_(frame.add_(1).mul_(0.5).clamp_(0, 1))
            pbar.update(1)
            comfy.model_management.throw_exception_if_processing_interrupted()
    finally:
        # RoPE plans are per-geometry GPU tensors; keep them scoped to this call.
        flash.backbone._inference_rope_plans = None
    return out
