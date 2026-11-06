from comfy_api.latest import io

from .modules import PRECISIONS, ensure_checkpoints, load_relayvsr, upscale_frames


RelayVSRModelIO = io.Custom("RELAYVSR_MODEL")


class FLRelayVSRModelLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FLRelayVSRModelLoader",
            display_name="FL RelayVSR Model Loader",
            category="FL/RelayVSR",
            description="Load the RelayVSR Wan reference model and Flash decoder from models/RelayVSR. Missing checkpoints download from Hugging Face only when this node executes.",
            search_aliases=["relayvsr", "video super resolution", "vsr", "video upscale"],
            inputs=[
                io.Combo.Input(
                    "precision",
                    options=list(PRECISIONS),
                    default="bf16",
                    tooltip="Compute precision. Use fp16 on GPUs without bf16 support.",
                ),
                io.Boolean.Input(
                    "download_if_missing",
                    default=True,
                    tooltip="Download wan.safetensors (10 GB) and flash.safetensors (128 MB) from kopper/RelayVSR when they are missing.",
                ),
            ],
            outputs=[RelayVSRModelIO.Output("model")],
        )

    @classmethod
    def execute(cls, precision, download_if_missing):
        wan_path, flash_path = ensure_checkpoints(download_if_missing)
        return io.NodeOutput(load_relayvsr(wan_path, flash_path, precision))


class FLRelayVSRUpscale(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FLRelayVSRUpscale",
            display_name="FL RelayVSR Upscale 4x",
            category="FL/RelayVSR",
            description="4x real-world video super-resolution. Frames must be one video in order; a single image also works.",
            search_aliases=["relayvsr", "video super resolution", "vsr", "video upscale", "4x"],
            inputs=[
                RelayVSRModelIO.Input("model"),
                io.Image.Input("images"),
                io.Int.Input(
                    "window_size",
                    default=16,
                    min=2,
                    max=4096,
                    tooltip="Wan reference keyframes are generated every window_size - 1 frames. Larger values are faster; smaller values follow the references more closely.",
                ),
                io.Int.Input(
                    "seed",
                    default=42,
                    min=0,
                    max=0xFFFFFFFFFFFFFFFF,
                    control_after_generate=io.ControlAfterGenerate.fixed,
                ),
                io.Conditioning.Input(
                    "prompt",
                    optional=True,
                    tooltip="Experimental: replaces RelayVSR's built-in prompt. Use CLIP Text Encode with the Wan umT5-XXL text encoder (CLIPLoader type 'wan').",
                ),
            ],
            outputs=[io.Image.Output("images")],
        )

    @classmethod
    def execute(cls, model, images, window_size, seed, prompt=None):
        return io.NodeOutput(upscale_frames(model, images, window_size, seed, prompt))
