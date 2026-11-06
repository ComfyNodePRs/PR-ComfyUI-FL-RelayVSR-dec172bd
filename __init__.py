from pathlib import Path

import folder_paths
from comfy_api.latest import ComfyExtension


folder_paths.add_model_folder_path(
    "RelayVSR",
    str(Path(folder_paths.models_dir) / "RelayVSR"),
    is_default=True,
)

from .nodes import FLRelayVSRModelLoader, FLRelayVSRUpscale


class FLRelayVSRExtension(ComfyExtension):
    async def get_node_list(self):
        return [
            FLRelayVSRModelLoader,
            FLRelayVSRUpscale,
        ]


async def comfy_entrypoint():
    return FLRelayVSRExtension()


WEB_DIRECTORY = "./web"

__all__ = ["comfy_entrypoint", "FLRelayVSRExtension", "WEB_DIRECTORY"]
