import logging
from pathlib import Path

import folder_paths
from huggingface_hub import hf_hub_download


MODEL_FOLDER = "RelayVSR"
REPO_ID = "kopper/RelayVSR"
REVISION = "d43dc5545f9a3bd1c7730b68ebff4ab1f9199bd1"
WAN_FILE = "wan.safetensors"
FLASH_FILE = "flash.safetensors"


def ensure_checkpoint(filename, download_if_missing):
    path = folder_paths.get_full_path(MODEL_FOLDER, filename)
    if path is not None:
        return path
    target_dir = Path(folder_paths.get_folder_paths(MODEL_FOLDER)[0])
    if not download_if_missing:
        raise FileNotFoundError(
            f"RelayVSR checkpoint {filename} not found in {target_dir}. "
            f"Enable download_if_missing or download it from https://huggingface.co/{REPO_ID}."
        )
    logging.info("Downloading RelayVSR %s from %s to %s", filename, REPO_ID, target_dir)
    return hf_hub_download(REPO_ID, filename, revision=REVISION, local_dir=target_dir)


def ensure_checkpoints(download_if_missing):
    return (
        ensure_checkpoint(WAN_FILE, download_if_missing),
        ensure_checkpoint(FLASH_FILE, download_if_missing),
    )
