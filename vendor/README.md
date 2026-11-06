# Vendored RelayVSR inference code

`refvsr_inference/` is copied from https://github.com/kopperx/RelayVSR at commit
`e856773350f53036d825404c9ea9228e6dffadca` (Apache-2.0).

Local changes:

- Two absolute `refvsr_inference.` imports are relative so the package loads from this node pack.
- `media.py` is removed; ComfyUI supplies frames as `IMAGE` tensors.
