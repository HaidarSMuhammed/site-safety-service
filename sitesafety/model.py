"""Load RT-DETRv2 weights saved with save_pretrained; refuse a folder that does not match the architecture."""
from transformers import RTDetrV2ForObjectDetection


def load(folder, **kwargs):
    model, info = RTDetrV2ForObjectDetection.from_pretrained(
        str(folder), local_files_only=True, output_loading_info=True, **kwargs)
    bad = list(info["missing_keys"]) + list(info.get("mismatched_keys", []))
    if bad:
        raise ValueError(f"{folder}: {len(bad)} weights missing or of the wrong shape, e.g. {bad[:3]}")
    return model.float().eval()
