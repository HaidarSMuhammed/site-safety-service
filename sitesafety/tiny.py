"""A randomly initialised model of the same architecture, small enough for tests and CI. No downloads.

python -m sitesafety.tiny OUT        writes OUT/model.onnx"""
import sys
import tempfile
from pathlib import Path

import torch
from transformers import RTDetrResNetConfig, RTDetrV2Config, RTDetrV2ForObjectDetection

from .data import NAMES


def build(seed=0):
    torch.manual_seed(seed)
    backbone = RTDetrResNetConfig(embedding_size=8, hidden_sizes=[8, 16, 32, 64], depths=[1, 1, 1, 1],
                                  layer_type="basic", out_features=["stage2", "stage3", "stage4"])
    config = RTDetrV2Config(
        backbone_config=backbone, encoder_in_channels=[16, 32, 64], encoder_hidden_dim=32, d_model=32,
        encoder_ffn_dim=64, decoder_ffn_dim=64, encoder_attention_heads=4, decoder_attention_heads=4,
        decoder_layers=2, decoder_in_channels=[32, 32, 32], num_queries=20, num_denoising=0,
        id2label=dict(enumerate(NAMES)), label2id={n: i for i, n in enumerate(NAMES)})
    return RTDetrV2ForObjectDetection(config).eval()


def save(folder):
    build().save_pretrained(folder)
    return Path(folder)


if __name__ == "__main__":
    from .export_onnx import export
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        export(save(tmp), out / "model.onnx")
    print(out / "model.onnx")
