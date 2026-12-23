"""PyTorch -> ONNX with a fixed input of one 640 x 640 image."""
import torch

from .imaging import SIZE
from .model import load


class Outputs(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixel_values):
        r = self.model(pixel_values=pixel_values, return_dict=True)
        return r.logits, r.pred_boxes


def export(weights, target, opset=17, dynamo=False):
    """Eager attention, because it traces to plain ONNX operators. dynamo=True needs onnxscript."""
    import onnx
    model = Outputs(load(weights, attn_implementation="eager")).eval()
    extra = {"external_data": False} if dynamo else {}
    with torch.no_grad():
        torch.onnx.export(model, (torch.rand(1, 3, SIZE, SIZE),), str(target), input_names=["pixel_values"],
                          output_names=["logits", "pred_boxes"], opset_version=opset, dynamo=dynamo, **extra)
    onnx.checker.check_model(str(target))
    return target
