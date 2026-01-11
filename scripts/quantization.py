# File: scripts/quantization.py

from typing import Union

import torch
from torch import nn


def quantize_model_dynamic(
    model: nn.Module,
    device: Union[str, torch.device] = "cpu",
) -> nn.Module:
    """
    Applies dynamic quantization to a PyTorch model.

    Dynamic quantization converts the weights of supported layers
    (such as nn.Linear) to int8 while keeping activations in float.
    This reduces model size and can significantly speed up CPU inference
    without requiring retraining.

    Parameters
    ----------
    model : nn.Module
        Trained PyTorch model in evaluation mode.
    device : Union[str, torch.device], optional
        Target device for the quantized model. Defaults to "cpu".

    Returns
    -------
    nn.Module
        Dynamically quantized PyTorch model ready for inference.
    """

    try:
        from IPython.display import Markdown, display

        def md(text: str):
            display(Markdown(text))
    except Exception:

        def md(text: str):
            pass

    md("### Dynamic quantization")
    md("Quantizing model using PyTorch dynamic quantization")
    md(f"Target device `{device}`")

    model = model.to("cpu")
    model.eval()

    quantized_model = torch.quantization.quantize_dynamic(
        model,
        {nn.Linear},
        dtype=torch.qint8,
    )

    quantized_model = quantized_model.to(device)

    md("### Quantization finished")
    md("Supported layers quantized: `nn.Linear`")

    return quantized_model
