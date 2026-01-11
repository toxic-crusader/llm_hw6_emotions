# File: scripts/export_onnx.py

import contextlib
import io
import warnings
from pathlib import Path
from typing import Tuple

import torch
from torch import nn


def export_to_onnx(
    model: nn.Module,
    output_path: Path,
    input_shape: Tuple[int, int, int, int],
    opset_version: int = 17,
) -> Path:
    """
    Exports a trained PyTorch model to ONNX format for inference.

    The function switches the model to evaluation mode, temporarily moves it
    to CPU, and exports it as an ONNX computational graph using a dummy input
    tensor that defines the input contract.

    The exported ONNX model is intended strictly for inference and cannot be
    used for further training. During export, internal PyTorch warnings and
    verbose logs related to ONNX conversion are suppressed to keep Jupyter
    output clean and readable.

    After export, the model is restored to its original device.

    Parameters
    ----------
    model : nn.Module
        Trained PyTorch model. The model may reside on CPU or GPU.
    output_path : Path
        File path where the ONNX model will be saved.
    input_shape : Tuple[int, int, int, int]
        Input tensor shape defined as
        (batch_size, channels, height, width).
        Batch size may be dynamic in the exported model.
    opset_version : int, optional
        Target ONNX operator set version. Defaults to 17.

    Returns
    -------
    Path
        Path to the exported ONNX model file.

    Notes
    -----
    - The model is exported in inference-only mode.
    - The model is temporarily moved to CPU during export.
    - Dynamic batch size support is enabled via dynamic axes.
    - ONNX export warnings are suppressed intentionally and do not indicate
      export failure.
    """

    try:
        from IPython.display import Markdown, display

        def md(text: str) -> None:
            display(Markdown(text))
    except Exception:

        def md(text: str) -> None:
            return None

    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    md("### Exporting model to ONNX")
    md(f"Output path `{output_path}`")
    md(f"Input shape `{input_shape}`")
    md(f"ONNX opset version `{opset_version}`")

    model.eval()

    original_device = next(model.parameters()).device
    model_cpu = model.to("cpu")

    dummy_input = torch.randn(*input_shape, dtype=torch.float32)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with contextlib.redirect_stderr(io.StringIO()):
            torch.onnx.export(
                model_cpu,
                dummy_input,
                output_path,
                export_params=True,
                opset_version=opset_version,
                do_constant_folding=True,
                input_names=["input"],
                output_names=["output"],
                dynamic_axes={
                    "input": {0: "batch_size"},
                    "output": {0: "batch_size"},
                },
            )

    model.to(original_device)

    md("### ONNX export finished")
    md(f"Model saved to `{output_path}`")

    return output_path
