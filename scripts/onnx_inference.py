# File: scripts/onnx_inference.py

from pathlib import Path
from typing import Tuple, Union

import numpy as np
import onnxruntime as ort


def run_onnx_sanity_check(
    onnx_model_path: Union[str, Path],
    input_shape: Tuple[int, int, int, int],
) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """
    Runs a single forward pass using an ONNX model to verify inference correctness.

    The function loads the ONNX model with onnxruntime, creates a dummy input
    tensor with the specified shape, performs inference, and reports input
    and output tensor shapes.

    Parameters
    ----------
    onnx_model_path : Union[str, Path]
        Path to the exported ONNX model.
    input_shape : Tuple[int, int, int, int]
        Input tensor shape defined as
        (batch_size, channels, height, width).

    Returns
    -------
    Tuple[Tuple[int, ...], Tuple[int, ...]]
        Shapes of the input tensor and the output tensor.
    """

    try:
        from IPython.display import Markdown, display

        def md(text: str) -> None:
            display(Markdown(text))
    except Exception:

        def md(text: str) -> None:
            return None

    onnx_model_path = Path(onnx_model_path).resolve()

    md("### ONNX inference sanity check")
    md(f"ONNX model path `{onnx_model_path}`")
    md(f"Input shape `{input_shape}`")

    session = ort.InferenceSession(
        onnx_model_path.as_posix(),
        providers=["CPUExecutionProvider"],
    )

    input_name = session.get_inputs()[0].name

    dummy_input = np.random.randn(*input_shape).astype(np.float32)

    outputs = session.run(None, {input_name: dummy_input})
    output = outputs[0]

    md("### ONNX inference completed")
    md(f"Output shape `{output.shape}`")

    return dummy_input.shape, output.shape
