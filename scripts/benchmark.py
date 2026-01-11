# File: scripts/benchmark.py

import time
from pathlib import Path
from typing import Tuple

import numpy as np
import onnxruntime as ort
import torch


def benchmark_pytorch(
    model: torch.nn.Module,
    input_shape: Tuple[int, int, int, int],
    iterations: int = 100,
) -> float:
    """
    Benchmarks PyTorch model inference time on CPU.

    Parameters
    ----------
    model : torch.nn.Module
        Trained PyTorch model.
    input_shape : Tuple[int, int, int, int]
        Input tensor shape as (batch_size, channels, height, width).
    iterations : int, optional
        Number of inference iterations.

    Returns
    -------
    float
        Average inference time in milliseconds.
    """

    model = model.to("cpu")
    model.eval()

    dummy_input = torch.randn(*input_shape)

    for _ in range(10):
        _ = model(dummy_input)

    start = time.perf_counter()

    for _ in range(iterations):
        _ = model(dummy_input)

    end = time.perf_counter()

    avg_time_ms = (end - start) / iterations * 1000.0
    return avg_time_ms


def benchmark_onnx(
    onnx_model_path: Path,
    input_shape: Tuple[int, int, int, int],
    iterations: int = 100,
) -> float:
    """
    Benchmarks ONNXRuntime model inference time on CPU.

    Parameters
    ----------
    onnx_model_path : Path
        Path to ONNX model.
    input_shape : Tuple[int, int, int, int]
        Input tensor shape as (batch_size, channels, height, width).
    iterations : int, optional
        Number of inference iterations.

    Returns
    -------
    float
        Average inference time in milliseconds.
    """

    session = ort.InferenceSession(
        onnx_model_path.as_posix(),
        providers=["CPUExecutionProvider"],
    )

    input_name = session.get_inputs()[0].name
    dummy_input = np.random.randn(*input_shape).astype(np.float32)

    for _ in range(10):
        _ = session.run(None, {input_name: dummy_input})

    start = time.perf_counter()

    for _ in range(iterations):
        _ = session.run(None, {input_name: dummy_input})

    end = time.perf_counter()

    avg_time_ms = (end - start) / iterations * 1000.0
    return avg_time_ms
