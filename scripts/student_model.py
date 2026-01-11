# File: scripts/student_model.py

from typing import Union

import torch
from torch import nn
from torchvision import models


def build_student_mobilenetv3_small(
    num_classes: int,
    device: Union[str, torch.device] = "cpu",
) -> nn.Module:
    """
    Builds a MobileNetV3-Small classification model as a student network.

    Parameters
    ----------
    num_classes : int
        Number of target classes.
    device : Union[str, torch.device], optional
        Device to move the model to. Defaults to "cpu".

    Returns
    -------
    nn.Module
        Student model ready for training or inference.
    """

    try:
        from IPython.display import Markdown, display

        def md(text: str) -> None:
            display(Markdown(text))
    except Exception:

        def md(text: str) -> None:
            return None

    md("### Building student model")
    md("Architecture `MobileNetV3-Small`")
    md(f"Number of classes `{num_classes}`")
    md(f"Device `{device}`")

    student = models.mobilenet_v3_small(
        weights=models.MobileNet_V3_Small_Weights.DEFAULT
    )

    in_features = student.classifier[-1].in_features
    student.classifier[-1] = nn.Linear(in_features, num_classes)

    student = student.to(device)

    md("### Student model ready")
    md(f"Classifier in_features `{in_features}`")
    md(f"Classifier out_features `{num_classes}`")

    return student
