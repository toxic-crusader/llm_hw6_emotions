# File: scripts/distill.py

from typing import Union

import torch
from torch import nn
from torch.utils.data import DataLoader


def distill_one_epoch(
    student: nn.Module,
    teacher: nn.Module,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    temperature: float = 4.0,
    alpha: float = 0.5,
    device: Union[str, torch.device] = "cpu",
) -> float:
    """
    Trains a student model for one epoch using knowledge distillation.

    Loss is computed as a weighted sum of:
    - Cross entropy with ground truth labels
    - KL divergence between student and teacher softened distributions

    Parameters
    ----------
    student : nn.Module
        Student model to train.
    teacher : nn.Module
        Teacher model used to generate soft targets. Teacher is not updated.
    train_loader : DataLoader
        DataLoader providing training batches.
    optimizer : torch.optim.Optimizer
        Optimizer for student parameters.
    temperature : float, optional
        Softmax temperature for distillation. Defaults to 4.0.
    alpha : float, optional
        Weight for hard label loss. Distillation weight is (1 - alpha).
        Defaults to 0.5.
    device : Union[str, torch.device], optional
        Device used for training. Defaults to "cpu".

    Returns
    -------
    float
        Average training loss for the epoch.
    """

    try:
        from IPython.display import Markdown, display

        def md(text: str) -> None:
            display(Markdown(text))
    except Exception:

        def md(text: str) -> None:
            return None

    ce_loss = nn.CrossEntropyLoss()
    kl_loss = nn.KLDivLoss(reduction="batchmean")

    teacher.eval()
    student.train()

    md("### Distillation training one epoch")
    md(f"Device `{device}`")
    md(f"Number of batches `{len(train_loader)}`")
    md(f"Temperature `{temperature}`")
    md(f"Alpha `{alpha}`")

    total_loss = 0.0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        with torch.no_grad():
            teacher_logits = teacher(images)

        student_logits = student(images)

        hard_loss = ce_loss(student_logits, labels)

        student_log_probs = nn.functional.log_softmax(
            student_logits / temperature, dim=1
        )
        teacher_probs = nn.functional.softmax(teacher_logits / temperature, dim=1)

        soft_loss = kl_loss(student_log_probs, teacher_probs) * (
            temperature * temperature
        )

        loss = alpha * hard_loss + (1.0 - alpha) * soft_loss

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)

    md("### Distillation epoch finished")
    md(f"Average training loss `{avg_loss:.4f}`")

    return avg_loss


def validate_student(
    student: nn.Module,
    val_loader: DataLoader,
    device: Union[str, torch.device] = "cpu",
) -> tuple[float, float]:
    """
    Evaluates a student model on validation data.

    Parameters
    ----------
    student : nn.Module
        Student model to evaluate.
    val_loader : DataLoader
        DataLoader providing validation batches.
    device : Union[str, torch.device], optional
        Device used for evaluation. Defaults to "cpu".

    Returns
    -------
    tuple[float, float]
        Average validation loss and validation accuracy.
    """

    try:
        from IPython.display import Markdown, display

        def md(text: str) -> None:
            display(Markdown(text))
    except Exception:

        def md(text: str) -> None:
            return None

    criterion = nn.CrossEntropyLoss()

    student.eval()

    md("### Student validation")
    md(f"Device `{device}`")
    md(f"Number of batches `{len(val_loader)}`")

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = student(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item()

            preds = torch.argmax(outputs, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    avg_loss = total_loss / len(val_loader)
    accuracy = correct / total

    md("### Student validation finished")
    md(f"Average validation loss `{avg_loss:.4f}`")
    md(f"Validation accuracy `{accuracy:.4f}`")

    return avg_loss, accuracy
