# File: scripts/train.py

from typing import Tuple, Union

import torch
from torch import nn
from torch.utils.data import DataLoader


def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: Union[str, torch.device] = "cpu",
) -> float:
    """
    Trains the model for a single epoch on the training dataset.

    Parameters
    ----------
    model : nn.Module
        Model to be trained.
    train_loader : DataLoader
        DataLoader providing training batches.
    criterion : nn.Module
        Loss function used for optimization.
    optimizer : torch.optim.Optimizer
        Optimizer updating model parameters.
    device : Union[str, torch.device], optional
        Device used for training. Defaults to "cpu".

    Returns
    -------
    float
        Average training loss over the epoch.
    """

    try:
        from IPython.display import Markdown, display

        def md(text: str) -> None:
            display(Markdown(text))
    except Exception:

        def md(text: str) -> None:
            return None

    model.train()

    md("### Training one epoch")
    md(f"Device `{device}`")
    md(f"Number of batches `{len(train_loader)}`")

    total_loss = 0.0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)

    md("### Epoch finished")
    md(f"Average training loss `{avg_loss:.4f}`")

    return avg_loss


def validate(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: Union[str, torch.device] = "cpu",
) -> Tuple[float, float]:
    """
    Evaluates the model on the validation dataset.

    Computes average validation loss and classification accuracy.

    Parameters
    ----------
    model : nn.Module
        Trained model to evaluate.
    val_loader : DataLoader
        DataLoader providing validation batches.
    criterion : nn.Module
        Loss function used for evaluation.
    device : Union[str, torch.device], optional
        Device used for evaluation. Defaults to "cpu".

    Returns
    -------
    Tuple[float, float]
        Average validation loss and validation accuracy.
    """

    try:
        from IPython.display import Markdown, display

        def md(text: str) -> None:
            display(Markdown(text))
    except Exception:

        def md(text: str) -> None:
            return None

    model.eval()

    md("### Validation")
    md(f"Device `{device}`")
    md(f"Number of batches `{len(val_loader)}`")

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item()

            preds = torch.argmax(outputs, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    avg_loss = total_loss / len(val_loader)
    accuracy = correct / total

    md("### Validation finished")
    md(f"Average validation loss `{avg_loss:.4f}`")
    md(f"Validation accuracy `{accuracy:.4f}`")

    return avg_loss, accuracy


def collect_predictions(
    model: nn.Module,
    data_loader: DataLoader,
    device: Union[str, torch.device] = "cpu",
) -> Tuple[list, list]:
    """
    Collects ground truth labels and model predictions.

    Parameters
    ----------
    model : nn.Module
        Trained model used for inference.
    data_loader : DataLoader
        DataLoader providing evaluation data.
    device : Union[str, torch.device], optional
        Device used for inference. Defaults to "cpu".

    Returns
    -------
    Tuple[list, list]
        Lists of ground truth labels and predicted labels.
    """

    model.eval()

    y_true = []
    y_pred = []

    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            preds = torch.argmax(outputs, dim=1)

            y_true.extend(labels.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())

    return y_true, y_pred
