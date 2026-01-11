# File: scripts/dataset.py

from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset


class EmotionDataset(Dataset):
    """
    Custom dataset for emotion recognition.

    Expects directory structure:
    root/
        angry/
        happy/
        ...
    """

    def __init__(
        self,
        root_dir: Path,
        transform: Optional[Callable] = None,
        class_to_idx: Optional[Dict[str, int]] = None,
        force_rgb: bool = False,
    ) -> None:
        """
        Parameters
        ----------
        root_dir : Path
            Path to split directory, for example data/processed/train.
        transform : Callable, optional
            torchvision-style transform applied to PIL image.
        class_to_idx : Dict[str, int], optional
            Explicit mapping from class name to label index.
            If None, mapping is inferred from directory names in sorted order.
        force_rgb : bool, optional
            If True, grayscale images are converted to RGB by channel duplication.
        """

        self.root_dir = Path(root_dir).resolve()
        self.transform = transform
        self.force_rgb = force_rgb

        if not self.root_dir.exists():
            raise FileNotFoundError(f"Dataset directory not found: {self.root_dir}")

        self.samples: List[Tuple[Path, int]] = []

        class_dirs = [d for d in self.root_dir.iterdir() if d.is_dir()]
        if not class_dirs:
            raise RuntimeError(f"No class directories found in {self.root_dir}")

        if class_to_idx is None:
            class_names = sorted(d.name for d in class_dirs)
            self.class_to_idx = {name: idx for idx, name in enumerate(class_names)}
        else:
            self.class_to_idx = class_to_idx

        for class_name, label in self.class_to_idx.items():
            class_path = self.root_dir / class_name
            if not class_path.exists():
                continue

            for img_path in class_path.iterdir():
                if img_path.is_file():
                    self.samples.append((img_path, label))

        if not self.samples:
            raise RuntimeError(f"No image files found in {self.root_dir}")

        try:
            from IPython.display import Markdown, display

            display(Markdown("### EmotionDataset initialized"))
            display(Markdown(f"Root directory `{self.root_dir}`"))
            display(Markdown(f"Number of samples `{len(self.samples)}`"))
            display(Markdown(f"Number of classes `{len(self.class_to_idx)}`"))
            display(Markdown(f"Force RGB `{self.force_rgb}`"))
        except Exception:
            pass

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[index]

        with Image.open(img_path) as img:
            if self.force_rgb and img.mode != "RGB":
                img = img.convert("RGB")

            if self.transform is not None:
                img = self.transform(img)

        return img, label
