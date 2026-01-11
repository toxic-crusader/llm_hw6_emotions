# File: scripts/preprocess.py

import shutil
from pathlib import Path
from typing import Tuple

from PIL import Image


def preprocess_dataset(
    raw_root: Path,
    processed_root: Path,
    expected_size: Tuple[int, int],
    expected_mode: str,
) -> None:
    """
    Normalize dataset structure and image properties.

    Images are copied from raw_root to processed_root while preserving
    train/validation and class hierarchy. If an image does not match
    the expected size or color mode, it is converted before saving.

    Parameters
    ----------
    raw_root : Path
        Path to raw dataset root containing train and validation directories.
    processed_root : Path
        Target directory for processed dataset.
    expected_size : Tuple[int, int]
        Expected image size as (width, height).
    expected_mode : str
        Expected PIL image mode, for example "L" or "RGB".
    """

    try:
        from IPython.display import Markdown, display

        def md(text: str) -> None:
            display(Markdown(text))
    except Exception:

        def md(text: str) -> None:
            return None

    raw_root = raw_root.resolve()
    processed_root = processed_root.resolve()
    processed_root.mkdir(parents=True, exist_ok=True)

    total_files = 0
    converted_files = 0

    md("### Dataset preprocessing started")
    md(f"Raw root `{raw_root}`")
    md(f"Processed root `{processed_root}`")
    md(f"Expected size `{expected_size}`")
    md(f"Expected mode `{expected_mode}`")

    for split in ["train", "validation"]:
        source_split = raw_root / split
        target_split = processed_root / split
        target_split.mkdir(parents=True, exist_ok=True)

        md(f"#### Processing split `{split}`")

        for class_dir in source_split.iterdir():
            if not class_dir.is_dir():
                continue

            target_class_dir = target_split / class_dir.name
            target_class_dir.mkdir(parents=True, exist_ok=True)

            for image_path in class_dir.iterdir():
                if not image_path.is_file():
                    continue

                total_files += 1
                target_path = target_class_dir / image_path.name

                with Image.open(image_path) as img:
                    needs_conversion = False

                    if img.mode != expected_mode:
                        img = img.convert(expected_mode)
                        needs_conversion = True

                    if img.size != expected_size:
                        img = img.resize(expected_size)
                        needs_conversion = True

                    if needs_conversion:
                        img.save(target_path)
                        converted_files += 1
                    else:
                        shutil.copy2(image_path, target_path)

    md("### Dataset preprocessing finished")
    md(f"Total files processed `{total_files}`")
    md(f"Files converted `{converted_files}`")
