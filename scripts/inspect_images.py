# File: scripts/inspect_images.py

from pathlib import Path
from typing import Dict

from PIL import Image


def inspect_reference_image(root_dir: Path) -> Dict[str, object]:
    """
    Inspect a single image from the dataset and return its basic properties.

    The first image found in the directory tree is used as a reference.
    Extracted properties are printed for visibility in Jupyter notebooks.

    Parameters
    ----------
    root_dir : Path
        Root directory containing dataset splits and class folders.

    Returns
    -------
    Dict[str, object]
        Dictionary with reference image properties.
    """

    root_dir = root_dir.resolve()

    image_path = None
    for path in root_dir.rglob("*.jpg"):
        image_path = path
        break

    if image_path is None:
        raise RuntimeError("No images found in the specified directory")

    with Image.open(image_path) as img:
        reference = {
            "path": image_path,
            "size": img.size,
            "mode": img.mode,
        }

    try:
        from IPython.display import Markdown, display

        display(Markdown("### Reference image properties"))
        display(Markdown(f"Path: `{reference['path']}`"))
        display(Markdown(f"Size: `{reference['size']}`"))
        display(Markdown(f"Mode: `{reference['mode']}`"))
    except Exception:
        pass

    return reference
