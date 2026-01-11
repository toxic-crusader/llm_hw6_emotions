# File: scripts/download.py

import shutil
from pathlib import Path
from typing import Union

import kagglehub


def download_dataset(
    dataset_id: str,
    target_dir: Union[str, Path],
    force: bool = False,
) -> Path:
    """
    Download a dataset from Kaggle and copy it into a project controlled directory.

    If the target directory exists and is not empty, the download is skipped unless
    force=True. When force=True, the existing target directory is removed first.

    Parameters
    ----------
    dataset_id : str
        Kaggle dataset identifier, for example:
        "jonathanoheix/face-expression-recognition-dataset".
    target_dir : Union[str, Path]
        Local directory where the dataset should be stored.
    force : bool, optional
        If True, overwrite existing data by deleting the target directory first.
        Defaults to False.

    Returns
    -------
    Path
        Resolved Path to the local dataset directory.
    """

    try:
        from IPython.display import Markdown, display

        def md(text: str) -> None:
            display(Markdown(text))
    except Exception:

        def md(text: str) -> None:
            return None

    target_dir = Path(target_dir).resolve()

    md("### Downloading dataset")
    md(f"Dataset id `{dataset_id}`")
    md(f"Target directory `{target_dir}`")
    md(f"Force download `{force}`")

    if target_dir.exists() and any(target_dir.iterdir()) and not force:
        md("### Download skipped")
        md("Dataset already exists locally")
        return target_dir

    if target_dir.exists() and force:
        shutil.rmtree(target_dir)

    source_path = Path(kagglehub.dataset_download(dataset_id)).resolve()

    md("### Copying files")
    md(f"Source path `{source_path}`")

    shutil.copytree(source_path, target_dir)

    md("### Dataset downloaded")
    md(f"Files copied to `{target_dir}`")

    return target_dir


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    target_dir = project_root / "data" / "raw"
    dataset_id = "jonathanoheix/face-expression-recognition-dataset"

    final_path = download_dataset(
        dataset_id=dataset_id, target_dir=target_dir, force=False
    )
    print(f"Dataset is available at: {final_path}")
