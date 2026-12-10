"""Loading of the raw Telco Customer Churn dataset (local file or automatic download)."""
import logging
import urllib.request
from pathlib import Path
from typing import Optional

import pandas as pd

import config

LOGGER = logging.getLogger(__name__)


def find_local_dataset() -> Optional[Path]:
    """Return the first dataset file found in ``datasets/raw`` or ``None``.

    Excel files (the Kaggle/IBM Cognos version) are preferred over CSV files.
    """
    if not config.RAW_DATA_DIR.exists():
        return None
    extensions = config.SUPPORTED_EXTENSIONS
    candidates = [
        path for path in config.RAW_DATA_DIR.iterdir() if path.suffix.lower() in extensions
    ]
    candidates.sort(key=lambda path: (extensions.index(path.suffix.lower()), path.name))
    return candidates[0] if candidates else None


def download_dataset(url: Optional[str] = None, target_dir: Optional[Path] = None) -> Path:
    """Download the fallback CSV dataset so the app works without manual setup."""
    url = url or config.FALLBACK_DATASET_URL
    target_dir = target_dir or config.RAW_DATA_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / config.FALLBACK_DATASET_NAME
    LOGGER.info("Downloading dataset from %s", url)
    with urllib.request.urlopen(url, timeout=60) as response:
        target_path.write_bytes(response.read())
    return target_path


def load_raw_data(path: Optional[Path] = None) -> pd.DataFrame:
    """Read the raw dataset from ``path``, from ``datasets/raw`` or from the internet."""
    dataset_path = Path(path) if path else find_local_dataset()
    if dataset_path is None:
        dataset_path = download_dataset()
    LOGGER.info("Reading dataset %s", dataset_path)
    if dataset_path.suffix.lower() == ".xlsx":
        return pd.read_excel(dataset_path)
    return pd.read_csv(dataset_path)
