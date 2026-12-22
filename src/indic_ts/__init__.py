import os
from pathlib import Path


def models_dir() -> Path:
    """Folder holding the downloaded model repos, from the MODELS_DIR environment variable."""
    d = os.environ.get("MODELS_DIR")
    if not d:
        raise RuntimeError("Set MODELS_DIR to the folder holding indic-transcribe-core/ "
                           "and indic-conformer-600m-multilingual/")
    return Path(d)
