"""Store lookup from eullm/eullm bench/campaign/point.py at 91557a64 (AGPL-3.0-or-later)."""

import json
import os


def store_gguf(model_id: str):
    """The GGUF the EuLLM store holds for `model_id` (the first part of a
    split one), or None: llama-server is given the same file."""
    root = os.environ.get("EULLM_MODELS_DIR") or os.path.join(
        os.path.expanduser("~"), ".eullm", "models")
    d = os.path.join(root, model_id)
    try:
        with open(os.path.join(d, "manifest.json"), encoding="utf-8") as f:
            name = json.load(f).get("gguf_file")
        if name and os.path.exists(os.path.join(d, name)):
            return os.path.join(d, name)
    except (OSError, ValueError):
        pass
    try:
        files = sorted(n for n in os.listdir(d) if n.endswith(".gguf") and "mmproj" not in n)
    except OSError:
        return None
    return os.path.join(d, files[0]) if files else None
