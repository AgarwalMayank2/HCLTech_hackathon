"""Make sure the model weights are in the Hugging Face cache (no network call if they already are).

Usage: python scripts/download_models.py REPO [REPO ...]"""
import sys

from huggingface_hub import snapshot_download

for repo in sys.argv[1:]:
    try:
        snapshot_download(repo, local_files_only=True)
        print(f"   cached      {repo}")
    except Exception:
        print(f"   downloading {repo} ...", flush=True)
        snapshot_download(repo)
