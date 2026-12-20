"""Upload hf_release/ to a Hugging Face model repo (requires HF_TOKEN; not run automatically).

    $env:HF_TOKEN="hf_..."
    python tools/publish_to_hf.py --repo-id <user>/entia-3s2 --private

Refuses to upload while LICENSE_TBD.md is the only license file.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REL = ROOT / "hf_release"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--private", action="store_true", default=False)
    ap.add_argument("--token", default=os.environ.get("HF_TOKEN", ""))
    a = ap.parse_args()
    if not a.token:
        raise SystemExit("HF_TOKEN not set; export it locally (never paste it into chat/git).")
    if (REL / "LICENSE_TBD.md").exists() and not (REL / "LICENSE").exists():
        raise SystemExit("Choose a LICENSE first: remove LICENSE_TBD.md and add LICENSE + README license field.")
    from huggingface_hub import HfApi
    api = HfApi(token=a.token)
    api.create_repo(repo_id=a.repo_id, repo_type="model", private=bool(a.private), exist_ok=True)
    api.upload_folder(folder_path=str(REL), repo_id=a.repo_id, repo_type="model",
                      commit_message="ENTIA-3s2 research preview")
    print("uploaded ->", "https://huggingface.co/" + a.repo_id)


if __name__ == "__main__":
    main()
