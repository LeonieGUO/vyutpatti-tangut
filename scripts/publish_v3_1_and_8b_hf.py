#!/usr/bin/env python3
"""Sanitized Hugging Face publisher for Vyutpatti-Tangut-4B v3.1 & Vyutpatti-Tangut-8B v1.0.

Model cards live in `hf_model_cards_v3_1_8b.py` (single source of truth).
Usage: TANGUT_CKPT_ROOT=<checkpoint dir> python scripts/publish_v3_1_and_8b_hf.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from huggingface_hub import HfApi

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hf_model_cards_v3_1_8b import CARDS, PRIVACY_PATTERNS  # noqa: E402

COLLECTION_SLUG = "XiajieGuo/vyutpatti-tangut-philology-suite-6b2f81106960db7e8e54f00f"
LOCAL_DIRS = {
    "XiajieGuo/vyutpatti-tangut-4b-sft-v3.1": "vyutpatti-tangut-4b-sft-v3.1",
    "XiajieGuo/vyutpatti-tangut-4b-rlvr-v3.1": "vyutpatti-tangut-4b-rlvr-v3.1",
    "XiajieGuo/vyutpatti-tangut-8b-sft": "vyutpatti-tangut-8b-sft",
    "XiajieGuo/vyutpatti-tangut-8b-rlvr": "vyutpatti-tangut-8b-rlvr",
}


def audit_dir(folder: Path) -> None:
    for p in folder.iterdir():
        if p.is_file() and p.suffix in (".json", ".md", ".jinja", ".txt"):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for bad in PRIVACY_PATTERNS:
                assert bad not in txt, f"PRIVACY LEAK `{bad}` detected in {folder.name}/{p.name}!"


def main() -> None:
    ckpt_root = Path(os.environ["TANGUT_CKPT_ROOT"])
    api = HfApi()
    for repo_id, local_name in LOCAL_DIRS.items():
        folder = ckpt_root / local_name
        assert (folder / "config.json").exists(), f"Missing checkpoint: {folder}"
        (folder / "README.md").write_text(CARDS[repo_id].strip() + "\n", encoding="utf-8")
        audit_dir(folder)
        print(f"==> Uploading {local_name} -> https://huggingface.co/{repo_id} ...", flush=True)
        api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
        api.upload_folder(
            folder_path=str(folder),
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Publish sanitized {local_name} (Apache-2.0)",
        )
        try:
            api.add_collection_item(
                collection_slug=COLLECTION_SLUG, item_id=repo_id, item_type="model", exists_ok=True
            )
        except Exception as exc:
            print(f"    Collection pin note for {repo_id}: {exc}", flush=True)
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
