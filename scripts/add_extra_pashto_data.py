#!/usr/bin/env python3
"""Add extra clean, zero-leakage Pashto training data:
  1) SherwinDesouza/pashto-common-voice-20 (validated CV20 Pashto)
  2) fsicoli/common_voice_22_0 other.tsv (down_votes == 0, strictly disjoint from dev/test)
Then rebuild Lhotse cuts, mix.json, and Pashto SentencePiece tokenizer.
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from datasets import Audio, load_dataset
from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parent))
from normalize_pashto import clean_for_training, is_valid_pashto
from prepare_pashto_data import (
    AUDIO_DIR, CUTS_DIR, DATA, MANIFEST_DIR, ROOT, TOK_DIR,
    _cv_worker, load_tsv, write_jsonl,
)


def load_eval_blocklist() -> tuple[set[str], set[str], set[str], set[str]]:
    """Collect every filename, sentence_id, client_id, and cleaned text in CV22 dev/test & FLEURS/Omni eval."""
    repo = "fsicoli/common_voice_22_0"
    block_paths: set[str] = set()
    block_sids: set[str] = set()
    block_cids: set[str] = set()
    block_texts: set[str] = set()

    for split_name in ("dev", "test"):
        p = Path(hf_hub_download(repo, f"transcript/ps/{split_name}.tsv", repo_type="dataset"))
        for r in load_tsv(p):
            block_paths.add(Path(r["path"]).name)
            if r.get("sentence_id"):
                block_sids.add(r["sentence_id"])
            if r.get("client_id"):
                block_cids.add(r["client_id"])
            t = clean_for_training(r.get("sentence", ""))
            if t:
                block_texts.add(t)

    # Also block any text from our existing test/valid manifests
    for m in MANIFEST_DIR.glob("test_*.jsonl"):
        for line in m.read_text(encoding="utf-8").splitlines():
            if line.strip():
                block_texts.add(clean_for_training(json.loads(line)["text"]))
    val_m = MANIFEST_DIR / "valid.jsonl"
    if val_m.exists():
        for line in val_m.read_text(encoding="utf-8").splitlines():
            if line.strip():
                block_texts.add(clean_for_training(json.loads(line)["text"]))

    # Also collect already-included cv22_train stems so we do not duplicate
    existing_stems: set[str] = set()
    cv_tr = MANIFEST_DIR / "cv22_train.jsonl"
    if cv_tr.exists():
        for line in cv_tr.read_text(encoding="utf-8").splitlines():
            if line.strip():
                existing_stems.add(Path(json.loads(line)["audio"]).stem)
    print(
        f"Blocklist: {len(block_paths)} paths, {len(block_sids)} sids, "
        f"{len(block_cids)} clients, {len(block_texts)} eval texts, {len(existing_stems)} existing cv22_train",
        flush=True,
    )
    return block_paths, block_sids, block_cids, block_texts, existing_stems


def prepare_cv20(block_paths, block_sids, block_cids, block_texts, existing_stems) -> list[dict]:
    print("\n=== 1/2 Preparing SherwinDesouza/pashto-common-voice-20 ===", flush=True)
    kept: list[dict] = []
    seen_stems = set(existing_stems)
    with ProcessPoolExecutor(max_workers=16) as pool:
        for split in ("train", "validation"):
            ds = load_dataset("SherwinDesouza/pashto-common-voice-20", split=split)
            ds = ds.cast_column("path", Audio(decode=False))
            tasks = []
            for idx, r in enumerate(ds):
                if r.get("client_id") in block_cids or r.get("sentence_id") in block_sids:
                    continue
                down = int(r.get("down_votes") or 0)
                up = int(r.get("up_votes") or 0)
                if down > 0 or up < 1:
                    continue
                txt = clean_for_training(r.get("sentence") or "")
                if not is_valid_pashto(txt) or txt in block_texts:
                    continue
                aud = r["path"]
                orig_name = Path(aud.get("path") or f"cv20_{split}_{idx}.mp3").name
                stem = Path(orig_name).stem
                if orig_name in block_paths or stem in seen_stems:
                    continue
                seen_stems.add(stem)
                raw = aud.get("bytes")
                if not raw:
                    continue
                cid = f"cv20_{split}_{idx:06d}"
                out_path = str(AUDIO_DIR / "cv20" / f"{cid}.flac")
                tasks.append((raw, out_path, cid, txt))
                if len(tasks) >= 2000:
                    for res in pool.map(_cv_worker, tasks, chunksize=32):
                        if res is not None:
                            kept.append(res)
                    tasks.clear()
            if tasks:
                for res in pool.map(_cv_worker, tasks, chunksize=32):
                    if res is not None:
                        kept.append(res)
    print(f"  cv20 kept: {len(kept)} rows ({sum(r['duration'] for r in kept)/3600:.2f}h)", flush=True)
    return kept, seen_stems


def prepare_cv22_other(block_paths, block_sids, block_cids, block_texts, seen_stems) -> list[dict]:
    print("\n=== 2/2 Preparing fsicoli/common_voice_22_0 other.tsv (down_votes==0, disjoint) ===", flush=True)
    repo = "fsicoli/common_voice_22_0"
    other_tsv = Path(hf_hub_download(repo, "transcript/ps/other.tsv", repo_type="dataset"))
    target_map: dict[str, str] = {}
    for r in load_tsv(other_tsv):
        fname = Path(r["path"]).name
        stem = Path(fname).stem
        if fname in block_paths or stem in seen_stems:
            continue
        if r.get("client_id") in block_cids or r.get("sentence_id") in block_sids:
            continue
        down = int(r.get("down_votes") or 0)
        if down > 0:
            continue
        txt = clean_for_training(r.get("sentence") or "")
        if not is_valid_pashto(txt) or txt in block_texts:
            continue
        target_map[fname] = txt
    print(f"  eligible cv22_other rows: {len(target_map)}", flush=True)

    kept: list[dict] = []
    seen_done: set[str] = set()
    with ProcessPoolExecutor(max_workers=16) as pool:
        for tf_rel in ("audio/ps/other/ps_other_0.tar", "audio/ps/other/ps_other_1.tar"):
            tar_path = Path(hf_hub_download(repo, tf_rel, repo_type="dataset"))
            print(f"  decoding {tf_rel}...", flush=True)
            tasks = []
            with tarfile.open(tar_path, "r") as tf:
                for member in tf:
                    if not member.isfile():
                        continue
                    fname = Path(member.name).name
                    if fname in seen_done or fname not in target_map:
                        continue
                    seen_done.add(fname)
                    fobj = tf.extractfile(member)
                    if fobj is None:
                        continue
                    raw = fobj.read()
                    stem = Path(fname).stem
                    cid = f"cv22_other_{stem}"
                    out_path = str(AUDIO_DIR / "cv22_other" / f"{stem}.flac")
                    tasks.append((raw, out_path, cid, target_map[fname]))
                    if len(tasks) >= 2000:
                        for res in pool.map(_cv_worker, tasks, chunksize=32):
                            if res is not None:
                                kept.append(res)
                        tasks.clear()
            if tasks:
                for res in pool.map(_cv_worker, tasks, chunksize=32):
                    if res is not None:
                        kept.append(res)
    print(f"  cv22_other kept: {len(kept)} rows ({sum(r['duration'] for r in kept)/3600:.2f}h)", flush=True)
    return kept


def main() -> None:
    block_paths, block_sids, block_cids, block_texts, existing_stems = load_eval_blocklist()
    cv20_rows, seen_stems = prepare_cv20(block_paths, block_sids, block_cids, block_texts, existing_stems)
    cv22_other_rows = prepare_cv22_other(block_paths, block_sids, block_cids, block_texts, seen_stems)

    write_jsonl(MANIFEST_DIR / "cv20_train.jsonl", cv20_rows)
    write_jsonl(MANIFEST_DIR / "cv22_other_train.jsonl", cv22_other_rows)

    py = sys.executable
    prep_cuts = str(ROOT / "upstream/tinyasr/train/prepare_cuts.py")
    for name in ("cv20_train", "cv22_other_train"):
        out_cut = CUTS_DIR / f"{name}.jsonl.gz"
        if out_cut.exists():
            out_cut.unlink()
        subprocess.run([
            py, prep_cuts, "--input", str(MANIFEST_DIR / f"{name}.jsonl"),
            "--lang", "ps", "--out-cuts", str(out_cut),
        ], check=True)

    # Balanced multi-domain mixture (~130+ hours total):
    # Give Omnilingual field recordings strong weight alongside large Common Voice & FLEURS
    mix = {
        str((CUTS_DIR / "cv20_train.jsonl.gz").resolve()): 0.34,
        str((CUTS_DIR / "cv22_other_train.jsonl.gz").resolve()): 0.24,
        str((CUTS_DIR / "omni_train.jsonl.gz").resolve()): 0.24,
        str((CUTS_DIR / "cv22_train.jsonl.gz").resolve()): 0.08,
        str((CUTS_DIR / "fleurs_train.jsonl.gz").resolve()): 0.10,
    }
    (CUTS_DIR / "mix_v2.json").write_text(json.dumps(mix, indent=2) + "\n", encoding="utf-8")

    # Retrain Pashto BPE tokenizer on ALL training text (~90k sentences)
    train_txt = DATA / "train_text_ps_v2.txt"
    with train_txt.open("w", encoding="utf-8") as f:
        for mname in ("cv20_train", "cv22_other_train", "cv22_train", "omni_train", "fleurs_train"):
            for line in (MANIFEST_DIR / f"{mname}.jsonl").read_text(encoding="utf-8").splitlines():
                if line.strip():
                    f.write(json.loads(line)["text"] + "\n")
    tok_v2 = DATA / "tok_v2" / "ps"
    if tok_v2.exists():
        shutil.rmtree(tok_v2)
    subprocess.run([
        py, str(ROOT / "upstream/tinyasr/train/train_tokenizer.py"),
        "--text", str(train_txt), "--output-dir", str(tok_v2), "--size", "1024",
    ], check=True)
    print("\nALL EXTRA PASHTO DATA & V2 TOKENIZER READY!", flush=True)


if __name__ == "__main__":
    main()
