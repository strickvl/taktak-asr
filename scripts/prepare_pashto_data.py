#!/usr/bin/env python3
"""Download and prepare clean multi-dialect Pashto datasets for TinyASR (16kHz mono FLAC + JSONL + Lhotse cuts)."""
from __future__ import annotations

import csv
import io
import json
import os
import subprocess
import sys
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import av
import numpy as np
import soundfile as sf
from datasets import Audio, load_dataset
from huggingface_hub import hf_hub_download
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent))
from normalize_pashto import clean_for_training, is_valid_pashto

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
AUDIO_DIR = DATA / "audio"
MANIFEST_DIR = DATA / "manifests"
CUTS_DIR = DATA / "cuts"
TOK_DIR = DATA / "tok"

TARGET_SR = 16000
MIN_DUR = 0.5
MAX_DUR = 30.0


def decode_bytes_to_16k_mono(raw_bytes: bytes) -> tuple[np.ndarray, float]:
    """Decode any audio container (mp3/flac/wav/ogg) to float32 16kHz mono using PyAV or soundfile."""
    try:
        data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
        if sr != TARGET_SR:
            from math import gcd
            g = gcd(sr, TARGET_SR)
            mono = resample_poly(mono, TARGET_SR // g, sr // g).astype(np.float32)
        return mono, len(mono) / TARGET_SR
    except Exception:
        with av.open(io.BytesIO(raw_bytes)) as container:
            stream = container.streams.audio[0]
            resampler = av.audio.resampler.AudioResampler(format="fltp", layout="mono", rate=TARGET_SR)
            chunks = []
            for frame in container.decode(stream):
                for rf in resampler.resample(frame):
                    chunks.append(rf.to_ndarray()[0])
            for rf in resampler.resample(None):
                chunks.append(rf.to_ndarray()[0])
            mono = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
            return mono.astype(np.float32), len(mono) / TARGET_SR


def write_flac_if_valid(raw_bytes: bytes, out_path: Path) -> float | None:
    if out_path.exists():
        info = sf.info(out_path)
        if info.samplerate == TARGET_SR and info.channels == 1 and MIN_DUR <= info.duration <= MAX_DUR:
            return float(info.duration)
        return None
    try:
        mono, dur = decode_bytes_to_16k_mono(raw_bytes)
    except Exception:
        return None
    if not (MIN_DUR <= dur <= MAX_DUR):
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out_path, mono, TARGET_SR, subtype="PCM_16", format="FLAC")
    return dur


def _cv_worker(task: tuple[bytes, str, str, str]) -> dict | None:
    raw_bytes, out_path_str, cid, text = task
    dur = write_flac_if_valid(raw_bytes, Path(out_path_str))
    if dur is None:
        return None
    return {"id": cid, "audio": out_path_str, "text": text, "duration": round(dur, 4)}


def write_jsonl(path: Path, rows: list[dict]) -> float:
    path.parent.mkdir(parents=True, exist_ok=True)
    total_dur = 0.0
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            rel_audio = os.path.relpath(r["audio"], path.parent)
            rec = {"id": r["id"], "audio": rel_audio, "text": r["text"]}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            total_dur += float(r.get("duration", 0.0))
    print(f"  wrote {path.name}: {len(rows)} rows, {total_dur/3600:.2f}h", flush=True)
    return total_dur


def prepare_fleurs() -> tuple[list[dict], list[dict], list[dict]]:
    print("\n=== 1/3 Preparing FLEURS ps_af (shunyalabs/pashto-speech-dataset) ===", flush=True)
    out = {"train": [], "validation": [], "test": []}
    for split in ("train", "validation", "test"):
        ds = load_dataset("shunyalabs/pashto-speech-dataset", split=split)
        ds = ds.cast_column("audio", Audio(decode=False))
        for idx, row in enumerate(ds):
            text = clean_for_training(row["transcript"])
            if not is_valid_pashto(text):
                continue
            cid = f"fleurs_{split}_{idx:05d}"
            out_path = AUDIO_DIR / "fleurs" / split / f"{cid}.flac"
            raw = row["audio"]["bytes"]
            dur = write_flac_if_valid(raw, out_path)
            if dur is not None:
                out[split].append({"id": cid, "audio": str(out_path), "text": text, "duration": dur})
        print(f"  fleurs/{split}: {len(out[split])} kept ({sum(r['duration'] for r in out[split])/3600:.2f}h)", flush=True)
    return out["train"], out["validation"], out["test"]


def prepare_omnilingual() -> tuple[list[dict], list[dict], dict[str, list[dict]]]:
    print("\n=== 2/3 Preparing Meta Omnilingual Pashto (pbt/pbu/pst field recordings) ===", flush=True)
    train_rows: list[dict] = []
    dev_rows: list[dict] = []
    test_by_dialect: dict[str, list[dict]] = {}
    for cfg in ("pbt_Arab", "pbu_Arab", "pst_Arab"):
        short = cfg.split("_")[0]
        test_by_dialect[short] = []
        for split in ("train", "dev", "test"):
            ds = load_dataset("facebook/omnilingual-asr-corpus", cfg, split=split)
            ds = ds.cast_column("audio", Audio(decode=False))
            kept = []
            for idx, row in enumerate(ds):
                text = clean_for_training(row["raw_text"])
                if not is_valid_pashto(text):
                    continue
                cid = f"omni_{short}_{split}_{idx:05d}"
                out_path = AUDIO_DIR / "omnilingual" / short / split / f"{cid}.flac"
                raw = row["audio"]["bytes"]
                dur = write_flac_if_valid(raw, out_path)
                if dur is not None:
                    kept.append({"id": cid, "audio": str(out_path), "text": text, "duration": dur})
            print(f"  omni/{cfg}/{split}: {len(kept)} kept ({sum(r['duration'] for r in kept)/3600:.2f}h)", flush=True)
            if split == "train":
                train_rows.extend(kept)
            elif split == "dev":
                dev_rows.extend(kept)
            else:
                test_by_dialect[short].extend(kept)
    return train_rows, dev_rows, test_by_dialect


def load_tsv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


def prepare_cv22() -> tuple[list[dict], list[dict], list[dict]]:
    print("\n=== 3/3 Preparing Common Voice 22 Pashto (fsicoli/common_voice_22_0) ===", flush=True)
    repo = "fsicoli/common_voice_22_0"
    tsvs = {}
    for name in ("train", "dev", "test", "validated"):
        p = Path(hf_hub_download(repo, f"transcript/ps/{name}.tsv", repo_type="dataset"))
        tsvs[name] = load_tsv(p)
        print(f"  loaded {name}.tsv: {len(tsvs[name])} rows", flush=True)

    # Strict leak prevention: block any path, sentence_id, or client_id appearing in dev or test
    eval_paths: set[str] = set()
    eval_sentences: set[str] = set()
    eval_clients: set[str] = set()
    for split_name in ("dev", "test"):
        for r in tsvs[split_name]:
            eval_paths.add(r["path"])
            if r.get("sentence_id"):
                eval_sentences.add(r["sentence_id"])
            if r.get("client_id"):
                eval_clients.add(r["client_id"])

    # Build lookup maps: basename -> (split_target, cleaned_text)
    target_map: dict[str, tuple[str, str]] = {}
    for split_name in ("dev", "test"):
        for r in tsvs[split_name]:
            txt = clean_for_training(r.get("sentence", ""))
            if is_valid_pashto(txt):
                target_map[Path(r["path"]).name] = (split_name, txt)

    # Use train.tsv + all validated.tsv clips strictly disjoint from dev/test
    train_seen = set()
    for src_name in ("train", "validated"):
        for r in tsvs[src_name]:
            fname = Path(r["path"]).name
            if fname in target_map or fname in train_seen:
                continue
            if r["path"] in eval_paths:
                continue
            if r.get("sentence_id") in eval_sentences:
                continue
            if r.get("client_id") in eval_clients:
                continue
            txt = clean_for_training(r.get("sentence", ""))
            if not is_valid_pashto(txt):
                continue
            target_map[fname] = ("train", txt)
            train_seen.add(fname)

    counts = {k: sum(1 for v in target_map.values() if v[0] == k) for k in ("train", "dev", "test")}
    print(f"  disjoint CV22 targets: {counts}", flush=True)

    tar_files = [
        "audio/ps/train/ps_train_0.tar",
        "audio/ps/dev/ps_dev_0.tar",
        "audio/ps/test/ps_test_0.tar",
        "audio/ps/other/ps_other_0.tar",
        "audio/ps/other/ps_other_1.tar",
    ]
    out: dict[str, list[dict]] = {"train": [], "dev": [], "test": []}
    seen_done: set[str] = set()

    with ProcessPoolExecutor(max_workers=16) as pool:
        for tf_rel in tar_files:
            tar_path = Path(hf_hub_download(repo, tf_rel, repo_type="dataset"))
            print(f"  extracting & decoding {tf_rel}...", flush=True)
            tasks = []
            task_splits = []
            with tarfile.open(tar_path, "r") as tf:
                for member in tf:
                    if not member.isfile():
                        continue
                    fname = Path(member.name).name
                    if fname in seen_done or fname not in target_map:
                        continue
                    split_name, txt = target_map[fname]
                    seen_done.add(fname)
                    fobj = tf.extractfile(member)
                    if fobj is None:
                        continue
                    raw = fobj.read()
                    stem = Path(fname).stem
                    cid = f"cv22_{split_name}_{stem}"
                    out_path = str(AUDIO_DIR / "cv22" / split_name / f"{stem}.flac")
                    tasks.append((raw, out_path, cid, txt))
                    task_splits.append(split_name)
                    if len(tasks) >= 2000:
                        for sp, res in zip(task_splits, pool.map(_cv_worker, tasks, chunksize=32)):
                            if res is not None:
                                out[sp].append(res)
                        tasks.clear()
                        task_splits.clear()
            if tasks:
                for sp, res in zip(task_splits, pool.map(_cv_worker, tasks, chunksize=32)):
                    if res is not None:
                        out[sp].append(res)

    for sp in ("train", "dev", "test"):
        print(f"  cv22/{sp}: {len(out[sp])} kept ({sum(r['duration'] for r in out[sp])/3600:.2f}h)", flush=True)
    return out["train"], out["dev"], out["test"]


def run_cmd(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    fleurs_train, fleurs_val, fleurs_test = prepare_fleurs()
    omni_train, omni_dev, omni_tests = prepare_omnilingual()
    cv_train, cv_dev, cv_test = prepare_cv22()

    print("\n=== Writing manifests ===", flush=True)
    write_jsonl(MANIFEST_DIR / "fleurs_train.jsonl", fleurs_train)
    write_jsonl(MANIFEST_DIR / "omni_train.jsonl", omni_train)
    write_jsonl(MANIFEST_DIR / "cv22_train.jsonl", cv_train)

    # Multi-dialect validation set (all omni dev + all fleurs val + 1000 cv22 dev)
    valid_rows = omni_dev + fleurs_val + cv_dev[:1000]
    write_jsonl(MANIFEST_DIR / "valid.jsonl", valid_rows)

    # 5 held-out benchmarks
    write_jsonl(MANIFEST_DIR / "test_fleurs.jsonl", fleurs_test)
    write_jsonl(MANIFEST_DIR / "test_cv22.jsonl", cv_test)
    for dialect, rows in omni_tests.items():
        write_jsonl(MANIFEST_DIR / f"test_omni_{dialect}.jsonl", rows)

    # Build Lhotse cuts
    print("\n=== Building Lhotse CutSets ===", flush=True)
    CUTS_DIR.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    prep_cuts = str(ROOT / "upstream/tinyasr/train/prepare_cuts.py")
    for name in ("cv22_train", "omni_train", "fleurs_train", "valid"):
        out_cut = CUTS_DIR / f"{name}.jsonl.gz"
        if out_cut.exists():
            out_cut.unlink()
        run_cmd([py, prep_cuts, "--input", str(MANIFEST_DIR / f"{name}.jsonl"), "--lang", "ps", "--out-cuts", str(out_cut)])

    # Weighted domain mixture (giving real field recordings strong weight alongside Common Voice)
    mix = {
        str((CUTS_DIR / "cv22_train.jsonl.gz").resolve()): 0.50,
        str((CUTS_DIR / "omni_train.jsonl.gz").resolve()): 0.38,
        str((CUTS_DIR / "fleurs_train.jsonl.gz").resolve()): 0.12,
    }
    mix_path = CUTS_DIR / "mix.json"
    mix_path.write_text(json.dumps(mix, indent=2) + "\n", encoding="utf-8")
    print(f"  wrote {mix_path}", flush=True)

    # Train Pashto SentencePiece tokenizer on training-only transcripts
    print("\n=== Training Pashto SentencePiece tokenizer (size=1024) ===", flush=True)
    train_txt = DATA / "train_text_ps.txt"
    with train_txt.open("w", encoding="utf-8") as f:
        for r in cv_train + omni_train + fleurs_train:
            f.write(r["text"] + "\n")
    tok_ps = TOK_DIR / "ps"
    if not (tok_ps / "tokenizer.model").exists():
        run_cmd([
            py, str(ROOT / "upstream/tinyasr/train/train_tokenizer.py"),
            "--text", str(train_txt), "--output-dir", str(tok_ps), "--size", "1024",
        ])
    print("\nALL PASHTO DATA & TOKENIZER READY!", flush=True)


if __name__ == "__main__":
    main()
