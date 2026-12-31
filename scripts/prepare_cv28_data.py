#!/usr/bin/env python3
"""Stream-filter official Mozilla Data Collective CC0 Common Voice 28.0 Pashto into speaker-disjoint,
speaker-balanced 16 kHz mono FLAC cuts + official test_cv28.jsonl + duration-balanced mix_v5.json."""
from __future__ import annotations

import concurrent.futures
import csv
import gzip
import io
import json
import os
import random
import subprocess
import sys
import tarfile
import time
from collections import Counter
from pathlib import Path

import av
import numpy as np
import soundfile as sf
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "upstream/tinyasr/train/support"))
from normalize_pashto import clean_for_training, is_valid_pashto, normalize_for_eval


def decode_mp3_bytes_to_flac(args: tuple[bytes, str]) -> tuple[str, float] | None:
    raw_bytes, out_path = args
    try:
        chunks = []
        with av.open(io.BytesIO(raw_bytes)) as container:
            resampler = av.audio.resampler.AudioResampler(format="flt", layout="mono", rate=16000)
            for frame in container.decode(audio=0):
                for out in resampler.resample(frame):
                    chunks.append(out.to_ndarray().reshape(-1))
            for out in resampler.resample(None):
                chunks.append(out.to_ndarray().reshape(-1))
        if not chunks:
            return None
        pcm = np.concatenate(chunks)
        dur = len(pcm) / 16000.0
        if not (0.8 <= dur <= 30.0):
            return None
        sf.write(out_path, pcm, 16000, subtype="PCM_16", format="FLAC")
        return out_path, dur
    except Exception:
        return None


def make_cut(uid: str, audio_path: Path, dur: float, text: str) -> dict:
    return {
        "id": uid,
        "start": 0.0,
        "duration": round(dur, 4),
        "channel": 0,
        "supervisions": [
            {
                "id": uid,
                "recording_id": uid,
                "start": 0.0,
                "duration": round(dur, 4),
                "channel": 0,
                "text": text,
                "language": "ps",
            }
        ],
        "recording": {
            "id": uid,
            "sources": [{"type": "file", "channels": [0], "source": str(audio_path.resolve())}],
            "sampling_rate": 16000,
            "num_samples": int(round(dur * 16000)),
            "duration": round(dur, 4),
            "channel_ids": [0],
        },
        "type": "MonoCut",
    }


def load_cv22_eval_blocklist() -> tuple[set[str], set[str]]:
    eval_speakers: set[str] = set()
    eval_stems: set[str] = set()
    for split_name in ("dev", "test"):
        fp = hf_hub_download("fsicoli/common_voice_22_0", f"transcript/ps/{split_name}.tsv", repo_type="dataset")
        with open(fp, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                eval_speakers.add(row["client_id"])
                eval_stems.add(Path(row["path"]).stem)
    return eval_speakers, eval_stems


def load_blocked_eval_texts_and_stems() -> tuple[set[str], set[str]]:
    texts: set[str] = set()
    stems: set[str] = set()
    for mp in sorted((ROOT / "data/manifests").glob("test_*.jsonl")):
        for line in mp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            nt = normalize_for_eval(r.get("text", ""), strict=False)
            if nt:
                texts.add(nt)
            cid = r.get("id", "")
            if "common_voice_ps_" in cid:
                stems.add(cid[cid.index("common_voice_ps_"):])
    for vp in [ROOT / "data/cuts/valid.jsonl.gz", ROOT / "data/cuts/clean_valid.jsonl.gz"]:
        if vp.exists():
            with gzip.open(vp, "rt", encoding="utf-8") as f:
                for line in f:
                    c = json.loads(line)
                    for s in c.get("supervisions", []):
                        nt = normalize_for_eval(s.get("text", ""), strict=False)
                        if nt:
                            texts.add(nt)
    return texts, stems


def open_tar_stream(tar_path: Path):
    """Stream tarfile using pigz if available for multi-core gzip decompression."""
    if subprocess.run(["which", "pigz"], capture_output=True).returncode == 0:
        proc = subprocess.Popen(["pigz", "-dc", str(tar_path)], stdout=subprocess.PIPE)
        return proc, tarfile.open(fileobj=proc.stdout, mode="r|")
    return None, tarfile.open(str(tar_path), mode="r|gz")


def main() -> None:
    t0 = time.time()
    raw_dir = ROOT / "data/raw/cv28"
    tar_files = sorted(raw_dir.glob("*.tar.gz"))
    if not tar_files:
        raise FileNotFoundError(f"No .tar.gz found in {raw_dir}")
    tar_path = tar_files[0]
    tsv_dir = raw_dir / "tsvs"
    tsv_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Extract only *.tsv files (check if already extracted)
    if not (tsv_dir / "validated.tsv").exists():
        print(f"Step 1: Extracting *.tsv metadata from {tar_path.name}...", flush=True)
        proc, tf = open_tar_stream(tar_path)
        for m in tf:
            if m.isfile() and m.name.endswith(".tsv"):
                out_f = tsv_dir / Path(m.name).name
                fobj = tf.extractfile(m)
                if fobj is not None:
                    out_f.write_bytes(fobj.read())
                    print(f"  extracted {out_f.name} ({out_f.stat().st_size/1e6:.1f} MB)", flush=True)
            # Stop early once we have all TSVs? In Common Voice tarballs, clips/ usually comes after or before TSVs.
        tf.close()
        if proc is not None:
            proc.wait()
        print(f"TSV extraction finished in {time.time()-t0:.1f}s", flush=True)

    # Setup tokenizer for <unk> check
    os.environ["V5_LANGS"] = "ps"
    os.environ["V5_TOK_DIR"] = str((ROOT / "data/tok_v2").resolve())
    os.environ["V5_TOK_SIZE"] = "1024"
    os.environ["V5_OWN_PIECES"] = "ps"
    os.environ["V5_TOK_ALIAS"] = ""
    import v5tok
    tok = v5tok.Tokenizer(str(ROOT / "data/tok_v2"))

    eval_speakers, eval_stems = load_cv22_eval_blocklist()
    blocked_texts, extra_stems = load_blocked_eval_texts_and_stems()
    eval_stems |= extra_stems

    # Load CV28 dev/test speakers, stems, and texts into blocklist
    cv28_test_rows = []
    for sp in ("dev", "test"):
        fp = tsv_dir / f"{sp}.tsv"
        if not fp.exists():
            continue
        with open(fp, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                eval_speakers.add(row["client_id"])
                stem = Path(row["path"]).stem
                eval_stems.add(stem)
                nt = normalize_for_eval(row.get("sentence", ""), strict=False)
                if nt:
                    blocked_texts.add(nt)
                if sp == "test":
                    cv28_test_rows.append(row)

    print(
        f"Blocklist ready: {len(eval_speakers)} eval speakers (CV22+CV28 dev/test), "
        f"{len(eval_stems)} eval stems, {len(blocked_texts)} blocked norm texts",
        flush=True,
    )

    # Load clip_durations.tsv if present for fast pre-filtering
    dur_map: dict[str, float] = {}
    dur_fp = tsv_dir / "clip_durations.tsv"
    if dur_fp.exists():
        with open(dur_fp, encoding="utf-8", newline="") as f:
            rd = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
            for r in rd:
                c_key = r.get("clip") or r.get("path") or ""
                ms = r.get("duration[ms]") or r.get("duration_ms") or "0"
                if c_key:
                    dur_map[Path(c_key).name] = float(ms) / 1000.0
        print(f"Loaded {len(dur_map)} clip durations from clip_durations.tsv", flush=True)

    # Step 2: Select clean, speaker-disjoint, speaker-balanced, sentence-capped clips from validated.tsv
    # Prefer official train.tsv first, then remaining validated.tsv clips
    stats = Counter()
    seen_files: set[str] = set()
    raw_cands = []  # (priority, filename, stem, client_id, cleaned, nt, dur_est)

    for prio, fn in [(0, "train.tsv"), (1, "validated.tsv")]:
        fp = tsv_dir / fn
        if not fp.exists():
            continue
        with open(fp, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                fname = Path(row["path"]).name
                if fname in seen_files:
                    continue
                seen_files.add(fname)
                stem = Path(fname).stem
                cid = row["client_id"]
                if stem in eval_stems:
                    stats["drop_eval_stem"] += 1
                    continue
                if cid in eval_speakers:
                    stats["drop_eval_speaker"] += 1
                    continue
                up = int(row.get("up_votes") or 0)
                down = int(row.get("down_votes") or 0)
                if down > 0 or up < 2:
                    stats["drop_votes"] += 1
                    continue
                dur_est = dur_map.get(fname, 4.5)
                if dur_map and not (0.8 <= dur_est <= 30.0):
                    stats["drop_dur"] += 1
                    continue
                cleaned = clean_for_training(row.get("sentence", ""))
                if not is_valid_pashto(cleaned):
                    stats["drop_invalid_pashto"] += 1
                    continue
                if dur_map and not (2.0 <= len(cleaned) / max(dur_est, 0.1) <= 30.0):
                    stats["drop_cps"] += 1
                    continue
                nt = normalize_for_eval(cleaned, strict=False)
                if nt in blocked_texts:
                    stats["drop_eval_text"] += 1
                    continue
                ids = tok.encode(cleaned, "ps")
                if not ids or 2 in ids:
                    stats["drop_unk"] += 1
                    continue
                raw_cands.append((prio, fname, stem, cid, cleaned, nt, dur_est))

    rng = random.Random(42)
    rng.shuffle(raw_cands)
    raw_cands.sort(key=lambda x: x[0])  # train.tsv first, then validated.tsv

    MAX_PER_SENT = 4
    MAX_PER_SPK = 800
    MAX_TOTAL_HOURS = 1200.0

    sent_counts: Counter[str] = Counter()
    sent_spks: dict[str, set[str]] = {}
    spk_counts: Counter[str] = Counter()
    want_train: dict[str, tuple[str, str]] = {}  # filename -> (uid, cleaned_text)
    sel_hours = 0.0

    for _, fname, stem, cid, cleaned, nt, dur_est in raw_cands:
        if sel_hours >= MAX_TOTAL_HOURS:
            stats["drop_hour_cap"] += 1
            continue
        if sent_counts[nt] >= MAX_PER_SENT:
            stats["drop_sent_cap"] += 1
            continue
        if spk_counts[cid] >= MAX_PER_SPK:
            stats["drop_spk_cap"] += 1
            continue
        spks = sent_spks.setdefault(nt, set())
        if cid in spks:
            stats["drop_same_spk_same_sent"] += 1
            continue
        spks.add(cid)
        sent_counts[nt] += 1
        spk_counts[cid] += 1
        want_train[fname] = (f"cv28_{stem}", cleaned)
        sel_hours += dur_est / 3600.0

    # Also pick 2,000 clean clips from official CV28 test.tsv for test_cv28.jsonl
    rng.shuffle(cv28_test_rows)
    want_test: dict[str, tuple[str, str]] = {}
    for row in cv28_test_rows:
        if len(want_test) >= 6000:
            break
        fname = Path(row["path"]).name
        cleaned = clean_for_training(row.get("sentence", ""))
        if not is_valid_pashto(cleaned):
            continue
        dur_est = dur_map.get(fname, 4.5)
        if dur_map and not (1.0 <= dur_est <= 30.0):
            continue
        want_test[fname] = (f"cv28_test_{Path(fname).stem}", cleaned)

    print("CV28 filter stats:", dict(stats), flush=True)
    print(
        f"Selected {len(want_train)} CV28 train clips (~{sel_hours:.1f}h, "
        f"{len(spk_counts)} unique speakers, {len(sent_counts)} unique norm sentences) "
        f"+ {len(want_test)} official CV28 test clips",
        flush=True,
    )

    # Step 3: Single streaming pass over tar.gz decoding ONLY selected MP3s directly to FLACs
    out_train_root = ROOT / "data/audio/cv28_train"
    for b in range(256):
        (out_train_root / f"{b:02x}").mkdir(parents=True, exist_ok=True)
    out_test_root = ROOT / "data/audio/cv28_test"
    out_test_root.mkdir(parents=True, exist_ok=True)

    train_cuts = []
    test_rows = []
    batch_tasks = []
    batch_meta = []  # (is_test, uid, cleaned)

    def flush_batch(pool):
        if not batch_tasks:
            return
        for res, (is_test, uid, cleaned) in zip(pool.map(decode_mp3_bytes_to_flac, batch_tasks, chunksize=16), batch_meta):
            if res is None:
                continue
            out_p, dur = res
            if is_test:
                test_rows.append({
                    "id": uid,
                    "audio": f"../audio/cv28_test/{Path(out_p).name}",
                    "text": cleaned,
                    "duration": round(dur, 3),
                })
            else:
                train_cuts.append(make_cut(uid, Path(out_p), dur, cleaned))
        batch_tasks.clear()
        batch_meta.clear()

    t_s = time.time()
    matched = 0
    TARGET_DECODED_HOURS = 550.0
    decoded_train_s = 0.0
    proc, tf = open_tar_stream(tar_path)
    with concurrent.futures.ProcessPoolExecutor(max_workers=24) as pool:
        try:
            for m in tf:
                if not m.isfile():
                    continue
                fname = Path(m.name).name
                if fname in want_train and (decoded_train_s / 3600.0) < TARGET_DECODED_HOURS:
                    uid, cleaned = want_train[fname]
                    bucket = f"{hash(fname) & 0xff:02x}"
                    out_p = out_train_root / bucket / f"{uid}.flac"
                    fobj = tf.extractfile(m)
                    if fobj is not None:
                        batch_tasks.append((fobj.read(), str(out_p)))
                        batch_meta.append((False, uid, cleaned))
                        matched += 1
                elif fname in want_test and len(test_rows) < 2000:
                    uid, cleaned = want_test[fname]
                    out_p = out_test_root / f"{uid}.flac"
                    fobj = tf.extractfile(m)
                    if fobj is not None:
                        batch_tasks.append((fobj.read(), str(out_p)))
                        batch_meta.append((True, uid, cleaned))
                        matched += 1
                if len(batch_tasks) >= 4000:
                    prev_n = len(train_cuts)
                    flush_batch(pool)
                    decoded_train_s += sum(c["duration"] for c in train_cuts[prev_n:])
                    if len(train_cuts) % 20000 < 4000:
                        print(f"  decoded {len(train_cuts)} train ({decoded_train_s/3600:.1f}h) + {len(test_rows)} test ({time.time()-t_s:.1f}s)", flush=True)
                if (decoded_train_s / 3600.0) >= TARGET_DECODED_HOURS and len(test_rows) >= 1800:
                    print(f"  Reached target {decoded_train_s/3600:.1f}h train + {len(test_rows)} test -> stopping stream cleanly!", flush=True)
                    break
        except (tarfile.ReadError, EOFError, OSError) as e:
            print(f"  Stream reached archive boundary ({e}) -> finalizing {len(train_cuts)} train + {len(test_rows)} test clips", flush=True)
        flush_batch(pool)
    tf.close()
    if proc is not None:
        proc.terminate()
        proc.wait()

    rng.shuffle(train_cuts)
    cv28_cut_path = ROOT / "data/cuts/cv28_train.jsonl.gz"
    with gzip.open(cv28_cut_path, "wt", encoding="utf-8") as f:
        for c in train_cuts:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    cv28_h = sum(c["duration"] for c in train_cuts) / 3600.0
    print(f"Saved {cv28_cut_path}: {len(train_cuts)} cuts, {cv28_h:.2f}h", flush=True)

    test_cv28_path = ROOT / "data/manifests/test_cv28.jsonl"
    test_cv28_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in test_rows) + "\n", encoding="utf-8")
    print(f"Saved {test_cv28_path}: {len(test_rows)} clips, {sum(r['duration'] for r in test_rows)/3600:.2f}h", flush=True)

    # Step 4: Build clean 100% CC0 + CC-BY-4.0 duration-balanced mix_v5.json
    sps_cut = "data/cuts/cv_spontaneous_all_train.jsonl.gz"
    if not (ROOT / sps_cut).exists():
        sps_cut = "data/cuts/cv_spontaneous_train.jsonl.gz"
    targets = {
        "data/cuts/cv28_train.jsonl.gz": 0.56,
        "data/cuts/clean_omni_train.jsonl.gz": 0.20,
        "data/cuts/clean_fleurs_train.jsonl.gz": 0.13,
        sps_cut: 0.11,
    }
    raw_weights = {}
    summary = {}
    for rel, target_share in targets.items():
        durs = []
        with gzip.open(ROOT / rel, "rt", encoding="utf-8") as f:
            for line in f:
                durs.append(json.loads(line)["duration"])
        mean_dur = sum(durs) / max(len(durs), 1)
        raw_weights[rel] = target_share / mean_dur
        summary[rel] = {"clips": len(durs), "hours": round(sum(durs) / 3600.0, 2), "mean_s": round(mean_dur, 2), "target_audio_share": target_share}
    z = sum(raw_weights.values())
    mix_v5 = {k: round(v / z, 6) for k, v in raw_weights.items()}
    (ROOT / "data/cuts/mix_v5.json").write_text(json.dumps(mix_v5, indent=2) + "\n")
    (ROOT / "data/cuts/mix_v5_stats.json").write_text(json.dumps({
        "cv28_filter_stats": dict(stats),
        "cv28_unique_speakers": len(spk_counts),
        "cv28_unique_norm_sentences": len(sent_counts),
        "sources": summary,
        "mix_v5_utterance_weights": mix_v5,
    }, indent=2) + "\n")
    print("\n=== mix_v5.json summary (100% CC0 + CC-BY-4.0, speaker-disjoint) ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print("mix_v5 utterance weights:", mix_v5, flush=True)


if __name__ == "__main__":
    main()
