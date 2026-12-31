#!/usr/bin/env python3
"""Generate clean, high-DPI comparison charts for README.md and docs/benchmarks.md."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs/charts"
OUT.mkdir(parents=True, exist_ok=True)

v1 = json.loads((ROOT / "results/ps_tinyasr_v1_eval.json").read_text())
v2 = json.loads((ROOT / "results/ps_tinyasr_v2_eval.json").read_text())

baselines = {}
for p in sorted((ROOT / "results/baselines").glob("*.json")):
    d = json.loads(p.read_text())
    baselines[d["slug"]] = d


def bench_map(d: dict) -> dict[str, float]:
    return {b["name"]: b["norm_wer"] for b in d["benchmarks"]}


MODELS = [
    ("TinyASR Pashto v2", v2["size_mib"], v2["public6_macro_avg"]["speed_x"], v2["public6_macro_avg"]["norm_wer"], v2["public6_macro_avg"]["norm_cer"], True, "ours"),
    ("TinyASR Pashto v1", v1["size_mib"], v1["public6_macro_avg"]["speed_x"], v1["public6_macro_avg"]["norm_wer"], v1["public6_macro_avg"]["norm_cer"], False, "ours_v1"),
    ("whisper-v1-pashto-turbo", baselines["whisper_turbo_ps"]["fp16_mib"], baselines["whisper_turbo_ps"]["cpu_speed_x"], baselines["whisper_turbo_ps"]["public6_macro_avg"]["norm_wer"], baselines["whisper_turbo_ps"]["public6_macro_avg"]["norm_cer"], False, "whisper_ft"),
    ("Meta OmniASR CTC 1B", baselines["omniasr_ctc_1b"]["fp16_mib"], baselines["omniasr_ctc_1b"]["cpu_speed_x"], baselines["omniasr_ctc_1b"]["public6_macro_avg"]["norm_wer"], baselines["omniasr_ctc_1b"]["public6_macro_avg"]["norm_cer"], False, "ctc"),
    ("whisper-small-pashto", baselines["whisper_small_ps"]["fp16_mib"], baselines["whisper_small_ps"]["cpu_speed_x"], baselines["whisper_small_ps"]["public6_macro_avg"]["norm_wer"], baselines["whisper_small_ps"]["public6_macro_avg"]["norm_cer"], False, "whisper_ft"),
    ("Pashto Ghag", baselines["pashto_ghag"]["fp16_mib"], baselines["pashto_ghag"]["cpu_speed_x"], baselines["pashto_ghag"]["public6_macro_avg"]["norm_wer"], baselines["pashto_ghag"]["public6_macro_avg"]["norm_cer"], False, "whisper_ft"),
    ("Katib-ASR", baselines["katib_asr"]["fp16_mib"], baselines["katib_asr"]["cpu_speed_x"], baselines["katib_asr"]["public6_macro_avg"]["norm_wer"], baselines["katib_asr"]["public6_macro_avg"]["norm_cer"], False, "whisper_ft"),
    ("Meta OmniASR CTC 300M", baselines["omniasr_ctc_300m"]["fp16_mib"], baselines["omniasr_ctc_300m"]["cpu_speed_x"], baselines["omniasr_ctc_300m"]["public6_macro_avg"]["norm_wer"], baselines["omniasr_ctc_300m"]["public6_macro_avg"]["norm_cer"], False, "ctc"),
    ("wav2vec2-xls-r-300m", baselines["xlsr_300m_ps"]["fp16_mib"], baselines["xlsr_300m_ps"]["cpu_speed_x"], baselines["xlsr_300m_ps"]["public6_macro_avg"]["norm_wer"], baselines["xlsr_300m_ps"]["public6_macro_avg"]["norm_cer"], False, "ctc"),
    ("Whisper Large v3 (stock)", baselines["whisper_large_v3"]["fp16_mib"], baselines["whisper_large_v3"]["cpu_speed_x"], baselines["whisper_large_v3"]["public6_macro_avg"]["norm_wer"], baselines["whisper_large_v3"]["public6_macro_avg"]["norm_cer"], False, "stock"),
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.edgecolor": "#D0D7DE",
    "axes.linewidth": 0.9,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
})

COLORS = {
    "ours": "#0F766E",
    "ours_v1": "#5EEAD4",
    "whisper_ft": "#2563EB",
    "ctc": "#D97706",
    "stock": "#94A3B8",
}

handles = [
    plt.Line2D([0], [0], marker="*", color="w", label="TinyASR Pashto v2 (ours, INT4 streaming)", markerfacecolor=COLORS["ours"], markeredgecolor="#042F2E", markersize=13),
    plt.Line2D([0], [0], marker="o", color="w", label="Pashto Whisper fine-tunes (non-streaming)", markerfacecolor=COLORS["whisper_ft"], markersize=8),
    plt.Line2D([0], [0], marker="o", color="w", label="CTC models (Meta OmniASR / XLS-R)", markerfacecolor=COLORS["ctc"], markersize=8),
    plt.Line2D([0], [0], marker="o", color="w", label="Stock Whisper zero-shot", markerfacecolor=COLORS["stock"], markersize=8),
]


def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, which="major", linestyle="--", linewidth=0.6, color="#E2E8F0", zorder=0)
    ax.set_axisbelow(True)


# ---------------------------------------------------------
# Chart 1: Model Size (MiB, log) vs 6-Bench Norm WER (%)
# ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(9.6, 5.6), dpi=220)
style_ax(ax)

offsets_size = {
    "TinyASR Pashto v2": (14, -18),
    "TinyASR Pashto v1": (14, 10),
    "whisper-v1-pashto-turbo": (-12, -16),
    "Meta OmniASR CTC 1B": (12, -10),
    "whisper-small-pashto": (-12, -12),
    "Pashto Ghag": (-12, 8),
    "Katib-ASR": (12, 6),
    "Meta OmniASR CTC 300M": (12, 6),
    "wav2vec2-xls-r-300m": (12, 0),
    "Whisper Large v3 (stock)": (-12, 0),
}

for label, sz, spd, wer, cer, is_ours, cat in MODELS:
    size_pt = 210 if is_ours else 95
    edge = "#042F2E" if is_ours else "#FFFFFF"
    lw = 1.8 if is_ours else 1.0
    marker = "*" if is_ours else "o"
    ax.scatter(sz, wer, s=size_pt * (1.8 if is_ours else 1.0), color=COLORS[cat], edgecolor=edge, linewidth=lw, marker=marker, zorder=5 if is_ours else 3)
    dx, dy = offsets_size[label]
    ha = "right" if dx < 0 else "left"
    fw = "bold" if is_ours else "normal"
    fc = "#0F766E" if is_ours else "#334155"
    txt = f"TinyASR Pashto v2 (ours)\n34 MiB · {wer:.1f}% WER · streaming" if is_ours else f"{label} ({wer:.1f}%)"
    ax.annotate(txt, (sz, wer), xytext=(dx, dy), textcoords="offset points", fontsize=9.2 if is_ours else 8.6, fontweight=fw, color=fc, ha=ha, va="center")

wt_wer = baselines["whisper_tiny"]["public6_macro_avg"]["norm_wer"]
ax.text(
    0.02, 0.65,
    f"Off-chart: stock Whisper Tiny (~75 MiB fp16)\nscores {wt_wer:.0f}% WER on Pashto.",
    transform=ax.transAxes, fontsize=8.4, color="#64748B", va="top", ha="left",
    bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#E2E8F0"),
)

ax.set_xscale("log")
ax.set_xlim(22, 9500)
ax.set_ylim(8, 86)
ax.set_xticks([34, 100, 300, 1024, 3072])
ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{int(x):,} MiB" if x < 1024 else f"{x/1024:.0f} GiB"))
ax.set_xlabel("Model footprint (compressed INT4 for TinyASR, FP16 weights for others — log scale)", fontsize=10, labelpad=8)
ax.set_ylabel("Word Error Rate (%, lower is better)", fontsize=10, labelpad=8)
ax.set_title("Pashto ASR: Accuracy vs Model Size (6 held-out benchmarks, 6,725 clips)", fontsize=12.5, fontweight="bold", pad=12, color="#0F172A")
ax.legend(handles=handles, loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.5)
fig.tight_layout()
fig.savefig(OUT / "size_vs_wer.png", dpi=220)
plt.close(fig)

# ---------------------------------------------------------
# Chart 2: 4-Thread CPU Speed (x RT, log) vs 6-Bench Norm WER (%)
# ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(9.6, 5.6), dpi=220)
style_ax(ax)

offsets_spd = {
    "TinyASR Pashto v2": (-14, -18),
    "TinyASR Pashto v1": (-14, 14),
    "whisper-v1-pashto-turbo": (10, -10),
    "Meta OmniASR CTC 1B": (10, -8),
    "whisper-small-pashto": (10, 8),
    "Pashto Ghag": (10, -10),
    "Katib-ASR": (8, 28),
    "Meta OmniASR CTC 300M": (10, 2),
    "wav2vec2-xls-r-300m": (10, 0),
    "Whisper Large v3 (stock)": (10, 0),
}

ax.axvline(1.0, color="#CBD5E1", linestyle=":", linewidth=1.3, zorder=1)
ax.text(1.05, 68, "1× real-time\n(live speed)", fontsize=8.2, color="#64748B", va="top")

for label, sz, spd, wer, cer, is_ours, cat in MODELS:
    size_pt = 210 if is_ours else 95
    edge = "#042F2E" if is_ours else "#FFFFFF"
    lw = 1.8 if is_ours else 1.0
    marker = "*" if is_ours else "o"
    ax.scatter(spd, wer, s=size_pt * (1.8 if is_ours else 1.0), color=COLORS[cat], edgecolor=edge, linewidth=lw, marker=marker, zorder=5 if is_ours else 3)
    dx, dy = offsets_spd[label]
    ha = "right" if dx < 0 else "left"
    fw = "bold" if is_ours else "normal"
    fc = "#0F766E" if is_ours else "#334155"
    txt = f"TinyASR Pashto v2 (ours)\n{spd:.1f}× realtime · {wer:.1f}% WER" if is_ours else (f"Pashto Ghag\n({spd:.1f}×, {wer:.1f}%)" if label == "Pashto Ghag" else f"{label} ({spd:.1f}×, {wer:.1f}%)")
    arrow = dict(arrowstyle="-", color="#CBD5E1", lw=0.8) if label == "Katib-ASR" else None
    ax.annotate(txt, (spd, wer), xytext=(dx, dy), textcoords="offset points", fontsize=9.2 if is_ours else 8.4, fontweight=fw, color=fc, ha=ha, va="center", arrowprops=arrow)

wt_spd = baselines["whisper_tiny"]["cpu_speed_x"]
ax.text(
    0.58, 0.72,
    f"Off-chart: stock Whisper Tiny runs at\n{wt_spd:.1f}× realtime on CPU with {wt_wer:.0f}% WER.",
    transform=ax.transAxes, fontsize=8.4, color="#64748B", va="top", ha="left",
    bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#E2E8F0"),
)

ax.set_xscale("log")
ax.set_xlim(0.45, 95)
ax.set_ylim(8, 86)
ax.set_xticks([0.5, 1, 2, 5, 10, 25, 50, 75])
ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:g}×"))
ax.set_xlabel("Measured 4-thread CPU speed (× real-time, higher is faster — log scale)", fontsize=10, labelpad=8)
ax.set_ylabel("Word Error Rate (%, lower is better)", fontsize=10, labelpad=8)
ax.set_title("Pashto ASR: Accuracy vs CPU Speed (same machine, 4 CPU threads, no GPU)", fontsize=12.5, fontweight="bold", pad=12, color="#0F172A")
ax.legend(handles=handles, loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.5)
fig.tight_layout()
fig.savefig(OUT / "speed_vs_wer.png", dpi=220)
plt.close(fig)

# ---------------------------------------------------------
# Chart 3: Per-Benchmark WER across all 6 Pashto test sets
# ---------------------------------------------------------
bench_keys = [
    ("test_omni_pst", "Central\n(Omni pst)"),
    ("test_omni_pbu", "Northern\n(Omni pbu)"),
    ("test_omni_pbt", "Southern\n(Omni pbt)"),
    ("test_cv26", "CV26\n(2,000 clips)"),
    ("test_cv22_clean", "CV22 clean\n(3,576 clips)"),
    ("test_fleurs", "FLEURS\n(495 clips)"),
]

bar_models = [
    ("TinyASR v2 (34 MiB)", bench_map(v2), "#0F766E"),
    ("whisper-v1-pashto-turbo (1.5 GiB)", bench_map(baselines["whisper_turbo_ps"]), "#2563EB"),
    ("Meta OmniASR 1B (1.9 GiB)", bench_map(baselines["omniasr_ctc_1b"]), "#D97706"),
    ("whisper-small-pashto (461 MiB)", bench_map(baselines["whisper_small_ps"]), "#60A5FA"),
    ("Katib-ASR 1.55B (3.0 GiB)", bench_map(baselines["katib_asr"]), "#94A3B8"),
]

fig, ax = plt.subplots(figsize=(10.2, 5.2), dpi=220)
style_ax(ax)

x = np.arange(len(bench_keys))
w = 0.16
offsets = (np.arange(len(bar_models)) - (len(bar_models) - 1) / 2.0) * w

for idx, (name, bmap, col) in enumerate(bar_models):
    vals = [bmap[k] for k, _ in bench_keys]
    bars = ax.bar(x + offsets[idx], vals, width=w * 0.92, label=name, color=col, edgecolor="#FFFFFF", linewidth=0.5, zorder=3)
    if idx == 0:
        for b, val in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.7, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0F766E")

ax.set_xticks(x)
ax.set_xticklabels([lbl for _, lbl in bench_keys], fontsize=9.5)
ax.set_ylim(0, 45)
ax.set_ylabel("Normalized Word Error Rate (%, lower is better)", fontsize=10)
ax.set_title("Pashto ASR Accuracy by Dialect and Domain (exact same 6 test sets & scorer)", fontsize=12.5, fontweight="bold", pad=12, color="#0F172A")
ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.6)
fig.tight_layout()
fig.savefig(OUT / "by_dialect_wer.png", dpi=220)
plt.close(fig)

print("Regenerated 3 clean charts!")
