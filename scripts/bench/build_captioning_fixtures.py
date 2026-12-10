#!/usr/bin/env python3
"""Generate 3 CC0 publication-style scientific figures and samples/captioning.jsonl.

The 4th image (cap03_lake_ontario_whiting.jpg) is a Public Domain NASA ISS
photograph downloaded from Wikimedia Commons.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "public" / "examples" / "captioning"
SAMPLES_PATH = REPO_ROOT / "samples" / "captioning.jsonl"


def build_cap01_battery_chart(out_path: Path) -> None:
    rng = np.random.default_rng(42)
    cycles = np.linspace(0, 2400, 49)

    # Regime A: Preconditioned + 70% hold (slow, steady fade)
    y_opt = 100.0 - 0.0062 * cycles - 0.0000004 * (cycles ** 2)
    ci_opt = 0.7 + 0.0007 * cycles

    # Regime B: Warm overnight 92% SoC (faster calendar fade, no knee)
    y_high_soc = 100.0 - 0.0095 * cycles - 0.0000010 * (cycles ** 2)
    ci_high_soc = 0.9 + 0.0009 * cycles

    # Regime C: Unpreconditioned winter regen (sharp plating knee at 1400 cycles)
    knee = np.maximum(0.0, cycles - 1400.0)
    y_winter = 100.0 - 0.0078 * cycles - 0.0175 * knee - 0.0000045 * (knee ** 2)
    ci_winter = 0.9 + 0.0010 * cycles + 0.0018 * knee

    # Subtle realistic measurement jitter
    y_opt = y_opt + rng.normal(0, 0.18, size=len(cycles))
    y_high_soc = y_high_soc + rng.normal(0, 0.22, size=len(cycles))
    y_winter = y_winter + rng.normal(0, 0.25, size=len(cycles))
    y_opt[0] = y_high_soc[0] = y_winter[0] = 100.0

    fig, ax = plt.subplots(figsize=(8.6, 5.0), dpi=140)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.fill_between(cycles, y_opt - ci_opt, y_opt + ci_opt, color="#166534", alpha=0.14)
    ax.plot(cycles, y_opt, color="#166534", linewidth=2.2, marker="o", markersize=3.5, markevery=6,
            label="Preconditioned + 70% overnight SoC (n=42)")

    ax.fill_between(cycles, y_high_soc - ci_high_soc, y_high_soc + ci_high_soc, color="#007894", alpha=0.14)
    ax.plot(cycles, y_high_soc, color="#007894", linewidth=2.2, marker="s", markersize=3.5, markevery=6,
            label="No preconditioning, >92% overnight SoC (n=39)")

    ax.fill_between(cycles, y_winter - ci_winter, y_winter + ci_winter, color="#c2410c", alpha=0.15)
    ax.plot(cycles, y_winter, color="#c2410c", linewidth=2.4, marker="^", markersize=4.2, markevery=6,
            label="Sub-zero regen braking, pack <5 °C (n=37)")

    ax.axhline(80.0, color="#525252", linestyle="--", linewidth=1.3)
    ax.text(60, 80.7, "80% End-of-Life threshold", fontsize=9.5, color="#404040", fontweight="bold")

    ax.axvline(1400, color="#c2410c", linestyle=":", linewidth=1.2, alpha=0.8)
    ax.annotate(
        "Plating knee (~1,400 cycles)",
        xy=(1400, 88.8),
        xytext=(1490, 93.2),
        fontsize=9.5,
        color="#9a3412",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#9a3412", lw=1.2),
    )

    ax.set_title("Cold-Climate Electric Bus Pack Capacity Retention by Charging Regime",
                 fontsize=12.5, fontweight="bold", color="#141414", pad=12, loc="left")
    ax.set_xlabel("Equivalent Full Cycles (EFC)", fontsize=10.5, color="#262626")
    ax.set_ylabel("Pack Capacity Retention (% of nominal)", fontsize=10.5, color="#262626")
    ax.set_xlim(0, 2400)
    ax.set_ylim(62, 103)
    ax.set_xticks(np.arange(0, 2401, 400))
    ax.grid(True, linestyle="-", linewidth=0.5, color="#e5e5e5")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#d4d4d4", fontsize=9)

    fig.text(0.01, 0.01, "Shaded bands show 95% confidence intervals across 118 articulated transit buses (synthetic CC0 test figure).",
             fontsize=8.2, color="#636363")
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def build_cap02_hpc_pipeline(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.6, 4.8), dpi=140)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 54)
    ax.axis("off")

    ax.text(2.0, 50.5, "Air-Gapped Alliance HPC Batch Inference Architecture",
            fontsize=13, fontweight="bold", color="#141414")
    ax.text(2.0, 47.4, "Prefetch model weights on login nodes; run offline Slurm arrays with incremental checkpointing.",
            fontsize=9.2, color="#525252")

    # Zone 1: Login node (Internet enabled)
    login_zone = FancyBboxPatch((2.0, 6.0), 25.5, 38.0, boxstyle="round,pad=0.6,rounding_size=1.2",
                                facecolor="#f0f9ff", edgecolor="#007894", linewidth=1.4)
    ax.add_patch(login_zone)
    ax.text(3.5, 41.2, "LOGIN NODE", fontsize=9.5, fontweight="bold", color="#007894")
    ax.text(3.5, 38.6, "Internet access enabled", fontsize=8.3, color="#0369a1")

    # Zone 2: Compute node (Air-gapped)
    comp_zone = FancyBboxPatch((32.0, 6.0), 66.0, 38.0, boxstyle="round,pad=0.6,rounding_size=1.2",
                               facecolor="#fafafa", edgecolor="#c2410c", linewidth=1.6, linestyle="--")
    ax.add_patch(comp_zone)
    ax.text(33.8, 41.2, "COMPUTE NODE (AIR-GAPPED — NO INTERNET)", fontsize=9.5, fontweight="bold", color="#c2410c")
    ax.text(33.8, 38.6, "HF_HUB_OFFLINE=1  ·  Read-only /home & /project", fontsize=8.3, color="#737373")

    def draw_box(x, y, w, h, title, subtitle, edge="#1e3765", bg="white", title_color="#141414"):
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.0",
                             facecolor=bg, edgecolor=edge, linewidth=1.3)
        ax.add_patch(box)
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center",
                fontsize=9.2, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center",
                fontsize=7.9, color="#525252", parse_math=False)

    # Boxes inside Login Node
    draw_box(4.2, 24.5, 21.0, 10.5, "1. Prefetch Weights", "HF_HUB_DISABLE_XET=1\nhf download -> $SCRATCH/hf", edge="#007894")
    draw_box(4.2, 9.5, 21.0, 10.5, "2. Build Offline Venv", "StdEnv/2023 + CUDA\npip --no-index wheelhouse", edge="#007894")

    # Boxes inside Compute Node
    draw_box(35.0, 24.5, 19.5, 10.5, "3. Load Local Cache", "$SCRATCH/hf + $SLURM_TMPDIR\nCompiler caches off /home", edge="#1e3765")
    draw_box(58.5, 24.5, 19.0, 10.5, "4. Slurm GPU Array", "H100 80 GB or MIG slice\nvLLM / pooling batching", edge="#166534", title_color="#166534")
    draw_box(81.0, 24.5, 14.5, 10.5, "5. Checkpoint", "Append JSONL\nConfig-hash guard", edge="#7e22ce", title_color="#7e22ce")

    # Bottom feedback/monitoring bar inside Compute Node
    draw_box(35.0, 9.5, 60.5, 9.5, "6. Post-Run Verification & Resume Safety",
             "seff (actual GPU/RAM/walltime)  ·  Re-run interrupted shards safely without duplicating completed IDs",
             edge="#636363", bg="#f5f5f5")

    def arrow(x1, y1, x2, y2, color="#404040"):
        a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13,
                            linewidth=1.4, color=color)
        ax.add_patch(a)

    arrow(25.6, 29.8, 34.5, 29.8, "#1e3765")
    arrow(25.6, 14.8, 34.5, 26.8, "#007894")
    arrow(54.9, 29.8, 58.0, 29.8, "#166534")
    arrow(77.9, 29.8, 80.5, 29.8, "#7e22ce")
    arrow(88.2, 24.0, 88.2, 19.5, "#636363")
    arrow(68.0, 19.5, 68.0, 24.0, "#636363")

    ax.text(2.0, 1.8, "CC0-1.0 test diagram (Carte Model Guide).", fontsize=8.0, color="#737373")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def build_cap04_clinical_panels(out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.4), dpi=140, gridspec_kw={"width_ratios": [1.05, 1.15]})
    fig.patch.set_facecolor("white")

    # Panel A: Normalized PHI Redaction Confusion Matrix
    labels = ["Patient\nName", "Clinician\nName", "Clinic\nAddress", "Clinical\nEponym"]
    cm = np.array([
        [0.99, 0.01, 0.00, 0.00],
        [0.01, 0.92, 0.05, 0.02],
        [0.00, 0.04, 0.94, 0.02],
        [0.00, 0.01, 0.00, 0.99],
    ])
    im = ax1.imshow(cm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax1.set_xticks(range(4))
    ax1.set_yticks(range(4))
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_yticklabels(labels, fontsize=8.5)
    ax1.set_xlabel("Predicted Category", fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("True Category", fontsize=9.5, fontweight="bold")
    ax1.set_title("A. External Site Confusion (Unadapted)", fontsize=10.5, fontweight="bold", loc="left", pad=8)
    for i in range(4):
        for j in range(4):
            val = cm[i, j]
            color = "white" if val > 0.55 else "#141414"
            ax1.text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontsize=9, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=8)

    # Panel B: Recall before vs after 42 regex header rules
    sites = ["Academic A\n(In-Domain)", "Academic B\n(In-Domain)", "Community Net\n(External)"]
    baseline = [0.988, 0.984, 0.924]
    adapted = [0.989, 0.985, 0.983]
    x = np.arange(len(sites))
    w = 0.34

    b1 = ax2.bar(x - w / 2, baseline, w, label="Baseline hybrid model", color="#636363")
    b2 = ax2.bar(x + w / 2, adapted, w, label="+42 hospital header regex rules", color="#1e3765")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.003, f"{h:.3f}",
                     ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#262626")

    ax2.set_ylim(0.88, 1.015)
    ax2.set_xticks(x)
    ax2.set_xticklabels(sites, fontsize=8.8)
    ax2.set_ylabel("Token-Level PHI Recall", fontsize=9.5, fontweight="bold")
    ax2.set_title("B. Recall Recovery Across Sites (n=3,250)", fontsize=10.5, fontweight="bold", loc="left", pad=8)
    ax2.grid(axis="y", linestyle="-", linewidth=0.5, color="#e5e5e5")
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#d4d4d4", fontsize=8.5)

    fig.text(0.01, 0.01, "Synthetic multi-panel evaluation figure (CC0-1.0 test fixture for Carte Model Guide).",
             fontsize=8.0, color="#636363")
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    build_cap01_battery_chart(OUT_DIR / "cap01_battery_chart.png")
    build_cap02_hpc_pipeline(OUT_DIR / "cap02_hpc_pipeline.png")
    build_cap04_clinical_panels(OUT_DIR / "cap04_clinical_panels.png")

    items = [
        {
            "id": "cap01",
            "title": "Cold-climate electric bus battery capacity retention chart",
            "category": "Scientific line chart",
            "image_path": "public/examples/captioning/cap01_battery_chart.png",
            "public_url": "/examples/captioning/cap01_battery_chart.png",
            "source_url": "https://github.com/carte-uoft/carte-model-guide/blob/main/public/examples/captioning/cap01_battery_chart.png",
            "licence": "CC0-1.0",
        },
        {
            "id": "cap02",
            "title": "Air-gapped Alliance HPC batch inference architecture",
            "category": "Technical diagram",
            "image_path": "public/examples/captioning/cap02_hpc_pipeline.png",
            "public_url": "/examples/captioning/cap02_hpc_pipeline.png",
            "source_url": "https://github.com/carte-uoft/carte-model-guide/blob/main/public/examples/captioning/cap02_hpc_pipeline.png",
            "licence": "CC0-1.0",
        },
        {
            "id": "cap03",
            "title": "Lake Ontario calcium carbonate whiting event from ISS (NASA)",
            "category": "Earth observation photo",
            "image_path": "public/examples/captioning/cap03_lake_ontario_whiting.jpg",
            "public_url": "/examples/captioning/cap03_lake_ontario_whiting.jpg",
            "source_url": "https://commons.wikimedia.org/wiki/File:Lake_Ontario_Whiting_NASA_Satellite_Image.jpg",
            "licence": "Public domain (NASA)",
        },
        {
            "id": "cap04",
            "title": "Multi-panel pathology de-identification confusion matrix and site recall",
            "category": "Multi-panel heatmap & bar figure",
            "image_path": "public/examples/captioning/cap04_clinical_panels.png",
            "public_url": "/examples/captioning/cap04_clinical_panels.png",
            "source_url": "https://github.com/carte-uoft/carte-model-guide/blob/main/public/examples/captioning/cap04_clinical_panels.png",
            "licence": "CC0-1.0",
        },
    ]

    with SAMPLES_PATH.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Wrote {len(items)} captioning fixtures to {SAMPLES_PATH}")


if __name__ == "__main__":
    main()
