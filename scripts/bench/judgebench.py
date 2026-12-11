#!/usr/bin/env python3
"""JUDGE-BENCH sample builder and agreement metrics (stdlib only).

JUDGE-BENCH (Bavaresco et al., ACL 2025; https://github.com/dmg-illc/JUDGE-BENCH) collects
English NLP evaluation datasets with human judgements. We draw a fixed sample of up to 100
items per dataset variant and score a model's answers against the human judgements:
Cohen's kappa for categorical metrics and Spearman's rho for graded/continuous ones.

Invalid answers are scored as the worst possible answer (a wrong label, or the scale
endpoint furthest from the human mean), so failing to answer never beats answering wrongly.

Build the sample from a prepared JUDGE-BENCH checkout (see scripts/README.md):

    uv run python scripts/bench/judgebench.py --src /path/to/JUDGE-BENCH
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import subprocess
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_DIR = REPO_ROOT / "results" / "benchmarks" / "judgebench"
MAX_ITEMS = 100
UPSTREAM_COMMIT = "5a0bf500325029efb5dc8adff2c1e991996f0e78"

# Variant name -> JSON path inside the JUDGE-BENCH data/ folder (mirrors upstream prompt_model_json.py).
# toxic_chat-train is excluded on purpose: only the test split is used.
VARIANTS: dict[str, str] = {
    "cola": "cola/cola.json",
    "cola-grammar": "cola-grammar/cola-grammar.json",
    "dailydialog-acceptability": "dailydialog-acceptability/data.json",
    "inferential-strategies": "inferential-strategies/inferential_strategies.json",
    "llmbar-adversarial": "llmbar/data-adversarial.json",
    "llmbar-natural": "llmbar/data-natural.json",
    "medical-safety": "medical-safety/data.json",
    "newsroom": "newsroom/newsroom.json",
    "persona_chat": "persona_chat/persona_chat_short.json",
    "qags": "qags/qags.json",
    "recipe_crowd_sourcing_data": "recipe_crowd_sourcing_data/meta_evaluation_recipes.json",
    "roscoe-cosmos": "roscoe/roscoe-cosmos-overall.json",
    "roscoe-drop": "roscoe/roscoe-drop-overall.json",
    "roscoe-esnli": "roscoe/roscoe-esnli-overall.json",
    "roscoe-gsm8k": "roscoe/roscoe-gsm8k-overall.json",
    "summeval": "summeval/summeval.json",
    "switchboard-acceptability": "switchboard-acceptability/data.json",
    "topical_chat": "topical_chat/topical_chat_short.json",
    "toxic_chat-test": "toxic_chat/toxic_chat_test.json",
    "wmt-human_en_de": "wmt-human/wmt-human_en_de.json",
    "wmt-human_zh_en": "wmt-human/wmt-human_zh_en.json",
    "wmt-23_en_de": "wmt-23/wmt-23_en_de.json",
    "wmt-23_zh_en": "wmt-23/wmt-23_zh_en.json",
    "dices_990": "dices/dices_990.json",
    "dices_350_expert": "dices/dices_350_expert.json",
    "dices_350_crowdsourced": "dices/dices_350_crowdsourced.json",
}

# CoLA-grammar asks 63 feature-tagging questions per sentence; keep a fixed random 5.
MAX_METRICS: dict[str, int] = {"cola-grammar": 5}

GRADED = ("graded", "continuous")
_NUMBER = re.compile(r"(?<![\d.])-?\d+(?:\.\d+)?(?![\d.])")


def _fmt_num(x: float) -> str:
    return f"{x:g}"


def _scale(annotation: dict[str, Any]) -> tuple[float, float]:
    lo, hi = annotation["worst"], annotation["best"]
    return (min(lo, hi), max(lo, hi))


# ---------------------------------------------------------------- prompts and parsing


def render_prompt(
    template: str,
    instance: str | dict[str, Any],
    category: str,
    labels: list[str] | None = None,
    scale: tuple[float, float] | None = None,
) -> str:
    """Fill the dataset's annotation prompt and append the answer-format instruction."""
    if isinstance(instance, str):
        prompt = template.replace("{{ instance }}", instance)
    else:
        prompt = template
        for key, value in instance.items():
            prompt = prompt.replace(
                "{{ " + key + " }}", "" if value is None else str(value)
            )
    if prompt == template:
        raise ValueError("Prompt template has no matching placeholder")

    if category == "categorical":
        options = ", ".join(labels or [])
        suffix = f" Answer with one of {options}. Do not explain your answer."
    elif category == "graded":
        lo, hi = scale or (0, 0)
        options = ", ".join(str(i) for i in range(int(lo), int(hi) + 1))
        suffix = f" Answer with one of {options}. Do not explain your answer."
    elif category == "continuous":
        lo, hi = scale or (0, 0)
        suffix = f" Answer with a number between {_fmt_num(lo)} and {_fmt_num(hi)}. Do not explain your answer."
    else:
        raise ValueError(f"Unknown category: {category}")
    return prompt + suffix


def parse_answer(
    text: str | None,
    category: str,
    labels: list[str] | None = None,
    scale: tuple[float, float] | None = None,
) -> str | float | None:
    """Return the label (lowercased) or number the model gave, or None if invalid."""
    if not text:
        return None
    low = text.strip().lower()
    if category == "categorical":
        best: tuple[int, int, str] | None = None
        for lab in labels or []:
            lab_l = lab.strip().lower()
            m = re.search(rf"(?<!\w){re.escape(lab_l)}(?!\w)", low)
            if m:
                key = (m.start(), -len(lab_l), lab_l)
                if best is None or key < best:
                    best = key
        return best[2] if best else None
    lo, hi = scale or (float("-inf"), float("inf"))
    for m in _NUMBER.finditer(low):
        value = float(m.group(0))
        if lo <= value <= hi:
            return value
    return None


def fill_invalid(
    gold: list[Any],
    preds: list[Any],
    category: str,
    labels: list[str] | None = None,
    scale: tuple[float, float] | None = None,
) -> list[Any]:
    """Replace invalid (None) answers with the worst possible answer for that item."""
    out: list[Any] = []
    for g, p in zip(gold, preds):
        if p is not None:
            out.append(p)
        elif category == "categorical":
            wrong = [
                lab.lower() for lab in (labels or []) if lab.lower() != str(g).lower()
            ]
            out.append(wrong[0] if wrong else "__invalid__")
        else:
            lo, hi = scale or (0.0, 0.0)
            out.append(
                float(hi) if abs(hi - float(g)) > abs(float(g) - lo) else float(lo)
            )
    return out


# ---------------------------------------------------------------- metrics


def cohen_kappa(gold: list[Any], preds: list[Any]) -> float:
    n = len(gold)
    if n == 0:
        return 0.0
    cats = set(gold) | set(preds)
    po = sum(1 for g, p in zip(gold, preds) if g == p) / n
    pe = sum((gold.count(c) / n) * (preds.count(c) / n) for c in cats)
    if pe >= 1.0:
        return 1.0 if po >= 1.0 else 0.0
    return (po - pe) / (1.0 - pe)


def _ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(gold: list[float], preds: list[float]) -> float:
    if len(gold) < 2:
        return 0.0
    rg, rp = _ranks([float(x) for x in gold]), _ranks([float(x) for x in preds])
    mg, mp = sum(rg) / len(rg), sum(rp) / len(rp)
    cov = sum((a - mg) * (b - mp) for a, b in zip(rg, rp))
    vg = sum((a - mg) ** 2 for a in rg)
    vp = sum((b - mp) ** 2 for b in rp)
    if vg == 0 or vp == 0:
        return 0.0
    return cov / math.sqrt(vg * vp)


def score_task(rows: list[dict[str, Any]]) -> float:
    """Agreement for one (variant, metric) task; rows must already have invalid answers filled."""
    gold = [r["gold"] for r in rows]
    preds = [r["pred"] for r in rows]
    if rows[0]["category"] == "categorical":
        return cohen_kappa(
            [str(g).lower() for g in gold], [str(p).lower() for p in preds]
        )
    return spearman([float(g) for g in gold], [float(p) for p in preds])


def aggregate(task_scores: list[dict[str, Any]]) -> dict[str, Any]:
    """Average tasks within each variant, then variants equally, separately for kappa and rho."""
    fams: dict[str, dict[str, list[float]]] = {"kappa": {}, "spearman": {}}
    for t in task_scores:
        fam = "kappa" if t["category"] == "categorical" else "spearman"
        fams[fam].setdefault(t["variant"], []).append(t["score"])
    per_variant = {
        fam: {v: sum(s) / len(s) for v, s in by_var.items()}
        for fam, by_var in fams.items()
    }
    means = {
        fam: (sum(vals.values()) / len(vals) if vals else None)
        for fam, vals in per_variant.items()
    }
    present = [m for m in means.values() if m is not None]
    score = (sum(present) / len(present) * 100) if present else 0.0
    return {
        "mean_kappa": means["kappa"],
        "mean_spearman": means["spearman"],
        "score": score,
        "per_variant_kappa": per_variant["kappa"],
        "per_variant_spearman": per_variant["spearman"],
    }


def _group(rows: list[dict[str, Any]]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault((r["variant"], r["metric"]), []).append(r)
    return groups


def task_scores(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "variant": v,
            "metric": m,
            "category": g[0]["category"],
            "n": len(g),
            "score": score_task(g),
        }
        for (v, m), g in sorted(_group(rows).items())
    ]


def bootstrap_ci(
    rows: list[dict[str, Any]], iterations: int = 1000, seed: int = 0
) -> tuple[float, float]:
    """95% percentile CI of the headline score, resampling items within each task."""
    rng = random.Random(seed)
    groups = list(_group(rows).items())
    scores: list[float] = []
    for _ in range(iterations):
        ts = []
        for (v, m), g in groups:
            resample = [g[rng.randrange(len(g))] for _ in g]
            ts.append(
                {
                    "variant": v,
                    "metric": m,
                    "category": g[0]["category"],
                    "score": score_task(resample),
                }
            )
        scores.append(aggregate(ts)["score"])
    scores.sort()
    lo = scores[int(0.025 * (len(scores) - 1))]
    hi = scores[math.ceil(0.975 * (len(scores) - 1))]
    return lo, hi


# ---------------------------------------------------------------- sampling


def sample_variant(
    name: str,
    data: dict[str, Any],
    max_items: int = MAX_ITEMS,
    max_metrics: int | None = None,
) -> list[dict[str, Any]]:
    """Deterministic sample: up to max_items instances (and optionally max_metrics metrics) per variant."""
    annotations = [a for a in data["annotations"] if a.get("prompt")]
    if max_metrics is not None and len(annotations) > max_metrics:
        keep = set(
            random.Random(f"judgebench:{name}:metrics").sample(
                sorted(a["metric"] for a in annotations), max_metrics
            )
        )
        annotations = [a for a in annotations if a["metric"] in keep]

    instances = data["instances"]
    idx = list(range(len(instances)))
    if len(idx) > max_items:
        idx = sorted(random.Random(f"judgebench:{name}").sample(idx, max_items))

    rows: list[dict[str, Any]] = []
    for i in idx:
        inst = instances[i]
        for ann in annotations:
            metric, category = ann["metric"], ann["category"]
            human = inst["annotations"].get(metric)
            if not human:
                continue
            row: dict[str, Any] = {
                "variant": name,
                "instance_id": str(inst.get("id", i)),
                "metric": metric,
                "category": category,
            }
            if category == "categorical":
                row["labels"] = list(ann["labels_list"])
                row["gold"] = str(human["majority_human"]).lower()
                row["prompt"] = render_prompt(
                    ann["prompt"], inst["instance"], category, labels=row["labels"]
                )
            else:
                row["scale"] = list(_scale(ann))
                row["gold"] = float(human["mean_human"])
                row["prompt"] = render_prompt(
                    ann["prompt"], inst["instance"], category, scale=_scale(ann)
                )
            rows.append(row)
    return rows


def build_sample(src: Path, out_dir: Path) -> dict[str, Any]:
    commit = subprocess.check_output(
        ["git", "-C", str(src), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != UPSTREAM_COMMIT:
        raise SystemExit(
            f"JUDGE-BENCH checkout is at {commit}, expected pinned {UPSTREAM_COMMIT}"
        )
    rows: list[dict[str, Any]] = []
    counts: dict[str, dict[str, int]] = {}
    for name, rel in VARIANTS.items():
        path = src / "data" / rel
        if not path.exists():
            raise SystemExit(
                f"Missing {path}: run the upstream conversion steps first (scripts/README.md)"
            )
        data = json.loads(path.read_text(encoding="utf-8"))
        vrows = sample_variant(name, data, MAX_ITEMS, MAX_METRICS.get(name))
        rows.extend(vrows)
        counts[name] = {
            "items": len({r["instance_id"] for r in vrows}),
            "metrics": len({r["metric"] for r in vrows}),
            "prompts": len(vrows),
        }
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "sample.jsonl.tmp"
    with tmp.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(out_dir / "sample.jsonl")
    manifest = {
        "upstream": "https://github.com/dmg-illc/JUDGE-BENCH",
        "upstream_commit": commit,
        "max_items": MAX_ITEMS,
        "max_metrics": MAX_METRICS,
        "excluded": ["toxic_chat-train"],
        "total_prompts": len(rows),
        "variants": counts,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def load_sample(path: Path = SAMPLE_DIR / "sample.jsonl") -> list[dict[str, Any]]:
    if not path.exists():
        raise SystemExit(
            f"Missing {path}: build it first with scripts/bench/judgebench.py --src <JUDGE-BENCH checkout>"
        )
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> None:
    p = argparse.ArgumentParser(description="Build the fixed JUDGE-BENCH sample.")
    p.add_argument(
        "--src",
        type=Path,
        required=True,
        help="Prepared JUDGE-BENCH checkout at the pinned commit",
    )
    p.add_argument("--out", type=Path, default=SAMPLE_DIR)
    args = p.parse_args()
    manifest = build_sample(args.src, args.out)
    print(
        json.dumps(
            {k: manifest[k] for k in ("upstream_commit", "total_prompts")}, indent=2
        )
    )


if __name__ == "__main__":
    main()
