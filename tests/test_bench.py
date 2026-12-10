#!/usr/bin/env python3
"""Tests for shared smoke-test fixtures, schema validator, resumability, and estimator."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts" / "bench"))

from estimate import estimate_reference_job  # noqa: E402
from smoke_test import load_jsonl, validate_extraction_obj  # noqa: E402


class FixturesAndBenchTest(unittest.TestCase):
    def test_embeddings_fixture_integrity(self) -> None:
        rows = load_jsonl(REPO_ROOT / "samples" / "embeddings.jsonl")
        passages = {r["id"]: r for r in rows if r["kind"] == "passage"}
        queries = [r for r in rows if r["kind"] == "query"]
        self.assertGreaterEqual(len(passages), 10)
        self.assertEqual(len(queries), 5)
        for q in queries:
            self.assertIn(q["target_id"], passages)

    def test_extraction_fixture_and_schema(self) -> None:
        rows = load_jsonl(REPO_ROOT / "samples" / "extraction.jsonl")
        schema = json.loads((REPO_ROOT / "samples" / "extraction_schema.json").read_text("utf-8"))
        self.assertEqual(len(rows), 10)
        ids = [r["id"] for r in rows]
        self.assertEqual(len(ids), len(set(ids)))

        valid_sample = {
            "study_title": "Test",
            "domain": "engineering",
            "study_type": "simulation",
            "sample_size": None,
            "methods": ["OpenDSS"],
            "datasets_or_sites": [],
            "headline_metric": None,
            "limitations_stated": False,
            "funding_sources": [],
        }
        self.assertEqual(validate_extraction_obj(valid_sample, schema), [])

        bad_sample = {**valid_sample, "domain": "invalid_domain", "extra_key": 123}
        errs = validate_extraction_obj(bad_sample, schema)
        self.assertTrue(any("enum" in e for e in errs))
        self.assertTrue(any("unexpected keys" in e for e in errs))

    def test_summarization_fixture_integrity(self) -> None:
        rows = load_jsonl(REPO_ROOT / "samples" / "summarization.jsonl")
        self.assertGreaterEqual(len(rows), 4)
        for r in rows:
            self.assertTrue(r["title"])
            self.assertTrue(r["licence"])
            self.assertGreater(len(r["text"].split()), 150)

    def test_estimator_reasoning_multiplier_and_cost(self) -> None:
        # 10k abstracts * (500 in / 200 out). With 1:1 reasoning tokens, effective out = 400.
        est = estimate_reference_job(
            "extraction",
            observed_items=10,
            observed_input_tokens=5000,
            observed_output_tokens=2000,
            observed_reasoning_tokens=2000,
            elapsed_seconds=10.0,
            input_price_per_1m=1.0,
            output_price_per_1m=5.0,
        )
        # Input: 5M * $1 = $5.00; Effective output: 4M * $5 = $20.00 -> $25.00
        self.assertAlmostEqual(est.api_cost_usd or 0.0, 25.0, places=3)
        self.assertEqual(est.cost_human, "~$25")
        self.assertIsNotNone(est.runtime_human)

    def test_dry_run_all_tasks_resume_and_hash_guard(self) -> None:
        runner = str(REPO_ROOT / "scripts" / "bench" / "smoke_test.py")
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Embeddings dry_run
            emb_out = Path(tmp) / "emb.jsonl"
            res = subprocess.run(
                [
                    sys.executable,
                    runner,
                    "--task",
                    "embeddings",
                    "--backend",
                    "dry_run",
                    "--model",
                    "dry/embed",
                    "--tier",
                    "laptop",
                    "--output",
                    str(emb_out),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            summary = json.loads(res.stdout)
            self.assertEqual(summary["retrieval_top1_hits"], "5/5")

            # 2. Extraction dry_run + resume + config mismatch guard
            ext_out = Path(tmp) / "ext.jsonl"
            res1 = subprocess.run(
                [
                    sys.executable,
                    runner,
                    "--task",
                    "extraction",
                    "--backend",
                    "dry_run",
                    "--model",
                    "dry/llm",
                    "--tier",
                    "single_h100",
                    "--output",
                    str(ext_out),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            s1 = json.loads(res1.stdout)
            self.assertEqual(s1["valid_schema"], "10/10")

            # Resume same config skips all 10 items
            res2 = subprocess.run(
                [
                    sys.executable,
                    runner,
                    "--task",
                    "extraction",
                    "--backend",
                    "dry_run",
                    "--model",
                    "dry/llm",
                    "--tier",
                    "single_h100",
                    "--output",
                    str(ext_out),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            s2 = json.loads(res2.stdout)
            self.assertEqual(s2["items_run"], 0)
            self.assertEqual(s2["items_skipped_resume"], 10)

            # Different model writing to same file must fail on config hash mismatch
            res_bad = subprocess.run(
                [
                    sys.executable,
                    runner,
                    "--task",
                    "extraction",
                    "--backend",
                    "dry_run",
                    "--model",
                    "dry/other-llm",
                    "--tier",
                    "single_h100",
                    "--output",
                    str(ext_out),
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res_bad.returncode, 0)
            self.assertIn("hash mismatch", res_bad.stderr)

            # 3. Summarization dry_run
            sum_out = Path(tmp) / "sum.jsonl"
            res3 = subprocess.run(
                [
                    sys.executable,
                    runner,
                    "--task",
                    "summarization",
                    "--backend",
                    "dry_run",
                    "--model",
                    "dry/llm",
                    "--tier",
                    "single_h100",
                    "--output",
                    str(sum_out),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            s3 = json.loads(res3.stdout)
            self.assertEqual(s3["items_run"], 4)


if __name__ == "__main__":
    unittest.main()
