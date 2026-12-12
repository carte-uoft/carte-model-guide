#!/usr/bin/env python3
"""Tests for shared smoke-test fixtures, schema validator, resumability, and estimator."""

from __future__ import annotations

import json
import os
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


class JudgementBenchTest(unittest.TestCase):
    """JUDGE-BENCH sampling, prompt rendering, answer parsing, and agreement metrics."""

    @staticmethod
    def _dataset(n_instances: int, metrics: list[str]) -> dict:
        return {
            "dataset": "synthetic",
            "annotations": [
                {"metric": m, "category": "categorical", "labels_list": ["Yes", "No"], "prompt": "Is it {{ instance }}?"}
                for m in metrics
            ],
            "instances": [
                {
                    "id": i,
                    "instance": f"text {i}",
                    "annotations": {m: {"majority_human": "Yes" if i % 2 else "No", "individual_human_scores": []} for m in metrics},
                }
                for i in range(n_instances)
            ],
        }

    def test_sample_is_deterministic_and_capped(self) -> None:
        from judgebench import sample_variant

        data = self._dataset(150, ["m1", "m2"])
        a = sample_variant("cola", data, max_items=100)
        b = sample_variant("cola", data, max_items=100)
        self.assertEqual(a, b)
        self.assertEqual(len({r["instance_id"] for r in a}), 100)
        self.assertEqual(len(a), 200)  # 100 items x 2 metrics
        other = sample_variant("qags", data, max_items=100)
        self.assertNotEqual({r["instance_id"] for r in a}, {r["instance_id"] for r in other})
        small = sample_variant("cola", self._dataset(40, ["m1"]), max_items=100)
        self.assertEqual(len(small), 40)

    def test_metric_subsample_is_deterministic(self) -> None:
        from judgebench import sample_variant

        data = self._dataset(20, [f"q{i}" for i in range(63)])
        a = sample_variant("cola-grammar", data, max_items=100, max_metrics=5)
        b = sample_variant("cola-grammar", data, max_items=100, max_metrics=5)
        self.assertEqual(a, b)
        self.assertEqual(len({r["metric"] for r in a}), 5)

    def test_render_prompt_and_answer_suffix(self) -> None:
        from judgebench import render_prompt

        cat = render_prompt("Is {{ instance }} ok?", "this", "categorical", labels=["Yes", "No"])
        self.assertEqual(cat, "Is this ok? Answer with one of Yes, No. Do not explain your answer.")
        graded = render_prompt("Rate {{ instance }}.", "x", "graded", scale=(1, 5))
        self.assertTrue(graded.endswith("Answer with one of 1, 2, 3, 4, 5. Do not explain your answer."))
        cont = render_prompt("Src {{ source }} -> {{ target }}", {"source": "a", "target": "b"}, "continuous", scale=(0, 100))
        self.assertEqual(cont, "Src a -> b Answer with a number between 0 and 100. Do not explain your answer.")
        with self.assertRaises(ValueError):
            render_prompt("No placeholder", "x", "categorical", labels=["Yes", "No"])

    def test_parse_answer(self) -> None:
        from judgebench import parse_answer

        labels = ["yes", "no"]
        self.assertEqual(parse_answer("Yes.", "categorical", labels=labels), "yes")
        self.assertEqual(parse_answer("I would say no", "categorical", labels=labels), "no")
        self.assertEqual(parse_answer("No, yes is wrong", "categorical", labels=labels), "no")  # earliest match wins
        self.assertIsNone(parse_answer("maybe", "categorical", labels=labels))
        self.assertIsNone(parse_answer("nobody", "categorical", labels=labels))
        self.assertEqual(parse_answer("Score: 4", "graded", scale=(1, 5)), 4.0)
        self.assertIsNone(parse_answer("7", "graded", scale=(1, 5)))
        self.assertIsNone(parse_answer("10", "graded", scale=(1, 5)))
        self.assertEqual(parse_answer("85.5", "continuous", scale=(0, 100)), 85.5)
        self.assertIsNone(parse_answer("150", "continuous", scale=(0, 100)))

    def test_cohen_kappa_and_invalid_scored_as_wrong(self) -> None:
        from judgebench import cohen_kappa, fill_invalid

        gold = ["a", "a", "b", "b"]
        self.assertAlmostEqual(cohen_kappa(gold, ["a", "b", "b", "b"]), 0.5)
        filled = fill_invalid(gold, ["a", None, "b", "b"], "categorical", labels=["a", "b"])
        self.assertEqual(filled, ["a", "b", "b", "b"])
        self.assertAlmostEqual(cohen_kappa(gold, filled), 0.5)
        self.assertAlmostEqual(cohen_kappa(["a", "a"], ["a", "a"]), 1.0)

    def test_spearman_ties_and_invalid_scored_as_worst(self) -> None:
        from judgebench import fill_invalid, spearman

        gold = [1.0, 2.0, 3.0, 4.0]
        self.assertAlmostEqual(spearman(gold, [1, 3, 2, 4]), 0.8)
        self.assertAlmostEqual(spearman(gold, [1, 1, 2, 3]), 4.5 / (22.5 ** 0.5))
        filled = fill_invalid(gold, [1.0, 2.0, None, 4.0], "graded", scale=(1, 5))
        self.assertEqual(filled, [1.0, 2.0, 1.0, 4.0])  # furthest endpoint from 3; ties go to the low end
        self.assertAlmostEqual(spearman(gold, filled), 3.0 / (22.5 ** 0.5))
        self.assertEqual(spearman(gold, [2, 2, 2, 2]), 0.0)

    def test_aggregate_headline(self) -> None:
        from judgebench import aggregate

        task_scores = [
            {"variant": "v1", "metric": "m1", "category": "categorical", "score": 0.4},
            {"variant": "v1", "metric": "m2", "category": "categorical", "score": 0.2},
            {"variant": "v2", "metric": "m1", "category": "graded", "score": 0.6},
            {"variant": "v3", "metric": "m1", "category": "categorical", "score": 0.0},
            {"variant": "v3", "metric": "m2", "category": "continuous", "score": 0.5},
        ]
        agg = aggregate(task_scores)
        # kappa: mean over variants of per-variant means -> (0.3 + 0.0) / 2 = 0.15
        self.assertAlmostEqual(agg["mean_kappa"], 0.15)
        # rho: graded + continuous -> (0.6 + 0.5) / 2 = 0.55
        self.assertAlmostEqual(agg["mean_spearman"], 0.55)
        self.assertAlmostEqual(agg["score"], 35.0)

    def test_bootstrap_ci_is_deterministic_and_brackets(self) -> None:
        from judgebench import bootstrap_ci

        rows = []
        for i in range(60):
            g = "a" if i % 2 else "b"
            p = g if i % 5 else ("b" if g == "a" else "a")
            rows.append({"variant": "v1", "metric": "m", "category": "categorical", "labels": ["a", "b"], "gold": g, "pred": p})
        for i in range(60):
            rows.append({"variant": "v2", "metric": "m", "category": "graded", "scale": [1, 5], "gold": 1 + i % 5, "pred": 1 + (i * 3) % 5})
        lo1, hi1 = bootstrap_ci(rows, iterations=200, seed=7)
        lo2, hi2 = bootstrap_ci(rows, iterations=200, seed=7)
        self.assertEqual((lo1, hi1), (lo2, hi2))
        self.assertLess(lo1, hi1)

    def test_eval_judgement_dry_run_end_to_end_and_resume(self) -> None:
        runner = str(REPO_ROOT / "scripts" / "bench" / "eval_judgement.py")
        with tempfile.TemporaryDirectory() as tmp:
            sample = Path(tmp) / "sample.jsonl"
            rows = []
            for i in range(10):
                g = "yes" if i % 2 else "no"
                rows.append({"variant": "v1", "instance_id": str(i), "metric": "m", "category": "categorical",
                             "labels": ["Yes", "No"], "gold": g, "prompt": f"q{i}"})
                rows.append({"variant": "v2", "instance_id": str(i), "metric": "m", "category": "graded",
                             "scale": [1, 5], "gold": float(1 + i % 5), "prompt": f"r{i}"})
            sample.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

            def run(model: str, out: Path) -> dict:
                res = subprocess.run(
                    [sys.executable, runner, "--backend", "dry_run", "--model", model, "--tier", "laptop",
                     "--sample-path", str(sample), "--out", str(out), "--bootstrap", "50"],
                    check=True, capture_output=True, text=True,
                )
                return json.loads(res.stdout)

            out = Path(tmp) / "oracle.json"
            s1 = run("oracle", out)
            self.assertEqual(s1["prompts_run"], 20)
            result = json.loads(out.read_text("utf-8"))
            self.assertAlmostEqual(result["metrics"]["score"], 100.0)
            self.assertEqual(result["metrics"]["valid_pct"], 100.0)
            self.assertTrue(out.with_suffix(".responses.jsonl").exists())

            s2 = run("oracle", out)
            self.assertEqual(s2["prompts_run"], 0)
            self.assertEqual(s2["prompts_resumed"], 20)

            silent = run("silent", Path(tmp) / "silent.json")
            silent_result = json.loads((Path(tmp) / "silent.json").read_text("utf-8"))
            self.assertEqual(silent["prompts_run"], 20)
            self.assertEqual(silent_result["metrics"]["valid_pct"], 0.0)
            self.assertLess(silent_result["metrics"]["score"], 1.0)


class ApiBatchTest(unittest.TestCase):
    """--batch for openai/anthropic/gemini: submit, poll, map results, leave failures unrecorded, resume."""

    def setUp(self) -> None:
        import argparse

        import eval_judgement as ej

        self.ej = ej
        self.tmp = tempfile.TemporaryDirectory()
        self.rows = [{"variant": "v", "instance_id": str(i), "metric": "m", "prompt": f"p{i}"} for i in range(3)]
        self.args = argparse.Namespace(
            out=str(Path(self.tmp.name) / "run.json"), max_tokens=16, reasoning_effort="low", service_tier="",
            anthropic_thinking="disabled", effort="low", gemini_thinking_budget=0, batch_poll=0,
            base_url="", api_key_env="OPENAI_API_KEY", disable_thinking=False,
        )
        self.saved = {k: getattr(ej, k) for k in ("_http_post_json", "_http_get", "_http_upload")}
        self.env = {k: os.environ.get(k) for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY")}
        for k in self.env:
            os.environ[k] = "test-key"

    def tearDown(self) -> None:
        for k, v in self.saved.items():
            setattr(self.ej, k, v)
        for k, v in self.env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp.cleanup()

    def _install(self, post, get, upload=None) -> list[str]:
        calls: list[str] = []

        def p(url, payload, headers, timeout=120):
            calls.append("POST " + url)
            return post(url, payload)

        def g(url, headers):
            calls.append("GET " + url)
            return get(url)

        def u(url, filename, data, fields, headers):
            calls.append("UPLOAD " + url)
            return upload(data, fields)

        self.ej._http_post_json, self.ej._http_get, self.ej._http_upload = p, g, u
        return calls

    def _run(self, backend: str) -> dict[str, str]:
        got: dict[str, str] = {}
        rec = lambda key, text, tin, tout, tr: got.__setitem__(key, (text, tin, tout, tr))
        self.extra = self.ej.run_batch(backend, "m-1", self.rows, rec, self.args)
        return got

    def test_anthropic_batch(self) -> None:
        submitted: dict = {}
        polls = iter(["in_progress", "ended"])

        def post(url, payload):
            submitted.update(payload)
            return {"id": "msgbatch_1"}

        def get(url):
            if url.endswith("/msgbatch_1"):
                return json.dumps({"processing_status": next(polls), "results_url": "https://r/1"}).encode()
            ids = [q["custom_id"] for q in submitted["requests"]]
            lines = [{"custom_id": ids[0], "result": {"type": "succeeded", "message": {
                "content": [{"type": "thinking", "thinking": ""}, {"type": "text", "text": "Yes"}],
                "usage": {"input_tokens": 10, "output_tokens": 3}}}},
                     {"custom_id": ids[1], "result": {"type": "errored", "error": {"type": "x"}}},
                     {"custom_id": ids[2], "result": {"type": "succeeded", "message": {
                         "content": [{"type": "text", "text": "4"}], "usage": {"input_tokens": 9, "output_tokens": 1}}}}]
            return "\n".join(json.dumps(x) for x in lines).encode()

        self._install(post, get)
        got = self._run("anthropic")
        params = submitted["requests"][0]["params"]
        self.assertEqual(params["thinking"], {"type": "disabled"})
        self.assertEqual(params["output_config"], {"effort": "low"})
        self.assertEqual(len(submitted["requests"]), 3)
        self.assertEqual(got, {"v|0|m": ("Yes", 10, 3, 0), "v|2|m": ("4", 9, 1, 0)})
        self.assertEqual(self.extra["errors"], 1)
        self.assertFalse(Path(self.args.out).with_suffix(".batch.json").exists())

    def test_openai_batch(self) -> None:
        uploaded: list = []
        polls = iter([{"status": "in_progress"}, {"status": "completed", "output_file_id": "file-out"}])

        def upload(data, fields):
            uploaded.extend(json.loads(line) for line in data.decode().splitlines())
            self.assertEqual(fields, {"purpose": "batch"})
            return {"id": "file-in"}

        def post(url, payload):
            self.assertEqual(payload["input_file_id"], "file-in")
            self.assertEqual(payload["endpoint"], "/v1/chat/completions")
            return {"id": "batch_1"}

        def get(url):
            if url.endswith("/batches/batch_1"):
                return json.dumps(next(polls)).encode()
            ids = [q["custom_id"] for q in uploaded]
            ok = lambda t: {"status_code": 200, "body": {"choices": [{"message": {"content": t}}], "usage": {
                "prompt_tokens": 7, "completion_tokens": 5, "completion_tokens_details": {"reasoning_tokens": 2}}}}
            lines = [{"custom_id": ids[0], "response": ok("No")}, {"custom_id": ids[1], "response": ok("2")},
                     {"custom_id": ids[2], "response": {"status_code": 400, "body": {}}, "error": None}]
            return "\n".join(json.dumps(x) for x in lines).encode()

        calls = self._install(post, get, upload)
        got = self._run("openai")
        self.assertEqual(uploaded[0]["url"], "/v1/chat/completions")
        self.assertEqual(uploaded[0]["body"]["reasoning_effort"], "low")
        self.assertEqual(uploaded[0]["body"]["max_completion_tokens"], 16)
        self.assertEqual(got, {"v|0|m": ("No", 7, 3, 2), "v|1|m": ("2", 7, 3, 2)})
        self.assertEqual(self.extra["errors"], 1)
        self.assertTrue(any(c.startswith("UPLOAD") for c in calls))

    def test_gemini_batch_and_resume_from_saved_id(self) -> None:
        state = Path(self.args.out).with_suffix(".batch.json")
        keys = [self.ej.row_key(r) for r in self.rows]
        state.write_text(json.dumps({"backend": "gemini", "model": "m-1", "batch_id": "batches/7",
                                     "ids": {f"r{i}": k for i, k in enumerate(keys)}}))

        def post(url, payload):
            raise AssertionError("must not resubmit when a batch id is saved")

        def get(url):
            item = lambda i, t: {"metadata": {"key": f"r{i}"}, "response": {
                "candidates": [{"content": {"parts": [{"text": "x", "thought": True}, {"text": t}]}}],
                "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 1, "thoughtsTokenCount": 4}}}
            return json.dumps({"name": "batches/7", "metadata": {"state": "BATCH_STATE_SUCCEEDED"}, "done": True,
                               "response": {"inlinedResponses": {"inlinedResponses": [
                                   item(0, "Yes"), item(1, "No"), {"metadata": {"key": "r2"}, "error": {"code": 500}}]}}}).encode()

        self._install(post, get)
        got = self._run("gemini")
        self.assertEqual(got, {"v|0|m": ("Yes", 5, 1, 4), "v|1|m": ("No", 5, 1, 4)})
        self.assertEqual(self.extra["errors"], 1)
        self.assertFalse(state.exists())

    def test_gemini_submit_request_shape(self) -> None:
        sent: dict = {}

        def post(url, payload):
            sent["url"] = url
            sent.update(payload)
            return {"name": "batches/9"}

        def get(url):
            return json.dumps({"name": "batches/9", "metadata": {"state": "BATCH_STATE_FAILED"}, "done": True}).encode()

        self._install(post, get)
        with self.assertRaises(RuntimeError):
            self._run("gemini")
        self.assertTrue(sent["url"].endswith("/models/m-1:batchGenerateContent"))
        reqs = sent["batch"]["input_config"]["requests"]["requests"]
        self.assertEqual(reqs[0]["request"]["generationConfig"]["thinkingConfig"], {"thinkingBudget": 0})
        self.assertEqual({q["metadata"]["key"] for q in reqs}, {"r0", "r1", "r2"})

    def test_failed_batch_clears_saved_id_so_rerun_resubmits(self) -> None:
        def post(url, payload):
            return {"name": "batches/9"}

        def get(url):
            return json.dumps({"name": "batches/9", "metadata": {"state": "BATCH_STATE_FAILED"}, "done": True}).encode()

        self._install(post, get)
        with self.assertRaises(RuntimeError):
            self._run("gemini")
        self.assertFalse(Path(self.args.out).with_suffix(".batch.json").exists())

    def test_poll_survives_network_errors_and_http_errors_keep_saved_id(self) -> None:
        import urllib.error

        state = Path(self.args.out).with_suffix(".batch.json")
        keys = [self.ej.row_key(r) for r in self.rows]
        state.write_text(json.dumps({"backend": "anthropic", "model": "m-1", "batch_id": "b1",
                                     "ids": {f"r{i}": k for i, k in enumerate(keys)}}))
        seq = iter(["dns", "http401"])

        def get(url):
            what = next(seq)
            if what == "dns":
                raise urllib.error.URLError("nodename nor servname provided")
            raise RuntimeError("HTTP 401: unauthorized")

        self._install(lambda u, p: {}, get)
        with self.assertRaises(RuntimeError):
            self._run("anthropic")
        self.assertTrue(state.exists(), "an HTTP error is not a dead batch: keep the saved id")

    def _gemini_fake(self, sizes: list[int], post_ok: bool = True):
        """Gemini fake: each submit gets batches/<n>; polls succeed with one answer per submitted key."""
        sent: dict[str, list[str]] = {}

        def post(url, payload):
            if not post_ok:
                raise AssertionError("must not submit")
            name = f"batches/{len(sent) + 1}"
            sent[name] = [q["metadata"]["key"] for q in payload["batch"]["input_config"]["requests"]["requests"]]
            sizes.append(len(sent[name]))
            return {"name": name}

        def get(url):
            name = url.split("v1beta/")[1]
            keys = sent.get(name) or ["r0", "r1"]  # a resumed batch was submitted earlier with r0, r1
            item = lambda k: {"metadata": {"key": k}, "response": {
                "candidates": [{"content": {"parts": [{"text": "Yes"}]}}],
                "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1}}}
            return json.dumps({"name": name, "metadata": {"state": "BATCH_STATE_SUCCEEDED"}, "done": True,
                               "response": {"inlinedResponses": {"inlinedResponses": [item(k) for k in keys]}}}).encode()

        return post, get

    def test_batch_chunk_submits_sequential_batches(self) -> None:
        self.rows = [{"variant": "v", "instance_id": str(i), "metric": "m", "prompt": f"p{i}"} for i in range(5)]
        self.args.batch_chunk = 2
        sizes: list[int] = []
        self._install(*self._gemini_fake(sizes))
        got = self._run("gemini")
        self.assertEqual(sizes, [2, 2, 1])
        self.assertEqual(set(got), {self.ej.row_key(r) for r in self.rows})
        self.assertEqual(self.extra["errors"], 0)
        self.assertFalse(Path(self.args.out).with_suffix(".batch.json").exists())

    def test_batch_chunk_resumes_saved_chunk_then_submits_the_rest(self) -> None:
        self.rows = [{"variant": "v", "instance_id": str(i), "metric": "m", "prompt": f"p{i}"} for i in range(5)]
        self.args.batch_chunk = 2
        keys = [self.ej.row_key(r) for r in self.rows]
        Path(self.args.out).with_suffix(".batch.json").write_text(json.dumps(
            {"backend": "gemini", "model": "m-1", "batch_id": "batches/saved",
             "ids": {"r0": keys[0], "r1": keys[1]}}))
        sizes: list[int] = []
        self._install(*self._gemini_fake(sizes))
        got = self._run("gemini")
        self.assertEqual(sizes, [2, 1])  # rows 0-1 came from the resumed batch, not resubmitted
        self.assertEqual(set(got), set(keys))
