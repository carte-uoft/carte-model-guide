"""Tests for running eval scripts against OpenAI-compatible hosts such as NVIDIA's API catalog."""

from __future__ import annotations

import argparse
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts" / "bench"))

try:
    import eval_classification as ec
    import eval_scifact as es
    import smoke_test as st
except ModuleNotFoundError as exc:  # npm test runs system python3, which may lack numpy
    raise unittest.SkipTest(f"Tests need numpy (use .venv/bin/python): {exc}") from exc

NIM = "https://integrate.api.nvidia.com/v1"


class OpenAICompatibleHostTest(unittest.TestCase):
    def test_classification_honours_openai_base_url(self) -> None:
        calls: list = []

        def post(url, payload, headers, *a, **k):
            calls.append(url)
            return {
                "choices": [{"message": {"content": '{"label": "x"}'}}],
                "usage": {},
            }

        env = {"OPENAI_API_KEY": "k", "OPENAI_BASE_URL": NIM + "/"}
        with (
            mock.patch.dict(os.environ, env),
            mock.patch.object(ec, "_http_post_json", post),
        ):
            ec.run_openai("nvidia/m", [{"text": "t"}], 16, None, workers=1)
        self.assertEqual(calls, [NIM + "/chat/completions"])

    def test_classification_disables_thinking_on_compatible_hosts(self) -> None:
        sent: list = []

        def post(url, payload, headers, *a, **k):
            sent.append(payload)
            return {
                "choices": [{"message": {"content": '{"label": "x"}'}}],
                "usage": {},
            }

        env = {"OPENAI_API_KEY": "k", "OPENAI_BASE_URL": NIM}
        with (
            mock.patch.dict(os.environ, env),
            mock.patch.object(ec, "_http_post_json", post),
        ):
            ec.run_openai(
                "nvidia/m", [{"text": "t"}], 16, None, workers=1, disable_thinking=True
            )
        self.assertEqual(sent[0]["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(sent[0]["temperature"], 0.0)

    def test_scifact_openai_backend_sends_input_types(self) -> None:
        payloads: list = []

        def post(url, payload, headers, *a, **k):
            payloads.append((url, payload))
            n = len(payload["input"])
            return {
                "data": [{"index": i, "embedding": [1.0, 0.0]} for i in range(n)],
                "usage": {},
            }

        args = argparse.Namespace(
            backend="openai",
            model="nvidia/emb",
            base_url=NIM,
            api_key_env="NVIDIA_API_KEY",
            batch_size=64,
            query_prefix="",
            doc_input_type="passage",
            query_input_type="query",
        )
        with (
            mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "k"}),
            mock.patch.object(es, "http_post_json", post),
        ):
            es.embed_texts(args, ["doc a", "doc b"], ["q"])
        self.assertEqual(payloads[0][0], NIM + "/embeddings")
        self.assertEqual(payloads[0][1]["input_type"], "passage")
        self.assertEqual(payloads[-1][1]["input_type"], "query")

    def test_scifact_openai_backend_omits_input_type_by_default(self) -> None:
        payloads: list = []

        def post(url, payload, headers, *a, **k):
            payloads.append(payload)
            return {
                "data": [
                    {"index": i, "embedding": [1.0]}
                    for i in range(len(payload["input"]))
                ],
                "usage": {},
            }

        args = argparse.Namespace(
            backend="openai",
            model="text-embedding-3-small",
            base_url=None,
            api_key_env=None,
            batch_size=64,
            query_prefix="",
            doc_input_type=None,
            query_input_type=None,
        )
        with (
            mock.patch.dict(os.environ, {"OPENAI_API_KEY": "k"}),
            mock.patch.object(es, "http_post_json", post),
        ):
            es.embed_texts(args, ["doc"], ["q"])
        self.assertTrue(all("input_type" not in p for p in payloads))


class ExtractionOnCompatibleHostTest(unittest.TestCase):
    def _gen(self, content):
        sent: list = []

        def post(url, payload, headers, *a, **k):
            sent.append((url, payload))
            return {"choices": [{"message": {"content": content}}], "usage": {}}

        args = argparse.Namespace(
            backend="openai",
            model="nvidia/m",
            base_url=NIM,
            api_key_env="NVIDIA_API_KEY",
            reasoning_effort=None,
            disable_thinking=True,
            service_tier=None,
        )
        with (
            mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "k"}),
            mock.patch.object(st, "http_post_json", post),
        ):
            res = st.TextGenerator(args).generate("sys", "user", 64)
        return sent, res

    def test_disables_thinking_on_compatible_hosts(self) -> None:
        sent, _ = self._gen("{}")
        self.assertEqual(sent[0][1]["chat_template_kwargs"], {"enable_thinking": False})

    def test_null_content_becomes_empty_text(self) -> None:
        _, res = self._gen(None)
        self.assertEqual(res["text"], "")


class RetryPatienceTest(unittest.TestCase):
    def test_classification_outlasts_a_minute_of_429s(self) -> None:
        import io
        import urllib.error

        n = {"calls": 0}

        class Resp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def urlopen(req, timeout=None):
            n["calls"] += 1
            if n["calls"] <= 8:
                raise urllib.error.HTTPError(
                    req.full_url, 429, "Too Many", {}, io.BytesIO(b"{}")
                )
            return Resp(b'{"ok": true}')

        with (
            mock.patch.object(ec.urllib.request, "urlopen", urlopen),
            mock.patch.object(ec.time, "sleep"),
        ):
            self.assertEqual(ec._http_post_json("http://x", {}, {}), {"ok": True})


if __name__ == "__main__":
    unittest.main()


class ChatPrefixEmbeddingTest(unittest.TestCase):
    """Nemotron 3.5 Embed puts "query:"/"passage:" in the system turn of its chat template."""

    def test_wraps_each_text_with_system_prefix(self) -> None:
        seen: list = []

        def apply_chat_template(conversation, tokenize):
            seen.append((conversation, tokenize))
            return f"<{conversation[0]['content']}|{conversation[1]['content'][0]['text']}>"

        prompts = es.chat_prefixed_prompts(["a", "b"], "passage:", apply_chat_template)

        self.assertEqual(
            prompts, [{"prompt": "<passage:|a>"}, {"prompt": "<passage:|b>"}]
        )
        conversation, tokenize = seen[0]
        self.assertFalse(tokenize)
        self.assertEqual(conversation[0], {"role": "system", "content": "passage:"})
        self.assertEqual(
            conversation[1],
            {"role": "user", "content": [{"type": "text", "text": "a"}]},
        )


class RequestPacingTest(unittest.TestCase):
    """CARTE_MAX_RPM spaces requests evenly so free tiers never start throttling."""

    def test_spaces_requests_to_the_rpm_cap(self) -> None:
        sleeps: list[float] = []
        ec._PACE_NEXT[0] = 0.0
        with (
            mock.patch.dict(os.environ, {"CARTE_MAX_RPM": "60"}),
            mock.patch.object(ec.time, "monotonic", return_value=100.0),
            mock.patch.object(ec.time, "sleep", sleeps.append),
        ):
            for _ in range(3):
                ec._pace()
        self.assertEqual(sleeps, [1.0, 2.0])

    def test_no_cap_means_no_waiting(self) -> None:
        sleeps: list[float] = []
        env = {k: v for k, v in os.environ.items() if k != "CARTE_MAX_RPM"}
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(ec.time, "sleep", sleeps.append),
        ):
            ec._pace()
            ec._pace()
        self.assertEqual(sleeps, [])
