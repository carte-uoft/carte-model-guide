"""Tests for the Voyage (MongoDB Atlas Embedding API) backends: request shape, chunking, usage accounting."""

from __future__ import annotations

import base64
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts" / "bench"))

try:
    import eval_image_retrieval as eir
    import eval_scifact as es
except ModuleNotFoundError as exc:  # npm test runs system python3, which may lack numpy
    raise unittest.SkipTest(
        f"Voyage backend tests need numpy (use .venv/bin/python): {exc}"
    ) from exc


def fake_post(calls: list, dim: int = 4, usage_key: str = "total_tokens"):
    """Records each request; answers with index-tagged vectors in reverse order to check re-sorting."""

    def post(url, payload, headers, *a, **k):
        calls.append((url, payload, headers))
        n = len(payload.get("input") or payload.get("inputs"))
        start = sum(len(c[1].get("input") or c[1].get("inputs")) for c in calls[:-1])
        data = [{"index": i, "embedding": [float(start + i)] * dim} for i in range(n)]
        usage = {"total_tokens": 10 * n}
        if usage_key == "image_pixels":
            n_img = sum(
                1
                for x in payload["inputs"]
                if x["content"][0]["type"] == "image_base64"
            )
            usage["image_pixels"] = 1000 * n_img
        return {"data": list(reversed(data)), "usage": usage}

    return post


class VoyageTextTest(unittest.TestCase):
    def test_chunks_respect_item_and_token_caps(self) -> None:
        texts = ["x" * 400] * 25  # ~100 approx tokens each
        chunks = list(es.voyage_chunks(texts, max_tokens=1000, max_items=10))
        self.assertEqual(sum(len(c) for c in chunks), 25)
        self.assertTrue(all(len(c) <= 10 for c in chunks))
        # token budget is halved for tokenizer safety: 500 / 100 = 5 per chunk
        self.assertTrue(all(len(c) <= 5 for c in chunks))

    def test_embed_request_shape_order_and_usage(self) -> None:
        calls: list = []
        vecs, tokens = es.voyage_embed(
            "voyage-4",
            ["a", "b", "c"],
            "document",
            api_key="k",
            post=fake_post(calls),
            max_items=2,
        )
        self.assertEqual(len(calls), 2)
        url, payload, headers = calls[0]
        self.assertEqual(url, "https://ai.mongodb.com/v1/embeddings")
        self.assertEqual(payload["model"], "voyage-4")
        self.assertEqual(payload["input_type"], "document")
        self.assertEqual(headers["Authorization"], "Bearer k")
        self.assertEqual(vecs.shape, (3, 4))
        self.assertEqual([v[0] for v in vecs], [0.0, 1.0, 2.0])  # re-sorted by index
        self.assertEqual(tokens, 30)

    def test_model_token_caps(self) -> None:
        self.assertEqual(es.voyage_max_tokens("voyage-4-lite"), 1_000_000)
        self.assertEqual(es.voyage_max_tokens("voyage-4"), 320_000)
        self.assertEqual(es.voyage_max_tokens("voyage-4-large"), 120_000)


class VoyageMultimodalTest(unittest.TestCase):
    def test_images_then_queries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for i in range(3):
                p = Path(tmp) / f"{i}.jpg"
                p.write_bytes(b"jpegbytes%d" % i)
                paths.append(p)
            calls: list = []
            img, q, _, _, _, extra = eir.run_voyage(
                "voyage-multimodal-3.5",
                paths,
                ["q1", "q2"],
                batch_size=2,
                api_key="k",
                post=fake_post(calls, usage_key="image_pixels"),
            )
        self.assertEqual(img.shape, (3, 4))
        self.assertEqual(q.shape, (2, 4))
        url, payload, _ = calls[0]
        self.assertEqual(url, "https://ai.mongodb.com/v1/multimodalembeddings")
        self.assertEqual(payload["input_type"], "document")
        part = payload["inputs"][0]["content"][0]
        self.assertEqual(part["type"], "image_base64")
        self.assertEqual(
            part["image_base64"],
            "data:image/jpeg;base64," + base64.b64encode(b"jpegbytes0").decode(),
        )
        q_payload = calls[-1][1]
        self.assertEqual(q_payload["input_type"], "query")
        self.assertEqual(
            q_payload["inputs"][0]["content"], [{"type": "text", "text": "q1"}]
        )
        self.assertEqual(extra["api_image_pixels"], 3000)


if __name__ == "__main__":
    unittest.main()
