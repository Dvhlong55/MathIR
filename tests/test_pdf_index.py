"""
Unit tests for Week 8 PDF index builder and search verification runner.
Course: SC203 - Scientific Method (APCS - HCMUS)
Research Group 2: Mathematical Information Retrieval (MathIR)
"""

import json
import os
import sys
import tempfile
import unittest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from scripts.build_pdf_index import (
    LightweightPDFBM25,
    build_and_search_lexical,
    load_pdf_corpus,
    tokenize_math_text,
)


class TestPDFIndexAndSearch(unittest.TestCase):
    def setUp(self):
        self.sample_records = [
            {
                "doc_id": "Hefferon.pdf#page=251#c1",
                "source_file": "Hefferon.pdf",
                "page": 251,
                "latex": "3.14 Definition A permutation matrix is square and is all 0s except for a single 1 in each row and column.",
            },
            {
                "doc_id": "Hefferon.pdf#page=121#c1",
                "source_file": "Hefferon.pdf",
                "page": 121,
                "latex": "1.31 Show that if {x, y, z} is linearly independent then so are all of its proper subsets.",
            },
            {
                "doc_id": "Day so (1).PDF#page=31#c1",
                "source_file": "Day so (1).PDF",
                "page": 31,
                "latex": "Định lý 1.13. Nếu \\lambda là nghiệm bội r của phương trình đặc trưng x^k - a_1 x^{k-1} = 0 thì dãy thỏa mãn phương trình sai phân.",
            },
            {
                "doc_id": "Day so (2).pdf#page=45#c1",
                "source_file": "Day so (2).pdf",
                "page": 45,
                "latex": "Bài toán 2.24. Cho dãy số {x_n} xác định bởi x_{n+1} = x_n + \\sin(x_n). Chứng minh dãy có giới hạn hữu hạn.",
            },
        ]

    def test_load_pdf_corpus_jsonl(self):
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as tmp:
            for rec in self.sample_records:
                tmp.write(json.dumps(rec, ensure_ascii=False) + "\n")
            tmp_path = tmp.name

        try:
            loaded = load_pdf_corpus(tmp_path)
            self.assertEqual(len(loaded), 4)
            self.assertEqual(loaded[0]["doc_id"], "Hefferon.pdf#page=251#c1")
        finally:
            os.remove(tmp_path)

    def test_tokenize_math_text(self):
        toks = tokenize_math_text(r"Định lý: \lambda > 0 và \sin(x)")
        self.assertIn(r"\lambda", toks)
        self.assertIn(r"\sin", toks)
        self.assertIn(">", toks)
        self.assertIn("định", toks)

    def test_bilingual_pdf_search_ranking(self):
        bm25 = LightweightPDFBM25()
        bm25.build(self.sample_records)

        en_hits = bm25.search("permutation matrix row column", top_k=2)
        self.assertGreater(len(en_hits), 0)
        self.assertEqual(en_hits[0]["doc_id"], "Hefferon.pdf#page=251#c1")

        vi_hits = bm25.search("phương trình đặc trưng sai phân", top_k=2)
        self.assertGreater(len(vi_hits), 0)
        self.assertEqual(vi_hits[0]["doc_id"], "Day so (1).PDF#page=31#c1")

    def test_build_and_search_lexical_with_stage2_gate(self):
        report = build_and_search_lexical(
            self.sample_records,
            queries=["linearly independent subset", "giới hạn hữu hạn sin"],
            top_k=2,
        )
        self.assertEqual(report["corpus_size"], 4)
        self.assertEqual(len(report["queries"]), 2)
        self.assertEqual(report["queries"][0]["hits"][0]["doc_id"], "Hefferon.pdf#page=121#c1")
        self.assertEqual(report["queries"][1]["hits"][0]["doc_id"], "Day so (2).pdf#page=45#c1")


if __name__ == "__main__":
    unittest.main()
