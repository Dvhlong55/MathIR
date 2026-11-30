"""Regression & unit tests for MathIR P0/P1/P2 optimizations."""

import os
import sys
import tempfile
import time
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.preprocessing.vi_normalizer import (
    SQLiteTranslationCache,
    extract_formulas,
    mask_formulas,
    normalize_vi_to_en,
    route_query_for_search,
    verify_latex_integrity,
)
from src.retrieval.structural_gate import (
    compute_ast_overlap,
    evaluate_structural_gate,
)
from src.retrieval.stage1_pipeline import (
    LaTeXBM25Retriever,
    apply_whitening,
    fit_whitening,
    reciprocal_rank_fusion,
)
from src.retrieval.symbolic_verifier import (
    TimeoutSymbolicVerifier,
    VerificationStatus,
    canonicalize_symbols,
    evaluate_pair_core,
    numerical_probe_equal,
)


class TestMathIROptimizations(unittest.TestCase):
    def test_p2_var_placeholders_cache_and_router(self):
        q = r"Tìm giá trị nhỏ nhất của $P = a + \frac{1}{a}$ và $\begin{cases} x > 0 \\ y > 0 \end{cases}$."
        masked, formulas = mask_formulas(q)
        self.assertIn("VAR0", masked)
        self.assertIn("VAR1", masked)
        self.assertEqual(len(formulas), 2)

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "cache.db")
            cache = SQLiteTranslationCache(db_path=db_path)
            out1 = normalize_vi_to_en(q, use_cache=True, offline_only=True, cache=cache)
            self.assertTrue(verify_latex_integrity(q, out1))
            self.assertIn("minimum value", out1.lower())

            # Populate cache manually for disambiguated template and verify offline cache hit
            cache.set("tìm nghiem_so của VAR0", "Find roots of VAR0", backend="test")
            t0 = time.perf_counter()
            out_cached = normalize_vi_to_en(
                r"Tìm nghiệm của $x^2 - 1 = 0$",
                use_cache=True,
                offline_only=True,
                cache=cache,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.assertEqual(out_cached, r"Find roots of $x^2 - 1 = 0$")
            self.assertLess(elapsed_ms, 50.0)

        # Query router: pure LaTeX / <2 words skips translation
        routed_pure, skipped_pure = route_query_for_search(r"$a + \frac{1}{a}$", offline_only=True)
        self.assertTrue(skipped_pure)
        self.assertEqual(routed_pure, r"$a + \frac{1}{a}$")

        routed_short, skipped_short = route_query_for_search(r"Tìm $x^2 - 1$", offline_only=True)
        self.assertTrue(skipped_short)
        self.assertEqual(routed_short, r"$x^2 - 1$")

        routed_long, skipped_long = route_query_for_search(
            r"Giải phương trình $x^2 - 5x + 6 = 0$", offline_only=True
        )
        self.assertFalse(skipped_long)
        self.assertIn("solve the equation", routed_long.lower())
        self.assertEqual(extract_formulas(routed_long), [r"$x^2 - 5x + 6 = 0$"])

    def test_p02_structural_gate_refinements(self):
        # Nested fraction inversion is now caught
        res_nested = evaluate_structural_gate(
            r"\frac{1}{\sqrt{x^2+1}}",
            r"\frac{\sqrt{x^2+1}}{1}",
            lambda_penalty=0.5,
        )
        self.assertLess(res_nested.penalty_factor, 1.0)
        self.assertTrue(any("fraction_inversion" in r for r in res_nested.reasons))

        # Multi-relation query does not trigger false polarity flip
        res_multi = evaluate_structural_gate(
            r"Given $a \ge 2$ and $x < 5$",
            r"a \ge 2",
            lambda_penalty=0.5,
        )
        self.assertEqual(res_multi.penalty_factor, 1.0)
        self.assertEqual(res_multi.reasons, [])

        # Single-relation opposite inequalities still penalized
        res_single = evaluate_structural_gate("x > 0", "x < 0", lambda_penalty=0.5)
        self.assertEqual(res_single.penalty_factor, 0.5)

        # Trig mismatch softened to 0.85 so identities can reach Stage 3
        res_trig = evaluate_structural_gate(r"\tan(x)", r"\frac{\sin(x)}{\cos(x)}", lambda_penalty=0.5)
        self.assertAlmostEqual(res_trig.penalty_factor, 0.85, places=6)

        # AST overlap ignores surrounding English text
        ov = compute_ast_overlap(r"Find the value of $\frac{x}{y}$", r"\frac{x}{y}")
        self.assertAlmostEqual(ov, 1.0, places=6)

    def test_p1_whitening_bm25_and_rrf(self):
        rng = np.random.default_rng(7)
        vecs = rng.normal(size=(64, 32)).astype(np.float32) + 3.0  # anisotropic shift
        mu, w = fit_whitening(vecs, n_components=16)
        whitened = apply_whitening(vecs, mu, w)
        self.assertEqual(whitened.shape, (64, 16))
        norms = np.linalg.norm(whitened, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-5)

        bm25 = LaTeXBM25Retriever()
        bm25.index([
            {"doc_id": "d1", "latex": r"a + \frac{1}{a}"},
            {"doc_id": "d2", "latex": r"\int_0^1 x^2 dx"},
            {"doc_id": "d3", "latex": r"\sin^2 x + \cos^2 x = 1"},
        ])
        hits = bm25.search(r"a + \frac{1}{a}", k=3)
        self.assertEqual(hits[0][0], "d1")

        fused = reciprocal_rank_fusion([["d2", "d1", "d3"], ["d1", "d3", "d2"]], k=60)
        self.assertEqual(fused[0][0], "d1")

    def test_p03_sympy_alpha_renaming_probing_and_batch_pool(self):
        import sympy as sp

        # Alpha-renaming works for disjoint variable names, but keeps same-symbol inversions distinct
        res_alpha = evaluate_pair_core(r"a + \frac{1}{a}", r"x + \frac{1}{x}")
        self.assertEqual(res_alpha.status, VerificationStatus.EQUIV_PROVEN)

        res_inv = evaluate_pair_core(r"\frac{x}{y}", r"\frac{y}{x}")
        self.assertEqual(res_inv.status, VerificationStatus.NOT_EQUIV)

        res_trig = evaluate_pair_core(r"\sin^2(x) + \cos^2(x)", "1")
        self.assertEqual(res_trig.status, VerificationStatus.EQUIV_PROVEN)

        x = sp.Symbol("x")
        self.assertFalse(numerical_probe_equal((x + 1) ** 2, x ** 2 + 1))
        ea, eb, ok = canonicalize_symbols(sp.Symbol("a") + 1, sp.Symbol("x") + 1)
        self.assertTrue(ok)
        self.assertEqual(ea - eb, 0)

        with TimeoutSymbolicVerifier(timeout_seconds=0.25, num_workers=4) as verifier:
            batch = verifier.verify_pairs_batch([
                (r"a + \frac{1}{a}", r"x + \frac{1}{x}"),
                (r"\frac{x}{y}", r"\frac{y}{x}"),
                ("1 + 2 + ... + n", r"\frac{n(n+1)}{2}"),
                ("(x + y + z + w + t + 1)**14", "((x + y + z + w + t)**2 + 2*(x + y + z + w + t) + 1)**7"),
                ("x > 0", "0 < x"),
            ])
            self.assertEqual(batch[0].status, VerificationStatus.EQUIV_PROVEN)
            self.assertEqual(batch[1].status, VerificationStatus.NOT_EQUIV)
            self.assertEqual(batch[2].status, VerificationStatus.UNSUPPORTED_SYNTAX)
            self.assertEqual(batch[3].status, VerificationStatus.TIMEOUT)
            self.assertEqual(batch[4].status, VerificationStatus.EQUIV_PROVEN)
            # Worker recovers after timeout
            self.assertEqual(
                verifier.verify_pair("(a+b)^2", "x^2 + 2*x*y + y^2").status,
                VerificationStatus.EQUIV_PROVEN,
            )


if __name__ == "__main__":
    unittest.main()
