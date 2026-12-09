"""
Unit tests for Week 8 PDF text/formula extractor and quality filter.
Course: SC203 - Scientific Method (APCS - HCMUS)
Research Group 2: Mathematical Information Retrieval (MathIR)
"""

import importlib.util
import os
import sys
import unittest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

# Load pdf_extractor directly so tests remain runnable even without optional translator deps
def _load_pdf_extractor():
    from src.preprocessing import pdf_extractor
    return pdf_extractor


class TestPDFExtractor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.pe = _load_pdf_extractor()
        except ImportError:
            # Fallback direct load if optional vi_normalizer deps (e.g. deep_translator) are absent
            spec = importlib.util.spec_from_file_location(
                "pdf_extractor_standalone",
                os.path.join(PROJECT_ROOT, "src", "preprocessing", "pdf_extractor.py"),
            )
            # Load sibling modules into a lightweight namespace if needed
            import types
            pkg = types.ModuleType("src.preprocessing")
            pkg.__path__ = [os.path.join(PROJECT_ROOT, "src", "preprocessing")]
            sys.modules.setdefault("src", types.ModuleType("src"))
            sys.modules["src"].__path__ = [os.path.join(PROJECT_ROOT, "src")]
            sys.modules["src.preprocessing"] = pkg
            spec = importlib.util.spec_from_file_location(
                "src.preprocessing.pdf_extractor",
                os.path.join(PROJECT_ROOT, "src", "preprocessing", "pdf_extractor.py"),
            )
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            cls.pe = mod

    def test_assess_page_quality_accepts_clean_pages(self):
        en_page = (
            "2.7 Example We can abbreviate this linear system x + 2y = 4, y − z = 0, "
            "x + 2z = 4 using an augmented matrix and apply Gauss's Method."
        )
        vi_page = (
            "Bài toán 2.24. Cho dãy số {xn} được xác định bởi x0 = a, xn+1 = xn + sin xn. "
            "Chứng minh rằng với mọi số thực a dãy {xn} có giới hạn hữu hạn khi n → +∞."
        )
        self.assertTrue(self.pe.assess_page_quality(en_page, 1).is_usable)
        self.assertTrue(self.pe.assess_page_quality(vi_page, 2).is_usable)

    def test_assess_page_quality_rejects_corrupted_and_scanned(self):
        # 1. Empty / scanned page
        rep_empty = self.pe.assess_page_quality("   \n  ", 1)
        self.assertFalse(rep_empty.is_usable)
        self.assertEqual(rep_empty.reason, "empty_or_scanned")

        # 2. Custom font math corruption (Stewart-style /H9268)
        stewart_bad = (
            "Chapter 6 Inverse Functions /H9262 - 0. Study f sxd - e2x 2ys2/H9268 2 d "
            "and find the asymptotes of the family for /H9268 > 0."
        )
        rep_custom = self.pe.assess_page_quality(stewart_bad, 2)
        self.assertFalse(rep_custom.is_usable)
        self.assertEqual(rep_custom.reason, "custom_math_font_glyphs")

        # 3. MathType PUA corruption
        pua_bad = "Từ công thức dãy ta có \uf028\uf029 \uf02b \uf02d \uf03d \uf028 x + y \uf029 với mọi n >= 1."
        rep_pua = self.pe.assess_page_quality(pua_bad, 3)
        self.assertFalse(rep_pua.is_usable)
        self.assertEqual(rep_pua.reason, "mathtype_pua_corruption")

        # 4. Legacy VNI/TCVN3 garbled Vietnamese
        vni_bad = (
            "THPT chuy¶n Nguy¹n Quang Di¶u p döng b§t ¯ng thùc tr¶n ta chùng minh "
            "÷ñc vn+1 <= vn. Khi â tçn t¤i giîi h¤n lim vn = L."
        )
        rep_vni = self.pe.assess_page_quality(vni_bad, 4)
        self.assertFalse(rep_vni.is_usable)
        self.assertEqual(rep_vni.reason, "legacy_vni_tcvn3_encoding")

        # 5. Doubled character artifact
        dup_bad = "VVaannHHooaa CChhuuyyêênn ddããyy ssốố GGiiảảii ccáácc hhệệ tthhứứcc ttrruuyy hhồồii"
        rep_dup = self.pe.assess_page_quality(dup_bad, 5)
        self.assertFalse(rep_dup.is_usable)
        self.assertEqual(rep_dup.reason, "duplicated_char_artifact")

    def test_normalize_pdf_math_text(self):
        raw = "The ﬁrst diﬀerence: ∀x ∈ ℝ, x ≤ y ⇒ x − y → −∞  1 0 "
        norm = self.pe.normalize_pdf_math_text(raw)
        self.assertIn("first", norm)
        self.assertIn("difference", norm)
        self.assertIn(r"\forall", norm)
        self.assertIn(r"\mathbb{R}", norm)
        self.assertIn(r"\le", norm)
        self.assertIn(r"\to", norm)
        self.assertIn(r"\infty", norm)
        self.assertNotIn("", norm)
        self.assertNotIn("", norm)

    def test_split_page_into_chunks_by_headings(self):
        page_text = (
            "Bài toán 2.1. Cho hàm số f(x) xác định trên R thỏa mãn f((x+y)/2) = (f(x)+f(y))/2.\n"
            "Chứng minh rằng f chuyển cấp số cộng thành cấp số cộng.\n"
            "Bài toán 2.2. Cho dãy số xn+1 = xn + sin(xn) với x0 = a. Tìm lim xn khi n \\to \\infty."
        )
        chunks = self.pe.split_page_into_chunks(page_text, max_chunk_chars=500)
        self.assertEqual(len(chunks), 2)
        self.assertTrue(chunks[0].startswith("Bài toán 2.1."))
        self.assertTrue(chunks[1].startswith("Bài toán 2.2."))


if __name__ == "__main__":
    unittest.main()
