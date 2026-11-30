import math
import os
import sys
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

# Cho phép chạy trực tiếp file này (python src/retrieval/stage1_pipeline.py)
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.preprocessing.vi_normalizer import (
    LATEX_PATTERN,
    extract_formulas,
    normalize_vi_to_en,
    route_query_for_search,
)
from src.representation.tree_parser import tokenize_latex
from src.retrieval.faiss_index import MathFAISSIndex


class MathBERTEmbedder:
    """Bộ trích xuất vector 768 chiều đã chuẩn hóa L2 từ mô hình MathBERT."""

    def __init__(self, model_name: str = "tbs17/MathBERT"):
        import torch
        from transformers import AutoModel, AutoTokenizer

        # Ưu tiên load từ baselines/mathbert nếu có sẵn cục bộ
        local_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "baselines", "mathbert")
        path = local_path if os.path.isdir(local_path) else model_name
        self._torch: Any = torch
        self.tokenizer: Any = AutoTokenizer.from_pretrained(path)
        self.model: Any = AutoModel.from_pretrained(path)
        self.model.eval()

    def encode(self, text: Union[str, Sequence[str]]) -> np.ndarray:
        torch = self._torch
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        )
        with torch.no_grad():
            outputs = self.model(**inputs)

        # Mean pooling có xét attention_mask
        attention_mask = inputs["attention_mask"].unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
        sum_embeddings = torch.sum(outputs.last_hidden_state * attention_mask, dim=1)
        sum_mask = torch.clamp(attention_mask.sum(dim=1), min=1e-9)
        vec = (sum_embeddings / sum_mask).cpu().numpy().astype("float32")

        # Chuẩn hóa L2
        norm = np.linalg.norm(vec, axis=1, keepdims=True)
        vec = vec / np.clip(norm, 1e-12, None)
        return vec


def strip_latex_delimiters(formula: str) -> str:
    """Gỡ dấu bao $, $$, \\(...\\), \\[...\\] để khớp định dạng thuần LaTeX trong corpus_vecs.npy."""
    s = formula.strip()
    if s.startswith("$$") and s.endswith("$$") and len(s) > 4:
        return s[2:-2].strip()
    if s.startswith("$") and s.endswith("$") and len(s) > 2:
        return s[1:-1].strip()
    if s.startswith(r"\(") and s.endswith(r"\)") and len(s) > 4:
        return s[2:-2].strip()
    if s.startswith(r"\[") and s.endswith(r"\]") and len(s) > 4:
        return s[2:-2].strip()
    return s


def encode_resilient_query(
    embedder: MathBERTEmbedder,
    normalized_query: str,
    formulas: Optional[List[str]] = None,
    alpha: float = 0.70,
) -> np.ndarray:
    """Kỹ thuật Neo Vector Công Thức (Formula-Anchored Embedding):
    Kết hợp vector toàn câu (alpha) và vector thuần công thức LaTeX (1 - alpha).
    Dùng extract_formulas() để bắt nguyên khối kể cả \\begin{env}...\\end{env}.
    """
    if formulas is None:
        formulas = extract_formulas(normalized_query)
    if not formulas:
        return embedder.encode(strip_latex_delimiters(normalized_query))

    formulas_joined = " ".join(strip_latex_delimiters(f) for f in formulas)
    vec_math = embedder.encode(formulas_joined)

    # Nếu không có lời văn ngoài công thức, trả thẳng vector thuần LaTeX để khớp miền corpus
    text_only = LATEX_PATTERN.sub("", normalized_query).strip()
    if not text_only:
        return vec_math

    # Nếu phần lời văn quá ít (< 2 từ), neo mạnh về công thức
    if len(text_only.split()) < 2:
        alpha = min(alpha, 0.50)

    vec_full = embedder.encode(normalized_query)
    combined = alpha * vec_full + (1.0 - alpha) * vec_math
    norm = np.linalg.norm(combined, axis=1, keepdims=True)
    return (combined / np.clip(norm, 1e-12, None)).astype("float32")


def fit_whitening(vecs: np.ndarray, n_components: int = 256) -> Tuple[np.ndarray, np.ndarray]:
    """Tính tham số BERT-Whitening (mu, W) qua SVD để khử anisotropy không gian MathBERT."""
    arr = np.asarray(vecs, dtype=np.float64)
    mu = arr.mean(axis=0, keepdims=True)
    centered = arr - mu
    cov = np.cov(centered, rowvar=False)
    u, s, _ = np.linalg.svd(cov)
    k = min(int(n_components), u.shape[1])
    W = u[:, :k] @ np.diag(1.0 / np.sqrt(np.maximum(s[:k], 0.0) + 1e-8))
    return mu.astype(np.float32), W.astype(np.float32)


def apply_whitening(vecs: np.ndarray, mu: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Biến đổi vector qua BERT-Whitening và chuẩn hóa L2."""
    arr = np.asarray(vecs, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    out = (arr - mu) @ W
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    return (out / np.maximum(norms, 1e-12)).astype(np.float32)


class LaTeXBM25Retriever:
    """Kênh tìm kiếm từ khóa/ký hiệu LaTeX BM25 (không cần dependency ngoài)."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_ids: List[str] = []
        self.doc_lens: List[int] = []
        self.avg_dl: float = 1.0
        self.idf: Dict[str, float] = {}
        self.postings: Dict[str, List[Tuple[int, int]]] = defaultdict(list)

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        blocks = extract_formulas(text)
        target = " ".join(blocks) if blocks else text
        return tokenize_latex(target)

    def index(self, items: Sequence[Dict[str, Any]]) -> None:
        self.doc_ids = []
        self.doc_lens = []
        self.postings.clear()
        df: Counter = Counter()

        for idx, item in enumerate(items):
            doc_id = str(item.get("doc_id", f"doc_{idx:04d}"))
            formula = str(item.get("latex", item.get("formula", "")))
            toks = self._tokenize(formula)
            self.doc_ids.append(doc_id)
            self.doc_lens.append(len(toks))
            tf = Counter(toks)
            for tok, cnt in tf.items():
                self.postings[tok].append((idx, cnt))
                df[tok] += 1

        n_docs = len(self.doc_ids)
        self.avg_dl = (sum(self.doc_lens) / n_docs) if n_docs > 0 else 1.0
        self.idf = {
            tok: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for tok, freq in df.items()
        }

    def search(self, query: str, k: int = 50) -> List[Tuple[str, float]]:
        q_toks = self._tokenize(query)
        if not q_toks or not self.doc_ids:
            return []

        scores: Dict[int, float] = defaultdict(float)
        avg_dl = self.avg_dl or 1.0
        for tok in q_toks:
            idf = self.idf.get(tok)
            if idf is None:
                continue
            for doc_idx, tf in self.postings[tok]:
                dl = self.doc_lens[doc_idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avg_dl))
                scores[doc_idx] += idf * (tf * (self.k1 + 1.0)) / (denom or 1.0)

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]
        return [(self.doc_ids[idx], round(score, 6)) for idx, score in ranked]


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[str]],
    k: int = 60,
    weights: Optional[Sequence[float]] = None,
) -> List[Tuple[str, float]]:
    """Hợp nhất các danh sách ứng viên theo Reciprocal Rank Fusion (RRF có trọng số tùy chọn)."""
    scores: Dict[str, float] = {}
    if weights is None:
        weights = [1.0] * len(ranked_lists)
    for weight, ranked_docs in zip(weights, ranked_lists):
        if weight <= 0:
            continue
        for rank, doc_id in enumerate(ranked_docs, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + float(weight) / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


class Stage1RetrievalPipeline:
    """Pipeline Tầng 1 hoàn chỉnh: Câu hỏi tiếng Việt -> Dịch bảo toàn LaTeX -> MathBERT -> Top-100 FAISS."""

    def __init__(self, index_path: str, meta_path: str, model_name: str = "tbs17/MathBERT"):
        self.embedder = MathBERTEmbedder(model_name=model_name)
        self.faiss_index = MathFAISSIndex(dim=768)
        self.faiss_index.load(index_path, meta_path)

    def retrieve_top_k(
        self,
        raw_vi_query: str,
        k: int = 100,
        resilient: bool = True,
        alpha: float = 0.20,
    ) -> Dict[str, Any]:
        normalized_en_query, skipped_nmt = route_query_for_search(raw_vi_query)
        if skipped_nmt:
            bare = " ".join(strip_latex_delimiters(f) for f in extract_formulas(normalized_en_query)) or strip_latex_delimiters(normalized_en_query)
            query_vec = self.embedder.encode(bare)
        elif resilient:
            query_vec = encode_resilient_query(self.embedder, normalized_en_query, alpha=alpha)
        else:
            query_vec = self.embedder.encode(normalized_en_query)
        candidates = self.faiss_index.search(query_vec, k=k)
        return {
            "raw_query": raw_vi_query,
            "normalized_query": normalized_en_query,
            "skipped_translation": skipped_nmt,
            "candidates": candidates,
        }
