#!/usr/bin/env python3
"""
Build embeddings (corpus_vecs.npy) + FAISS index and test search on extracted PDF textbooks.
Course: SC203 - Scientific Method (APCS - HCMUS)
Research Group 2: Mathematical Information Retrieval (MathIR) — Week 8

Modes:
  - `auto`    : Uses MathBERT + FAISS if `torch`, `transformers`, `faiss`, `numpy` are available;
                otherwise falls back cleanly to pure-Python BM25 + Stage 2 Structural Gate.
  - `faiss`   : Builds `corpus_vecs.npy` + `pdf_faiss.index` + `pdf_faiss_meta.json` using MathBERT + FAISS.
  - `lexical` : Pure-Python BM25 + Stage 2 Structural Gate search (zero GPU/native dependencies).

Usage:
    python scripts/build_pdf_index.py --corpus data/processed/pdf_formulas.jsonl --out_dir data/processed
    python scripts/build_pdf_index.py --corpus data/processed/pdf_formulas.jsonl --query "permutation matrix identity"
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)


DEFAULT_TEST_QUERIES = [
    "linearly independent vector space subset",
    "permutation matrix identity rows",
    "reduced echelon form Gauss method linear system",
    "phương trình đặc trưng sai phân tuyến tính",
    "dãy số giới hạn hữu hạn sin xn",
]

TOKEN_SPLIT_RE = re.compile(r"\\[a-zA-Z]+|[0-9]+(?:\.[0-9]+)?|[a-zA-ZÀ-ỹ0-9_]+|[=<>+\-*/^]")


def load_pdf_corpus(corpus_path: str) -> List[Dict[str, Any]]:
    """Loads extracted PDF chunks from a JSONL file."""
    records: List[Dict[str, Any]] = []
    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if item.get("doc_id") and item.get("latex"):
                records.append(item)
    return records


def tokenize_math_text(text: str) -> List[str]:
    """Tokenizes mixed English/Vietnamese text and LaTeX macros into lowercase search terms."""
    if not text:
        return []
    return [tok.lower() for tok in TOKEN_SPLIT_RE.findall(text)]


class LightweightPDFBM25:
    """Pure-Python BM25 retriever over PDF math chunks (fast fallback & hybrid companion)."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.records: List[Dict[str, Any]] = []
        self.doc_lens: List[int] = []
        self.avg_dl: float = 0.0
        self.df: Counter = Counter()
        self.postings: Dict[str, List[Tuple[int, int]]] = defaultdict(list)

    def build(self, records: Sequence[Dict[str, Any]]) -> None:
        self.records = list(records)
        self.doc_lens = []
        self.df = Counter()
        self.postings = defaultdict(list)

        for idx, rec in enumerate(self.records):
            tokens = tokenize_math_text(rec.get("latex", ""))
            self.doc_lens.append(len(tokens))
            tf = Counter(tokens)
            for term, count in tf.items():
                self.df[term] += 1
                self.postings[term].append((idx, count))

        self.avg_dl = sum(self.doc_lens) / max(1, len(self.doc_lens))

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        if not self.records:
            return []
        q_tokens = tokenize_math_text(query)
        if not q_tokens:
            return []

        n_docs = len(self.records)
        scores: Dict[int, float] = defaultdict(float)

        for term in set(q_tokens):
            df = self.df.get(term, 0)
            if df == 0:
                continue
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for doc_idx, tf in self.postings[term]:
                dl = self.doc_lens[doc_idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / max(1e-9, self.avg_dl)))
                scores[doc_idx] += idf * ((tf * (self.k1 + 1.0)) / denom)

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        results: List[Dict[str, Any]] = []
        for rank, (doc_idx, raw_score) in enumerate(ranked, start=1):
            rec = self.records[doc_idx]
            results.append(
                {
                    "rank": rank,
                    "doc_id": rec["doc_id"],
                    "score": round(float(raw_score), 4),
                    "latex": rec["latex"],
                    "source_file": rec.get("source_file", ""),
                    "page": rec.get("page", 0),
                }
            )
        return results


def _load_structural_gate_module():
    """Loads `structural_gate.py` directly without triggering eager FAISS/torch package imports."""
    spec = importlib.util.spec_from_file_location(
        "structural_gate_standalone",
        os.path.join(PROJECT_ROOT, "src", "retrieval", "structural_gate.py"),
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _has_faiss_stack() -> bool:
    for pkg in ("numpy", "torch", "transformers", "faiss"):
        if importlib.util.find_spec(pkg) is None:
            return False
    return True


def build_and_search_faiss(
    records: List[Dict[str, Any]],
    out_dir: str,
    vecs_name: str,
    index_name: str,
    meta_name: str,
    queries: Sequence[str],
    top_k: int = 5,
    batch_size: int = 64,
) -> Dict[str, Any]:
    """Encodes PDF corpus with MathBERT, saves `corpus_vecs.npy` + FAISS index, and tests search."""
    import numpy as np
    from src.preprocessing.vi_normalizer import route_query_for_search
    from src.retrieval.faiss_index import MathFAISSIndex
    from src.retrieval.hybrid_pipeline import CandidateItem, HybridMathIRPipeline
    from src.retrieval.stage1_pipeline import MathBERTEmbedder, encode_resilient_query

    os.makedirs(out_dir, exist_ok=True)
    vecs_path = os.path.join(out_dir, vecs_name)
    index_path = os.path.join(out_dir, index_name)
    meta_path = os.path.join(out_dir, meta_name)

    t0 = time.perf_counter()
    embedder = MathBERTEmbedder()
    texts = [rec["latex"] for rec in records]

    if os.path.exists(vecs_path):
        print(f"[+] Loading cached embeddings: {vecs_path}")
        corpus_vecs = np.load(vecs_path)
        if corpus_vecs.shape[0] != len(records):
            print("[!] Cached vector count mismatch — regenerating embeddings...")
            corpus_vecs = np.vstack(
                [embedder.encode(texts[i : i + batch_size]) for i in range(0, len(texts), batch_size)]
            )
            np.save(vecs_path, corpus_vecs)
    else:
        print(f"[+] Encoding {len(records):,} PDF chunks with MathBERT (batch_size={batch_size})...")
        corpus_vecs = np.vstack(
            [embedder.encode(texts[i : i + batch_size]) for i in range(0, len(texts), batch_size)]
        )
        np.save(vecs_path, corpus_vecs)
        print(f"[+] Saved embeddings -> {vecs_path} (shape={corpus_vecs.shape})")

    metadata = [
        {
            "idx": i,
            "doc_id": rec["doc_id"],
            "formula": rec["latex"],
            "text": rec.get("text", rec["latex"]),
            "source_file": rec.get("source_file", ""),
            "page": rec.get("page", 0),
        }
        for i, rec in enumerate(records)
    ]

    faiss_index = MathFAISSIndex(dim=int(corpus_vecs.shape[1]))
    faiss_index.build(corpus_vecs, metadata)
    faiss_index.save(index_path, meta_path)
    build_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[+] Saved FAISS index -> {index_path} & metadata -> {meta_path} ({build_ms:.1f} ms)")

    pipeline = HybridMathIRPipeline(lambda_penalty=0.5, cas_boost=0.25, use_stage2=True, use_stage3=False)
    query_outputs = []

    for q in queries:
        tq = time.perf_counter()
        norm_q, _ = route_query_for_search(q)
        q_vec = encode_resilient_query(embedder, norm_q, alpha=0.25)
        raw_hits = faiss_index.search(q_vec, k=max(20, top_k))

        cands = [
            CandidateItem(doc_id=h["doc_id"], text=h["formula"], neural_score=float(h["score"]))
            for h in raw_hits
        ]
        reranked = pipeline.rerank(norm_q, cands)[:top_k]
        elapsed_ms = (time.perf_counter() - tq) * 1000.0

        hits_out = [
            {
                "rank": idx,
                "doc_id": c.doc_id,
                "neural_score": round(c.neural_score, 4),
                "final_score": round(c.final_score, 4),
                "gate_reasons": c.gate_reasons,
                "snippet": c.text[:140],
            }
            for idx, c in enumerate(reranked, start=1)
        ]
        query_outputs.append({"query": q, "normalized_query": norm_q, "latency_ms": round(elapsed_ms, 2), "hits": hits_out})

    return {
        "mode": "faiss",
        "corpus_size": len(records),
        "build_ms": round(build_ms, 2),
        "artifacts": {"vecs": vecs_path, "faiss_index": index_path, "faiss_meta": meta_path},
        "queries": query_outputs,
    }


def build_and_search_lexical(
    records: List[Dict[str, Any]],
    queries: Sequence[str],
    top_k: int = 5,
) -> Dict[str, Any]:
    """Pure-Python BM25 + Stage 2 Structural Gate search over extracted PDF chunks."""
    t0 = time.perf_counter()
    bm25 = LightweightPDFBM25()
    bm25.build(records)
    build_ms = (time.perf_counter() - t0) * 1000.0

    sg = _load_structural_gate_module()
    query_outputs = []

    for q in queries:
        tq = time.perf_counter()
        raw_hits = bm25.search(q, top_k=max(20, top_k))
        scored = []
        for h in raw_hits:
            gate = sg.evaluate_structural_gate(q, h["latex"], lambda_penalty=0.5)
            final_score = round(h["score"] * gate.penalty_factor, 4)
            scored.append(
                {
                    "doc_id": h["doc_id"],
                    "bm25_score": h["score"],
                    "final_score": final_score,
                    "gate_reasons": gate.reasons,
                    "snippet": h["latex"][:140],
                }
            )
        scored.sort(key=lambda x: x["final_score"], reverse=True)
        for rank, item in enumerate(scored[:top_k], start=1):
            item["rank"] = rank
        elapsed_ms = (time.perf_counter() - tq) * 1000.0
        query_outputs.append({"query": q, "latency_ms": round(elapsed_ms, 2), "hits": scored[:top_k]})

    return {
        "mode": "lexical_bm25_stage2",
        "corpus_size": len(records),
        "build_ms": round(build_ms, 2),
        "queries": query_outputs,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build PDF vector/FAISS index and test MathIR search.")
    parser.add_argument(
        "--corpus",
        type=str,
        default=os.path.join("data", "processed", "pdf_formulas.jsonl"),
        help="Path to pdf_formulas.jsonl generated by extract_pdf_formulas.py.",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default=os.path.join("data", "processed"),
        help="Directory to write corpus_vecs.npy and FAISS index files.",
    )
    parser.add_argument(
        "--vecs_name",
        type=str,
        default="pdf_corpus_vecs.npy",
        help="Filename for saved MathBERT numpy embeddings (e.g., corpus_vecs.npy or pdf_corpus_vecs.npy).",
    )
    parser.add_argument(
        "--index_name",
        type=str,
        default="pdf_faiss.index",
        help="Filename for saved FAISS index binary.",
    )
    parser.add_argument(
        "--meta_name",
        type=str,
        default="pdf_faiss_meta.json",
        help="Filename for saved FAISS metadata JSON.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="auto",
        choices=["auto", "faiss", "lexical"],
        help="Indexing backend: 'auto' (prefers FAISS+MathBERT), 'faiss', or 'lexical' (pure Python).",
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Optional single query string to test (defaults to built-in 5 bilingual textbook queries).",
    )
    parser.add_argument("--top_k", type=int, default=3, help="Number of results to display per query.")
    parser.add_argument("--batch_size", type=int, default=64, help="MathBERT encoding batch size.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    corpus_path = args.corpus if os.path.isabs(args.corpus) else os.path.join(PROJECT_ROOT, args.corpus)
    out_dir = args.out_dir if os.path.isabs(args.out_dir) else os.path.join(PROJECT_ROOT, args.out_dir)

    if not os.path.exists(corpus_path):
        print(f"[!] Corpus file not found: {corpus_path}")
        print("    Run `python scripts/extract_pdf_formulas.py --pdf_dir <dir>` first.")
        sys.exit(1)

    records = load_pdf_corpus(corpus_path)
    queries = [args.query] if args.query else DEFAULT_TEST_QUERIES

    use_faiss = args.mode == "faiss" or (args.mode == "auto" and _has_faiss_stack())

    print("=" * 72)
    print("  MathIR Week 8 — PDF Textbook Index Builder & Search Verification")
    print(f"  Corpus : {corpus_path} ({len(records):,} chunks)")
    print(f"  Mode   : {'MathBERT + FAISS' if use_faiss else 'Pure-Python BM25 + Stage 2 Gate (fallback)'}")
    print("=" * 72)

    if use_faiss:
        report = build_and_search_faiss(
            records=records,
            out_dir=out_dir,
            vecs_name=args.vecs_name,
            index_name=args.index_name,
            meta_name=args.meta_name,
            queries=queries,
            top_k=args.top_k,
            batch_size=args.batch_size,
        )
    else:
        if args.mode == "auto":
            print("[i] torch/transformers/faiss not installed in current env; running pure-Python BM25 + Stage 2 verification.")
        report = build_and_search_lexical(records=records, queries=queries, top_k=args.top_k)

    for q_res in report["queries"]:
        print(f"\nQuery: {q_res['query']}  ({q_res['latency_ms']} ms)")
        for hit in q_res["hits"]:
            print(f"  #{hit['rank']} [{hit['doc_id']}] score={hit['final_score']} | {hit['snippet']}")

    report_path = os.path.join(out_dir, "pdf_search_test_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n[+] Saved search test report -> {report_path}")


if __name__ == "__main__":
    main()
