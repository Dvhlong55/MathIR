#!/usr/bin/env python3
"""
Lightweight CORS-enabled REST API Server for MathIR Hybrid Search.
Ready to integrate with smp-math.com or local PDF/exam banks.

Usage:
    python scripts/api_server.py --port 8080
Endpoint:
    POST /search  {"query": "Cho x > 0, tìm ...", "top_k": 10}
    GET  /health
"""

import argparse
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Dict, List

import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from src.preprocessing.vi_normalizer import extract_formulas, route_query_for_search
from src.retrieval.faiss_index import MathFAISSIndex
from src.retrieval.hybrid_pipeline import CandidateItem, HybridMathIRPipeline
from src.retrieval.stage1_pipeline import (
    LaTeXBM25Retriever,
    MathBERTEmbedder,
    apply_whitening,
    encode_resilient_query,
    fit_whitening,
    reciprocal_rank_fusion,
    strip_latex_delimiters,
)
from src.retrieval.symbolic_verifier import TimeoutSymbolicVerifier, VerificationStatus
from src.retrieval.tangent_retriever import TangentBaseline


def load_jsonl(path: str) -> List[dict]:
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


class MathIRSearchEngine:
    def __init__(
        self,
        data_dir: str,
        whitening_dim: int = 0,
        num_sympy_workers: int = 4,
        corpus_file: str = "corpus_formulas.jsonl",
        vecs_file: str = "corpus_vecs.npy",
    ):
        corpus_path = os.path.join(data_dir, corpus_file)
        vecs_cache = os.path.join(data_dir, vecs_file)

        self.corpus = load_jsonl(corpus_path)
        self.embedder = MathBERTEmbedder()

        if os.path.exists(vecs_cache):
            corpus_vecs = np.load(vecs_cache)
        else:
            texts = [item["latex"] for item in self.corpus]
            corpus_vecs = np.vstack(
                [self.embedder.encode(texts[i : i + 64]) for i in range(0, len(texts), 64)]
            )
            np.save(vecs_cache, corpus_vecs)

        self.whitening_mu = None
        self.whitening_w = None
        if whitening_dim > 0:
            mu_path = os.path.join(data_dir, f"whitening_mu_{whitening_dim}.npy")
            w_path = os.path.join(data_dir, f"whitening_w_{whitening_dim}.npy")
            if os.path.exists(mu_path) and os.path.exists(w_path):
                self.whitening_mu = np.load(mu_path)
                self.whitening_w = np.load(w_path)
            else:
                self.whitening_mu, self.whitening_w = fit_whitening(corpus_vecs, n_components=whitening_dim)
                np.save(mu_path, self.whitening_mu)
                np.save(w_path, self.whitening_w)
            corpus_vecs = apply_whitening(corpus_vecs, self.whitening_mu, self.whitening_w)

        # Normalize once for exact cosine lookup of sparse-only hits
        norms = np.linalg.norm(corpus_vecs, axis=1, keepdims=True)
        self.corpus_vecs = (corpus_vecs / np.clip(norms, 1e-12, None)).astype(np.float32)
        self.doc_idx_map: Dict[str, int] = {
            str(item["doc_id"]): i for i, item in enumerate(self.corpus)
        }

        self.index = MathFAISSIndex(dim=self.corpus_vecs.shape[1])
        self.index.build(
            self.corpus_vecs,
            [
                {"idx": i, "doc_id": item["doc_id"], "formula": item["latex"]}
                for i, item in enumerate(self.corpus)
            ],
        )

        # Stage 1 sparse/structural channels for Hybrid RRF
        self.tangent = TangentBaseline(use_ted=False)
        self.tangent.index_corpus(self.corpus)
        self.bm25 = LaTeXBM25Retriever()
        self.bm25.index(self.corpus)

        self.pipeline = HybridMathIRPipeline(
            lambda_penalty=0.5,
            cas_boost=0.25,
            trig_penalty=0.85,
            compute_ast=True,
        )
        self.verifier = TimeoutSymbolicVerifier(
            timeout_seconds=0.5,
            num_workers=num_sympy_workers,
        )

    def search(self, query: str, top_k: int = 10) -> Dict:
        t_start = time.perf_counter()

        # 0. Query Router + Cached Translation
        t0 = time.perf_counter()
        norm_query, skipped_translation = route_query_for_search(query)
        t_translate = (time.perf_counter() - t0) * 1000.0

        # 1. Stage 1: Hybrid Retrieval (Dense FAISS + Tangent-CFT + BM25) via RRF
        t1 = time.perf_counter()
        if skipped_translation:
            bare_latex = " ".join(strip_latex_delimiters(f) for f in extract_formulas(norm_query)) or strip_latex_delimiters(norm_query)
            q_vec = self.embedder.encode([bare_latex])
        else:
            q_vec = encode_resilient_query(self.embedder, norm_query, alpha=0.20)
        if self.whitening_mu is not None and self.whitening_w is not None:
            q_vec = apply_whitening(q_vec, self.whitening_mu, self.whitening_w)

        pool_k = max(top_k, 50)
        dense_hits = self.index.search(q_vec, k=pool_k)
        dense_ids = [h["doc_id"] for h in dense_hits]
        dense_score_map = {h["doc_id"]: float(h["score"]) for h in dense_hits}

        formulas_in_q = extract_formulas(norm_query)
        struct_query = " ".join(formulas_in_q) if formulas_in_q else norm_query
        tangent_hits = self.tangent.retrieve(struct_query, top_k=pool_k)
        tangent_ids = [h["doc_id"] for h in tangent_hits]
        bm25_hits = self.bm25.search(struct_query, k=pool_k)
        bm25_ids = [doc_id for doc_id, _ in bm25_hits]

        fused = reciprocal_rank_fusion(
            [dense_ids, tangent_ids, bm25_ids],
            k=60,
            weights=[1.0, 0.8, 0.2],
        )[:pool_k]

        candidates: List[CandidateItem] = []
        for doc_id, _rrf_score in fused:
            idx = self.doc_idx_map.get(doc_id)
            if idx is None:
                continue
            n_score = dense_score_map.get(doc_id)
            if n_score is None:
                n_score = float(np.dot(q_vec[0], self.corpus_vecs[idx]))
            candidates.append(
                CandidateItem(
                    doc_id=doc_id,
                    text=self.corpus[idx]["latex"],
                    neural_score=n_score,
                )
            )
        t_stage1 = (time.perf_counter() - t1) * 1000.0

        # 2. Stage 2 BEFORE Stage 3: Structural Penalty Gate + AST Overlap on all pool_k
        t2 = time.perf_counter()
        for cand in candidates:
            self.pipeline.score_stage12(norm_query, cand)
        candidates.sort(key=lambda c: c.final_score, reverse=True)
        t_stage2 = (time.perf_counter() - t2) * 1000.0

        # 3. Stage 3: Parallel SymPy CAS verification on Top-10 Stage 2 winners
        t3 = time.perf_counter()
        top_verify = candidates[:10]
        if top_verify:
            ver_results = self.verifier.verify_pairs_batch(
                [(norm_query, c.text) for c in top_verify]
            )
            for cand, vres in zip(top_verify, ver_results):
                is_eq = vres.status == VerificationStatus.EQUIV_PROVEN
                cand.cas_equivalent = is_eq
                if is_eq:
                    cand.final_score = min(1.0, cand.final_score + self.pipeline.cas_boost)
        candidates.sort(key=lambda c: c.final_score, reverse=True)
        t_stage3 = (time.perf_counter() - t3) * 1000.0

        ranked = candidates[:top_k]
        total_ms = (time.perf_counter() - t_start) * 1000.0
        return {
            "query": query,
            "normalized_query": norm_query,
            "skipped_translation": skipped_translation,
            "latency_ms": {
                "translate": round(t_translate, 2),
                "stage1": round(t_stage1, 2),
                "stage2": round(t_stage2, 2),
                "stage3": round(t_stage3, 2),
                "total": round(total_ms, 2),
            },
            "results": [
                {
                    "doc_id": c.doc_id,
                    "latex": c.text,
                    "neural_score": round(c.neural_score, 4),
                    "final_score": round(c.final_score, 4),
                    "gate_reasons": c.gate_reasons,
                    "cas_equivalent": c.cas_equivalent,
                }
                for c in ranked
            ],
        }


ENGINE: MathIRSearchEngine = None  # type: ignore


class APIHandler(BaseHTTPRequestHandler):
    def _send_json(self, code: int, payload: Dict):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self._send_json(200, {"status": "ok"})

    def do_GET(self):
        if self.path == "/health":
            self._send_json(200, {"status": "ok", "corpus_size": len(ENGINE.corpus)})
        else:
            self._send_json(404, {"error": "Not found"})

    def do_POST(self):
        if self.path != "/search":
            self._send_json(404, {"error": "Not found"})
            return
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length).decode("utf-8")
        try:
            data = json.loads(raw)
            query = data.get("query", "").strip()
            top_k = int(data.get("top_k", 10))
            if not query:
                self._send_json(400, {"error": "Missing 'query'"})
                return
            res = ENGINE.search(query, top_k=top_k)
            self._send_json(200, res)
        except Exception as e:
            self._send_json(500, {"error": str(e)})


def main():
    global ENGINE
    parser = argparse.ArgumentParser(description="MathIR Hybrid Search API Server")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--data_dir", type=str, default=os.path.join(PROJECT_ROOT, "data", "processed"))
    parser.add_argument("--corpus_file", type=str, default="corpus_formulas.jsonl", help="Corpus JSONL filename inside data_dir (e.g. pdf_formulas.jsonl).")
    parser.add_argument("--vecs_file", type=str, default="corpus_vecs.npy", help="Cached embeddings .npy filename inside data_dir.")
    parser.add_argument("--whitening_dim", type=int, default=0, help="Optional BERT-Whitening dim (e.g. 256).")
    parser.add_argument("--workers", type=int, default=4, help="Parallel SymPy worker count.")
    args = parser.parse_args()

    print(f"Initializing MathIRSearchEngine from {args.data_dir} ({args.corpus_file})...")
    ENGINE = MathIRSearchEngine(
        args.data_dir,
        whitening_dim=args.whitening_dim,
        num_sympy_workers=args.workers,
        corpus_file=args.corpus_file,
        vecs_file=args.vecs_file,
    )
    print(f"MathIR API Server listening on http://127.0.0.1:{args.port}")
    try:
        HTTPServer(("0.0.0.0", args.port), APIHandler).serve_forever()
    finally:
        ENGINE.verifier.close()


if __name__ == "__main__":
    main()
