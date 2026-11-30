#!/usr/bin/env python3
"""
End-to-end Ablation & Benchmark Script for MathIR Hybrid System.
Evaluates Stage 1 (MathBERT + FAISS), Stage 1+2 (+ Structural Gate),
and Stage 1+2+3 (+ Timeout-guarded SymPy CAS) on data/processed/.
"""

import json
import os
import sys
import time
from typing import Dict, List

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from src.evaluation.benchmark import (
    average_precision,
    ndcg_at_k,
    paired_significance_test,
    precision_at_k,
    summarize_metrics,
)
from src.retrieval.faiss_index import MathFAISSIndex
from src.retrieval.hybrid_pipeline import CandidateItem, HybridMathIRPipeline
from src.retrieval.stage1_pipeline import (
    LaTeXBM25Retriever,
    MathBERTEmbedder,
    reciprocal_rank_fusion,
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


def main():
    data_dir = os.path.join(PROJECT_ROOT, "data", "processed")
    corpus_path = os.path.join(data_dir, "corpus_formulas.jsonl")
    queries_path = os.path.join(data_dir, "benchmark_queries.jsonl")
    qrels_path = os.path.join(data_dir, "benchmark_qrels.json")

    corpus = load_jsonl(corpus_path)
    queries = load_jsonl(queries_path)
    with open(qrels_path, "r", encoding="utf-8") as f:
        qrels: Dict[str, Dict[str, float]] = json.load(f)

    print(f"Loaded {len(corpus)} corpus formulas, {len(queries)} queries.")

    # Build doc_id -> latex map and FAISS index
    embedder = MathBERTEmbedder()
    texts = [item["latex"] for item in corpus]
    doc_ids = [item["doc_id"] for item in corpus]
    doc_idx_map = {did: i for i, did in enumerate(doc_ids)}

    import numpy as np
    vecs_cache = os.path.join(data_dir, "corpus_vecs.npy")
    t0 = time.time()
    if os.path.exists(vecs_cache):
        print(f"Loading cached corpus vectors from {vecs_cache}...")
        corpus_vecs = np.load(vecs_cache)
    else:
        print("Encoding corpus with MathBERT in batches of 64...")
        corpus_vecs = np.vstack([embedder.encode(texts[i : i + 64]) for i in range(0, len(texts), 64)])
        np.save(vecs_cache, corpus_vecs)

    norms = np.linalg.norm(corpus_vecs, axis=1, keepdims=True)
    corpus_vecs = (corpus_vecs / np.clip(norms, 1e-12, None)).astype(np.float32)

    index = MathFAISSIndex(dim=corpus_vecs.shape[1])
    index.build(corpus_vecs, [{"idx": i, "doc_id": doc_ids[i], "formula": texts[i]} for i in range(len(corpus))])
    tangent = TangentBaseline(use_ted=False)
    tangent.index_corpus(corpus)
    bm25 = LaTeXBM25Retriever()
    bm25.index(corpus)
    print(f"Indexed {len(corpus)} formulas (FAISS + Tangent-CFT + BM25) in {time.time() - t0:.1f}s.")

    # Retrieve Top-50 per query once
    query_formulas = [q["formula"] for q in queries]
    query_vecs = np.vstack([embedder.encode(query_formulas[i : i + 32]) for i in range(0, len(query_formulas), 32)])

    configs = {
        "Stage1_MathBERT": HybridMathIRPipeline(use_stage2=False, use_stage3=False),
        "Stage1_HybridRRF": HybridMathIRPipeline(use_stage2=False, use_stage3=False),
        "Stage1+2_RefinedGate": HybridMathIRPipeline(lambda_penalty=0.5, trig_penalty=0.85, use_stage2=True, use_stage3=False),
        "Stage1+2+3_FullHybrid": HybridMathIRPipeline(lambda_penalty=0.5, cas_boost=0.25, trig_penalty=0.85, use_stage2=True, use_stage3=True),
    }

    results_by_config: Dict[str, Dict[str, List[int]]] = {k: {} for k in configs}
    ndcg_per_query: Dict[str, List[float]] = {k: [] for k in configs}
    recall50_by_config: Dict[str, List[float]] = {k: [] for k in configs}

    t_bench0 = time.perf_counter()
    with TimeoutSymbolicVerifier(timeout_seconds=0.5, num_workers=4) as verifier:
        for qi, q in enumerate(queries):
            qid = q["query_id"]
            q_latex = q["formula"]
            rel_map = qrels.get(qid, {})
            total_rel = sum(1 for v in rel_map.values() if v > 0)

            dense_hits = index.search(query_vecs[qi : qi + 1], k=50)
            dense_ids = [h["doc_id"] for h in dense_hits]
            dense_scores = {h["doc_id"]: float(h["score"]) for h in dense_hits}

            tan_ids = [h["doc_id"] for h in tangent.retrieve(q_latex, top_k=50)]
            bm25_ids = [did for did, _ in bm25.search(q_latex, k=50)]
            fused = reciprocal_rank_fusion([dense_ids, tan_ids, bm25_ids], k=60, weights=[1.0, 0.8, 0.2])[:50]

            dense_candidates = [
                CandidateItem(doc_id=h["doc_id"], text=h["formula"], neural_score=float(h["score"]))
                for h in dense_hits
            ]
            rrf_candidates = []
            for did, _rrf in fused:
                cidx = doc_idx_map[did]
                n_sc = dense_scores.get(did)
                if n_sc is None:
                    n_sc = float(np.dot(query_vecs[qi], corpus_vecs[cidx]))
                rrf_candidates.append(CandidateItem(doc_id=did, text=texts[cidx], neural_score=n_sc))

            # Stage 1+2 before Stage 3 on the expanded RRF pool
            stage12_pool = [
                configs["Stage1+2_RefinedGate"].score_stage12(
                    q_latex,
                    CandidateItem(doc_id=c.doc_id, text=c.text, neural_score=c.neural_score),
                )
                for c in rrf_candidates
            ]
            stage12_pool.sort(key=lambda c: c.final_score, reverse=True)

            # Parallel Stage 3 only on Top-10 after Stage 2
            top10 = stage12_pool[:10]
            ver_res = verifier.verify_pairs_batch([(q_latex, c.text) for c in top10])
            full_pool = [
                CandidateItem(
                    doc_id=c.doc_id,
                    text=c.text,
                    neural_score=c.neural_score,
                    ast_overlap=c.ast_overlap,
                    cas_equivalent=(ver_res[idx].status == VerificationStatus.EQUIV_PROVEN) if idx < 10 else None,
                    final_score=(
                        min(1.0, c.final_score + 0.25)
                        if (idx < 10 and ver_res[idx].status == VerificationStatus.EQUIV_PROVEN)
                        else c.final_score
                    ),
                    gate_reasons=list(c.gate_reasons),
                )
                for idx, c in enumerate(stage12_pool)
            ]
            full_pool.sort(key=lambda c: c.final_score, reverse=True)

            ranked_pools = {
                "Stage1_MathBERT": dense_candidates,
                "Stage1_HybridRRF": rrf_candidates,
                "Stage1+2_RefinedGate": stage12_pool,
                "Stage1+2+3_FullHybrid": full_pool,
            }

            for cfg_name, ranked in ranked_pools.items():
                rels = [1 if rel_map.get(c.doc_id, 0) > 0 else 0 for c in ranked]
                results_by_config[cfg_name][qid] = rels
                ndcg_per_query[cfg_name].append(ndcg_at_k(rels, 10))
                if total_rel > 0:
                    recall50_by_config[cfg_name].append(sum(rels[:50]) / total_rel)

    bench_elapsed = time.perf_counter() - t_bench0
    summary = {}
    print("\n" + "=" * 82)
    print(f"  MathIR Hybrid Ablation Results (115 Queries, elapsed {bench_elapsed:.1f}s)")
    print("=" * 82)
    for cfg_name in configs:
        m = summarize_metrics(results_by_config[cfg_name], k=10)
        r50 = sum(recall50_by_config[cfg_name]) / (len(recall50_by_config[cfg_name]) or 1)
        m["Recall@50"] = r50
        summary[cfg_name] = m
        print(
            f"{cfg_name:24s} | R@50: {r50:.4f} | P@10: {m['P@10']:.4f} | "
            f"mAP: {m['mAP']:.4f} | nDCG@10: {m['nDCG@10']:.4f}"
        )

    test_name, p_val = paired_significance_test(
        ndcg_per_query["Stage1_MathBERT"],
        ndcg_per_query["Stage1+2+3_FullHybrid"],
    )
    print("-" * 82)
    print(f"Paired Significance ({test_name}, Stage1 vs FullHybrid nDCG@10): p = {p_val:.6f}")
    print("=" * 82)

    out_path = os.path.join(PROJECT_ROOT, "reports", "hybrid_benchmark_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "p_value": p_val, "test": test_name}, f, indent=2)
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()
