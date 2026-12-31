#!/usr/bin/env python3
"""Breakdown evaluation by dataset (mseformula vs wikiformula) and P@K (5, 10, 25, 50)."""

import json
import os
import sys
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from src.evaluation.benchmark import average_precision, ndcg_at_k, precision_at_k
from src.retrieval.faiss_index import MathFAISSIndex
from src.retrieval.hybrid_pipeline import CandidateItem, HybridMathIRPipeline
from src.retrieval.stage1_pipeline import MathBERTEmbedder


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def eval_subset(name, q_list, index, query_vecs, qrels, pipe):
    p5, p10, p25, p50, aps, ndcgs = [], [], [], [], [], []
    for qi, q in q_list:
        qid = q["query_id"]
        rel_map = qrels.get(qid, {})
        hits = index.search(query_vecs[qi : qi + 1], k=50)
        cands = [CandidateItem(h["doc_id"], h["formula"], float(h["score"])) for h in hits]
        ranked = pipe.rerank(q["formula"], cands)
        rels = [1 if rel_map.get(c.doc_id, 0) > 0 else 0 for c in ranked]
        p5.append(precision_at_k(rels, 5))
        p10.append(precision_at_k(rels, 10))
        p25.append(precision_at_k(rels, 25))
        p50.append(precision_at_k(rels, 50))
        aps.append(average_precision(rels))
        ndcgs.append(ndcg_at_k(rels, 10))
    n = len(q_list)
    print(
        f"  {name:24s} | P@5={sum(p5)/n:.4f} | P@10={sum(p10)/n:.4f} | "
        f"P@25={sum(p25)/n:.4f} | P@50={sum(p50)/n:.4f} | mAP={sum(aps)/n:.4f} | nDCG@10={sum(ndcgs)/n:.4f}"
    )


def main():
    data_dir = os.path.join(PROJECT_ROOT, "data", "processed")
    corpus = load_jsonl(os.path.join(data_dir, "corpus_formulas.jsonl"))
    queries = load_jsonl(os.path.join(data_dir, "benchmark_queries.jsonl"))
    with open(os.path.join(data_dir, "benchmark_qrels.json"), "r", encoding="utf-8") as f:
        qrels = json.load(f)

    corpus_vecs = np.load(os.path.join(data_dir, "corpus_vecs.npy"))
    embedder = MathBERTEmbedder()
    index = MathFAISSIndex(dim=corpus_vecs.shape[1])
    index.build(corpus_vecs, [{"idx": i, "doc_id": c["doc_id"], "formula": c["latex"]} for i, c in enumerate(corpus)])
    query_vecs = embedder.encode([q["formula"] for q in queries])

    mse_q = [(i, q) for i, q in enumerate(queries) if q.get("source_dataset") == "mseformula"]
    wiki_q = [(i, q) for i, q in enumerate(queries) if q.get("source_dataset") == "wikiformula"]

    s1 = HybridMathIRPipeline(use_stage2=False, use_stage3=False)
    hyb = HybridMathIRPipeline(lambda_penalty=0.92, use_stage2=True, use_stage3=False)

    print("\n=== mseformula (76 queries) ===")
    eval_subset("Baseline MathBERT", mse_q, index, query_vecs, qrels, s1)
    eval_subset("Hybrid (+Gate)", mse_q, index, query_vecs, qrels, hyb)

    print("\n=== wikiformula (39 queries) ===")
    eval_subset("Baseline MathBERT", wiki_q, index, query_vecs, qrels, s1)
    eval_subset("Hybrid (+Gate)", wiki_q, index, query_vecs, qrels, hyb)


if __name__ == "__main__":
    main()
