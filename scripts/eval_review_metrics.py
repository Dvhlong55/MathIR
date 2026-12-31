#!/usr/bin/env python3
"""Compute Reviewer-requested metrics: Candidate Recall@50, Confusion Matrix,
Precision/Recall/F1/Specificity, 4-way Ablation, and Threshold Sensitivity."""

import glob
import json
import os
import sys
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from src.preprocessing.vi_normalizer import normalize_vi_to_en
from src.retrieval.faiss_index import MathFAISSIndex
from src.retrieval.hybrid_pipeline import CandidateItem, HybridMathIRPipeline
from src.retrieval.stage1_pipeline import MathBERTEmbedder
from src.retrieval.symbolic_verifier import TimeoutSymbolicVerifier, VerificationStatus


def bin_metrics(y_true, y_pred):
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    acc = (tp + tn) / len(y_true)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    return {"TP": tp, "TN": tn, "FP": fp, "FN": fn, "Acc": acc, "Prec": prec, "Rec": rec, "F1": f1, "Spec": spec}


def main():
    # 1. Candidate Recall@50 on 115 MIRB queries
    data_dir = os.path.join(PROJECT_ROOT, "data", "processed")
    corpus = [json.loads(l) for l in open(os.path.join(data_dir, "corpus_formulas.jsonl"), encoding="utf-8") if l.strip()]
    queries = [json.loads(l) for l in open(os.path.join(data_dir, "benchmark_queries.jsonl"), encoding="utf-8") if l.strip()]
    qrels = json.load(open(os.path.join(data_dir, "benchmark_qrels.json"), encoding="utf-8"))
    corpus_vecs = np.load(os.path.join(data_dir, "corpus_vecs.npy"))

    embedder = MathBERTEmbedder()
    index = MathFAISSIndex(dim=corpus_vecs.shape[1])
    index.build(corpus_vecs, [{"idx": i, "doc_id": c["doc_id"], "formula": c["latex"]} for i, c in enumerate(corpus)])
    query_vecs = embedder.encode([q["formula"] for q in queries])

    hits_50 = 0
    for qi, q in enumerate(queries):
        rel_map = qrels.get(q["query_id"], {})
        hits = index.search(query_vecs[qi : qi + 1], k=50)
        if any(rel_map.get(h["doc_id"], 0) > 0 for h in hits):
            hits_50 += 1
    print(f"=== Stage 1 Candidate Recall@50 (115 MIRB queries): {hits_50}/{len(queries)} = {hits_50/len(queries)*100:.2f}% ===\n")

    # 2. 60-pair Adversarial: 4-way Ablation, Confusion Matrix, Threshold Sensitivity
    adv_files = sorted(glob.glob(os.path.join(PROJECT_ROOT, "data", "adversarial", "*.json")))
    items = []
    for fp in adv_files:
        items.extend(json.load(open(fp, encoding="utf-8")))

    y_true = [1 if it["label"] == "hard_positive" else 0 for it in items]
    raw_scores, norm_scores, cas_flags = [], [], []
    with TimeoutSymbolicVerifier(timeout_seconds=0.5, worker_startup_timeout=15.0) as verifier:
        for it in items:
            q_raw, c_raw = it["query"], it["candidate"]
            q_norm = normalize_vi_to_en(q_raw)
            v_q = embedder.encode([q_raw])[0]
            v_qn = embedder.encode([q_norm])[0]
            v_c = embedder.encode([c_raw])[0]
            raw_scores.append(float(v_q @ v_c))
            norm_scores.append(float(v_qn @ v_c))
            vres = verifier.verify_pair(q_norm, c_raw)
            cas_flags.append(vres.status == VerificationStatus.EQUIV_PROVEN)

    configs = {
        "MathBERT (Raw)": HybridMathIRPipeline(use_stage2=False, use_stage3=False),
        "MathBERT + VN->EN + Gate": HybridMathIRPipeline(lambda_penalty=0.5, use_stage2=True, use_stage3=False),
        "MathBERT + VN->EN + SymPy": HybridMathIRPipeline(cas_boost=0.25, use_stage2=False, use_stage3=True),
        "Full Hybrid (Stage 1+2+3)": HybridMathIRPipeline(lambda_penalty=0.5, cas_boost=0.25, use_stage2=True, use_stage3=True),
    }

    print("=== 4-Way Ablation & Confusion Matrix (threshold=0.80, n=60) ===")
    full_scores = []
    for name, pipe in configs.items():
        scores = []
        for idx, it in enumerate(items):
            if name == "MathBERT (Raw)":
                scores.append(raw_scores[idx])
            else:
                q_norm = normalize_vi_to_en(it["query"])
                res = pipe.score_candidate(q_norm, CandidateItem(it["id"], it["candidate"], norm_scores[idx], cas_equivalent=cas_flags[idx]))
                scores.append(res.final_score)
        if name == "Full Hybrid (Stage 1+2+3)":
            full_scores = scores
        y_pred = [1 if s >= 0.80 else 0 for s in scores]
        m = bin_metrics(y_true, y_pred)
        print(
            f"{name:26s} | TP={m['TP']:2d} TN={m['TN']:2d} FP={m['FP']:2d} FN={m['FN']:2d} | "
            f"Acc={m['Acc']*100:5.1f}% Prec={m['Prec']*100:5.1f}% Rec={m['Rec']*100:5.1f}% F1={m['F1']*100:5.1f}% Spec={m['Spec']*100:5.1f}%"
        )

    print("\n=== Threshold Sensitivity (n=60) ===")
    for th in [0.50, 0.60, 0.70, 0.80, 0.90]:
        bm = bin_metrics(y_true, [1 if s >= th else 0 for s in raw_scores])
        hm = bin_metrics(y_true, [1 if s >= th else 0 for s in full_scores])
        print(f"th={th:.2f} | Baseline Acc={bm['Acc']*100:5.1f}% (F1={bm['F1']*100:5.1f}%) | Hybrid Acc={hm['Acc']*100:5.1f}% (F1={hm['F1']*100:5.1f}%)")


if __name__ == "__main__":
    main()
