#!/usr/bin/env python3
"""
Evaluate Baseline MathBERT vs. Full Hybrid on the 3-group Adversarial Benchmark
(data/adversarial/*.json): structural, natural_language, exact.
"""

import glob
import json
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from src.preprocessing.vi_normalizer import normalize_vi_to_en
from src.retrieval.hybrid_pipeline import CandidateItem, HybridMathIRPipeline
from src.retrieval.stage1_pipeline import MathBERTEmbedder
from src.retrieval.symbolic_verifier import TimeoutSymbolicVerifier, VerificationStatus


def main():
    adv_dir = os.path.join(PROJECT_ROOT, "data", "adversarial")
    files = sorted(glob.glob(os.path.join(adv_dir, "*.json")))
    if not files:
        print("No adversarial JSON files found.")
        return

    show_errors = "--show-errors" in sys.argv
    embedder = MathBERTEmbedder()
    pipe = HybridMathIRPipeline(lambda_penalty=0.5, cas_boost=0.25, use_stage2=True, use_stage3=True)

    with TimeoutSymbolicVerifier(timeout_seconds=0.5, worker_startup_timeout=15.0) as verifier:
        for fpath in files:
            items = json.load(open(fpath, "r", encoding="utf-8"))
            group_name = os.path.basename(fpath).replace(".json", "")
            base_ok, hyb_ok = 0, 0
            errors = []
            for it in items:
                q_raw, c_raw, label = it["query"], it["candidate"], it["label"]
                q_norm = normalize_vi_to_en(q_raw)
                v_q = embedder.encode([q_raw])[0]
                v_c = embedder.encode([c_raw])[0]
                raw_sim = float((v_q @ v_c))

                v_qn = embedder.encode([q_norm])[0]
                norm_sim = float((v_qn @ v_c))

                vres = verifier.verify_pair(q_norm, c_raw)
                cas_eq = vres.status == VerificationStatus.EQUIV_PROVEN
                res = pipe.score_candidate(q_norm, CandidateItem(it["id"], c_raw, norm_sim, cas_equivalent=cas_eq))

                # Threshold 0.80 for binary positive/negative decision
                base_pred = "hard_positive" if raw_sim >= 0.80 else "hard_negative"
                hyb_pred = "hard_positive" if res.final_score >= 0.80 else "hard_negative"
                if base_pred == label:
                    base_ok += 1
                if hyb_pred == label:
                    hyb_ok += 1
                elif show_errors:
                    errors.append(
                        f"  [ERR] {it['id']} | true={label} | final={res.final_score:.3f} "
                        f"(sim={norm_sim:.3f}, cas={vres.status.value}, gate={res.gate_reasons}) | {it.get('note', '')}"
                    )

            n = len(items)
            print(f"[{group_name:18s}] n={n:2d} | Baseline Acc: {base_ok/n*100:5.1f}% | Hybrid Acc: {hyb_ok/n*100:5.1f}%")
            for err in errors:
                print(err)


if __name__ == "__main__":
    main()
