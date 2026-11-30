"""
Three-Stage Neuro-Symbolic Hybrid Pipeline for MathIR.
Integrates:
  - Stage 1: Query normalization (VN->EN) & coarse neural recall (MathBERT + FAISS)
  - Stage 2: Structural AST/OPT verification & soft penalty gate (Tangent-S/CFT + Gate)
  - Stage 3: Timeout-guarded SymPy CAS bounded score boost
"""

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from src.retrieval.structural_gate import compute_ast_overlap, evaluate_structural_gate


@dataclass
class CandidateItem:
    doc_id: str
    text: str
    neural_score: float
    ast_overlap: Optional[float] = None
    cas_equivalent: Optional[bool] = None
    final_score: float = 0.0
    gate_reasons: List[str] = field(default_factory=list)


class HybridMathIRPipeline:
    """Configurable 3-stage Neuro-Symbolic Hybrid retrieval pipeline."""

    def __init__(
        self,
        lambda_penalty: float = 0.5,
        cas_boost: float = 0.25,
        trig_penalty: float = 0.85,
        use_stage2: bool = True,
        use_stage3: bool = True,
        compute_ast: bool = True,
    ):
        self.lambda_penalty = lambda_penalty
        self.cas_boost = cas_boost
        self.trig_penalty = trig_penalty
        self.use_stage2 = use_stage2
        self.use_stage3 = use_stage3
        self.compute_ast = compute_ast

    def score_stage12(self, query: str, item: CandidateItem) -> CandidateItem:
        """Apply Stage 2 structural gate without Stage 3 boost so callers can sort before CAS."""
        score = item.neural_score
        if self.use_stage2:
            ast_ov = item.ast_overlap
            if ast_ov is None and self.compute_ast:
                ast_ov = compute_ast_overlap(query, item.text)
                item.ast_overlap = ast_ov
            gate = evaluate_structural_gate(
                query=query,
                candidate=item.text,
                lambda_penalty=self.lambda_penalty,
                ast_overlap=ast_ov,
                trig_penalty=self.trig_penalty,
            )
            score *= gate.penalty_factor
            item.gate_reasons = gate.reasons
        item.final_score = score
        return item

    def score_candidate(self, query: str, item: CandidateItem) -> CandidateItem:
        self.score_stage12(query, item)
        if self.use_stage3 and item.cas_equivalent is True:
            item.final_score = min(1.0, item.final_score + self.cas_boost)
        return item

    def rerank(
        self,
        query: str,
        candidates: List[CandidateItem],
        normalizer_fn: Optional[Callable[[str], str]] = None,
    ) -> List[CandidateItem]:
        """Rerank Stage 1 candidates through Stage 2 and Stage 3."""
        norm_query = normalizer_fn(query) if normalizer_fn else query
        scored = [self.score_candidate(norm_query, c) for c in candidates]
        scored.sort(key=lambda x: x.final_score, reverse=True)
        return scored
