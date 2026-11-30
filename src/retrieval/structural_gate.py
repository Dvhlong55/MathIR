"""
Stage 2: Graded Structural Penalty Gate for Neuro-Symbolic MathIR.
Detects neural false positives (polarity flips, fraction inversions,
and root/trig operator mismatches) and applies a tunable soft penalty.
"""

import re
from dataclasses import dataclass
from typing import List, Optional, Tuple


OPPOSITE_RELATIONS = {
    (">", "<"),
    ("<", ">"),
    (r"\ge", r"\le"),
    (r"\le", r"\ge"),
    (">=", "<="),
    ("<=", ">="),
    (r"\geq", r"\leq"),
    (r"\leq", r"\geq"),
}

TRIG_FUNCTIONS = (r"\sin", r"\cos", r"\tan", r"\cot", r"\sec", r"\csc")


@dataclass
class GateResult:
    """Result of the structural penalty gate for a (query, candidate) pair."""
    penalty_factor: float
    reasons: List[str]


def _extract_relations(expr: str) -> List[str]:
    pattern = r"(\\geq|\\leq|\\ge|\\le|>=|<=|>|<)"
    return re.findall(pattern, expr)


def _read_braced_group(expr: str, start: int) -> Tuple[Optional[str], int]:
    """Read one `{...}` group supporting nested braces, starting at or after whitespace."""
    n = len(expr)
    i = start
    while i < n and expr[i].isspace():
        i += 1
    if i >= n or expr[i] != "{":
        return None, start
    depth = 0
    content_start = i + 1
    while i < n:
        ch = expr[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return expr[content_start:i], i + 1
        i += 1
    return None, start


def _extract_fractions(expr: str) -> List[Tuple[str, str]]:
    """Extract \\frac{num}{den} and \\cfrac{num}{den} pairs, including nested braces."""
    pairs: List[Tuple[str, str]] = []
    for m in re.finditer(r"\\c?frac\b", expr):
        num, next_idx = _read_braced_group(expr, m.end())
        if num is None:
            continue
        den, _ = _read_braced_group(expr, next_idx)
        if den is None:
            continue
        pairs.append((num, den))
    return pairs


def _extract_trig_ops(expr: str) -> List[str]:
    ops = []
    for fn in TRIG_FUNCTIONS:
        if fn in expr:
            ops.append(fn)
    return ops


def compute_ast_overlap(query: str, candidate: str) -> float:
    """Compute Tangent-S tuple overlap in [0, 1] between two LaTeX/mixed strings."""
    from src.representation.tree_parser import parse_latex_to_tree
    from src.representation.tuple_extractor import compute_tuple_similarity, extract_symbol_tuples

    # Strip prose around $...$ when present so English words do not become AST variable nodes
    def _focus_math(s: str) -> str:
        blocks = re.findall(r"\$\$([\s\S]*?)\$\$|\$([^$]+?)\$|\\\(([\s\S]*?)\\\)|\\\[([\s\S]*?)\\\]", s)
        if blocks:
            parts = [next(x for x in grp if x).strip() for grp in blocks if any(grp)]
            if parts:
                return " ".join(parts)
        return s

    q_tuples = extract_symbol_tuples(parse_latex_to_tree(_focus_math(query)))
    c_tuples = extract_symbol_tuples(parse_latex_to_tree(_focus_math(candidate)))
    return float(compute_tuple_similarity(q_tuples, c_tuples, metric="overlap"))


def evaluate_structural_gate(
    query: str,
    candidate: str,
    lambda_penalty: float = 0.5,
    ast_overlap: Optional[float] = None,
    trig_penalty: float = 0.85,
) -> GateResult:
    """
    Compute a soft structural penalty factor in (0, 1] for (query, candidate).
    A factor of 1.0 means no structural mismatch detected.
    """
    if not (0.0 < lambda_penalty <= 1.0):
        raise ValueError("lambda_penalty must be in (0, 1].")
    if not (0.0 < trig_penalty <= 1.0):
        raise ValueError("trig_penalty must be in (0, 1].")

    penalty = 1.0
    reasons: List[str] = []

    # 1. Relational polarity flip check only when both sides have a single main relation
    q_rels = _extract_relations(query)
    c_rels = _extract_relations(candidate)
    if len(q_rels) == 1 and len(c_rels) == 1:
        qr, cr = q_rels[0], c_rels[0]
        if (qr, cr) in OPPOSITE_RELATIONS:
            penalty *= lambda_penalty
            reasons.append(f"polarity_flip:{qr}_vs_{cr}")

    # 2. Fraction numerator/denominator inversion (e.g., \frac{x}{y} vs \frac{y}{x})
    q_fracs = _extract_fractions(query)
    c_fracs = _extract_fractions(candidate)
    for q_num, q_den in q_fracs:
        qn, qd = q_num.strip(), q_den.strip()
        for c_num, c_den in c_fracs:
            if qn == c_den.strip() and qd == c_num.strip() and qn != qd:
                penalty *= lambda_penalty
                reasons.append(f"fraction_inversion:{qn}/{qd}_vs_{qd}/{qn}")
                break

    # 3. Soft trigonometric mismatch (0.85 default lets true identities reach Stage 3 CAS)
    q_trigs = set(_extract_trig_ops(query))
    c_trigs = set(_extract_trig_ops(candidate))
    if q_trigs and c_trigs and q_trigs.isdisjoint(c_trigs):
        penalty *= trig_penalty
        reasons.append(f"trig_mismatch:{sorted(q_trigs)}_vs_{sorted(c_trigs)}")

    # 4. Optional soft AST/OPT overlap modulation (from Tangent-S / Tangent-CFT)
    if ast_overlap is not None and 0.0 <= ast_overlap < 1.0 and reasons:
        # Slightly soften or strengthen based on structural overlap
        penalty = max(0.1, min(1.0, penalty * (0.5 + 0.5 * ast_overlap)))

    return GateResult(penalty_factor=penalty, reasons=reasons)
