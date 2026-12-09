#!/usr/bin/env python3
"""
CLI script to audit and extract mathematical content/formulas from PDF textbooks & exams.
Course: SC203 - Scientific Method (APCS - HCMUS)
Research Group 2: Mathematical Information Retrieval (MathIR) — Week 8

Outputs JSONL in the Week 8 contract:
    {"doc_id": "Hefferon.pdf#page=26#c1", "latex": "...", "text": "...", "page": 26, ...}

Usage:
    python scripts/extract_pdf_formulas.py --pdf_dir "../pdf" --output "data/processed/pdf_formulas.jsonl"
"""

import argparse
import json
import os
import sys
from typing import Any, Dict, List

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from src.preprocessing.pdf_extractor import (
    assess_pdf_quality,
    detect_pdf_backend,
    extract_pdf_records,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit and extract searchable math chunks from PDF textbooks/problem sets."
    )
    parser.add_argument(
        "--pdf_dir",
        type=str,
        required=True,
        help="Directory containing PDF files (scanned recursively).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=os.path.join("data", "processed", "pdf_formulas.jsonl"),
        help="Output JSONL path (default: data/processed/pdf_formulas.jsonl).",
    )
    parser.add_argument(
        "--report",
        type=str,
        default=os.path.join("data", "processed", "pdf_extraction_report.json"),
        help="Output JSON report summarizing accepted/skipped PDFs.",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default=None,
        choices=["pymupdf", "pdfplumber", "pypdf"],
        help="Force a specific PDF backend (default: auto-detect pymupdf > pdfplumber > pypdf).",
    )
    parser.add_argument(
        "--max_chunk_chars",
        type=int,
        default=500,
        help="Maximum character length per extracted chunk.",
    )
    parser.add_argument(
        "--max_pages",
        type=int,
        default=None,
        help="Optional page cap per PDF (useful for quick smoke tests).",
    )
    parser.add_argument(
        "--include_all",
        action="store_true",
        help="Skip pre-audit filter and attempt extraction on every PDF.",
    )
    return parser.parse_args()


def discover_pdfs(pdf_dir: str) -> List[str]:
    pdfs: List[str] = []
    for root, _, files in os.walk(pdf_dir):
        for fname in sorted(files):
            if fname.lower().endswith(".pdf"):
                pdfs.append(os.path.join(root, fname))
    return pdfs


def main() -> None:
    args = parse_args()
    pdf_dir = os.path.abspath(args.pdf_dir)
    out_path = args.output if os.path.isabs(args.output) else os.path.join(PROJECT_ROOT, args.output)
    report_path = args.report if os.path.isabs(args.report) else os.path.join(PROJECT_ROOT, args.report)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    os.makedirs(os.path.dirname(report_path), exist_ok=True)

    backend = args.backend or detect_pdf_backend()
    pdf_files = discover_pdfs(pdf_dir)

    print("=" * 72)
    print("  MathIR Week 8 — PDF Math Textbook & Exam Extractor")
    print(f"  PDF Dir : {pdf_dir}")
    print(f"  Backend : {backend}")
    print(f"  Found   : {len(pdf_files)} PDF file(s)")
    print(f"  Output  : {out_path}")
    print("=" * 72)

    if not pdf_files:
        print("[!] No PDF files found. Exiting.")
        sys.exit(1)

    all_records: List[Dict[str, Any]] = []
    file_reports: List[Dict[str, Any]] = []
    tag_counts: Dict[str, int] = {}

    for pdf_path in pdf_files:
        rel_path = os.path.relpath(pdf_path, pdf_dir)
        quality = assess_pdf_quality(pdf_path, backend=backend)

        if not args.include_all and not quality.is_usable:
            print(
                f"[-] SKIP  {rel_path} ({quality.total_pages}p) "
                f"— reason={quality.reason} ({quality.usable_sample_pages}/{quality.sampled_pages} usable samples)"
            )
            file_reports.append(
                {
                    "file": rel_path,
                    "status": "skipped",
                    "reason": quality.reason,
                    "total_pages": quality.total_pages,
                    "records_extracted": 0,
                }
            )
            continue

        print(f"[+] PARSE {rel_path} ({quality.total_pages}p)...")
        records, stats = extract_pdf_records(
            pdf_path,
            backend=backend,
            require_math_signal=True,
            max_chunk_chars=args.max_chunk_chars,
            max_pages=args.max_pages,
        )
        all_records.extend(records)
        for rec in records:
            for tag in rec.get("tags", []):
                tag_counts[tag] = tag_counts.get(tag, 0) + 1

        print(
            f"    -> extracted {stats['records_extracted']:,} math chunks "
            f"(skipped {stats['pages_skipped']}/{stats['pages_processed']} low-quality pages)"
        )
        file_reports.append(
            {
                "file": rel_path,
                "status": "extracted",
                "reason": quality.reason,
                "total_pages": quality.total_pages,
                "pages_processed": stats["pages_processed"],
                "pages_skipped": stats["pages_skipped"],
                "records_extracted": stats["records_extracted"],
            }
        )

    with open(out_path, "w", encoding="utf-8") as fout:
        for rec in all_records:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "backend": backend,
        "pdf_dir": pdf_dir,
        "output_jsonl": out_path,
        "total_pdfs_scanned": len(pdf_files),
        "pdfs_extracted": sum(1 for r in file_reports if r["status"] == "extracted"),
        "pdfs_skipped": sum(1 for r in file_reports if r["status"] == "skipped"),
        "total_records": len(all_records),
        "tag_distribution": dict(sorted(tag_counts.items(), key=lambda kv: kv[1], reverse=True)),
        "files": file_reports,
    }
    with open(report_path, "w", encoding="utf-8") as frep:
        json.dump(summary, frep, indent=2, ensure_ascii=False)

    print("\n" + "=" * 72)
    print(f"  DONE: {len(all_records):,} math chunks saved to {out_path}")
    print(f"  Report saved to {report_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
