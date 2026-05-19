#!/usr/bin/env python3
"""
CLI runner for batch evaluation against the 150-sample annotated dataset.

Usage:
  python scripts/run_batch_eval.py --samples data/samples/annotated_qa.json
  python scripts/run_batch_eval.py --samples data/samples/annotated_qa.json --judges gemini-2.5-flash
  python scripts/run_batch_eval.py --samples data/samples/annotated_qa.json --no-qanun-api
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from rich.console import Console
from rich.table import Table

from app.models.schemas import BatchEvalRequest, JudgeModel, LegalQAPair
from app.services.evaluator import run_batch_evaluation

console = Console()

MODEL_MAP = {
    "gemini-2.5-flash": JudgeModel.GEMINI,
    "gpt-4.1": JudgeModel.GPT4,
}


async def main(args: argparse.Namespace) -> None:
    # ── Load samples ──────────────────────────────────────────────────────
    samples_path = Path(args.samples)
    if not samples_path.exists():
        console.print(f"[red]Samples file not found: {samples_path}[/red]")
        sys.exit(1)

    raw = json.loads(samples_path.read_text())
    samples = [LegalQAPair(**item) for item in raw]
    console.print(f"[green]Loaded {len(samples)} samples[/green]")

    # ── Parse judges ──────────────────────────────────────────────────────
    if args.judges:
        judges = [MODEL_MAP[j.strip()] for j in args.judges.split(",") if j.strip() in MODEL_MAP]
    else:
        judges = [JudgeModel.GEMINI, JudgeModel.GPT4]
    console.print(f"[cyan]Active judges: {[j.value for j in judges]}[/cyan]")

    # ── Run evaluation ────────────────────────────────────────────────────
    request = BatchEvalRequest(
        samples=samples,
        judge_models=judges,
        use_qanun_api=not args.no_qanun_api,
    )

    console.print("[yellow]Running batch evaluation…[/yellow]")
    result = await run_batch_evaluation(request)

    # ── Print summary table ───────────────────────────────────────────────
    table = Table(title="Evaluation Summary", show_header=True, header_style="bold magenta")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="white")

    table.add_row("Total Samples", str(result.total))
    table.add_row("Evaluated", str(result.evaluated))
    table.add_row("Precision", f"{result.precision:.1%}")
    table.add_row("Recall", f"{result.recall:.1%}")
    table.add_row("F1", f"{result.f1:.1%}")
    table.add_row("Avg Faithfulness", f"{result.avg_faithfulness:.3f}")
    table.add_row("Cross-lingual Rate", f"{result.cross_lingual_rate:.1%}")
    table.add_row("Judge Agreement Avg", f"{result.judge_agreement_avg:.3f}")
    console.print(table)

    # Failure mode breakdown
    console.print("\n[bold]Failure Mode Distribution:[/bold]")
    for mode, count in sorted(result.failure_mode_distribution.items(), key=lambda x: -x[1]):
        bar = "█" * count
        console.print(f"  {mode:<45} {count:3d}  {bar}")

    # ── Save results ──────────────────────────────────────────────────────
    out_dir = Path("data/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"eval_{ts}.json"
    out_path.write_text(result.model_dump_json(indent=2))
    console.print(f"\n[green]Results saved → {out_path}[/green]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Legal RAG Faithfulness Batch Evaluator")
    parser.add_argument("--samples", default="data/samples/annotated_qa.json")
    parser.add_argument("--judges", default=None, help="Comma-separated: gemini-2.5-flash,gpt-4.1")
    parser.add_argument("--no-qanun-api", action="store_true", help="Use Qdrant directly, skip Qanun API")
    args = parser.parse_args()
    asyncio.run(main(args))
