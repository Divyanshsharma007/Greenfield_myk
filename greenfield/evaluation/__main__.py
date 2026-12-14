"""
Command line: python -m greenfield.evaluation [options]

Examples:
    python -m greenfield.evaluation                          # retrieval + confidence (Gemini embeddings)
    python -m greenfield.evaluation --provider hashing       # fully offline, no API key
    python -m greenfield.evaluation --answers rules          # + real agent answers, rule-based checks
    python -m greenfield.evaluation --answers judge          # + Gemini faithfulness judge
    python -m greenfield.evaluation --rescore                # re-score the saved answers (no API calls)

The report is written to evaluation_data/reports/rag_eval_<provider>.md, and the
per-question details to a .json file next to it.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import warnings
from pathlib import Path

from greenfield.config import load_settings
from greenfield.evaluation import report, retrieval_eval, runner

REPORT_DIR = Path(__file__).resolve().parents[2] / "evaluation_data" / "reports"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the Greenfield Motors RAG module.")
    parser.add_argument("--provider", choices=["gemini", "hashing"], help="embedding provider (default: from .env)")
    parser.add_argument("--answers", choices=["none", "rules", "judge"], default="none",
                        help="also generate answers with the real agent and check them (needs GEMINI_API_KEY)")
    parser.add_argument("--judge-model", help="Gemini model for the judge (default: the chat model)")
    parser.add_argument("--limit", type=int, help="only the first N questions (quick runs)")
    parser.add_argument("--rpm", type=float, default=12, help="max Gemini chat requests per minute (free tier: 15)")
    parser.add_argument("--eval-set", type=Path, default=retrieval_eval.DEFAULT_EVAL_SET)
    parser.add_argument("--rescore", action="store_true",
                        help="recompute summaries and the report from the saved .json (no API calls)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "google_genai", "faiss"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    warnings.filterwarnings("ignore")

    settings = load_settings()
    if args.provider:
        settings = dataclasses.replace(settings, embedding_provider=args.provider)
    name = f"rag_eval_{settings.embedding_provider}"

    if args.rescore:
        results = json.loads((REPORT_DIR / f"{name}.json").read_text(encoding="utf-8"))
        if results.get("answers"):
            rows = runner.rescore_rows(results["answers"]["rows"])
            results["answers"]["summary"] = runner.summarize_answers(rows)
        write_report(name, results)
        return
    if args.answers != "none" and not settings.gemini_configured:
        parser.error("--answers needs GEMINI_API_KEY in .env")

    questions = retrieval_eval.load_eval_set(args.eval_set)[: args.limit]
    runner.use_temporary_data_dir()

    results = {"question_count": len(questions), "judged": args.answers == "judge",
               "retrieval": runner.evaluate_retrieval(settings, questions)}

    if args.answers != "none":
        # One LangChain rate limiter shared by the agent and the judge keeps the
        # whole run under the free-tier requests-per-minute limit.
        from langchain_core.rate_limiters import InMemoryRateLimiter
        limiter = InMemoryRateLimiter(requests_per_second=args.rpm / 60, check_every_n_seconds=0.1)
        service = runner.build_eval_service(settings, limiter)
        judge = None
        if args.answers == "judge":
            from greenfield.evaluation.faithfulness import build_judge
            judge = build_judge(runner.build_judge_model(settings, limiter, args.judge_model))
        results["answers"] = runner.evaluate_answers(service, questions, judge)

    write_report(name, results)


def write_report(name: str, results: dict) -> None:
    """Write the Markdown report and the per-question JSON."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / f"{name}.md").write_text(report.render(results), encoding="utf-8")
    (REPORT_DIR / f"{name}.json").write_text(json.dumps(results, indent=2, ensure_ascii=False, default=str),
                                             encoding="utf-8")
    print(f"Report: {REPORT_DIR / (name + '.md')}")


if __name__ == "__main__":
    main()
