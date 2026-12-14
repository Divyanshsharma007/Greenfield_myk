"""Turn evaluation results into a readable Markdown report."""

from __future__ import annotations

from datetime import datetime


def pct(value) -> str:
    """0.8571 -> '85.7%'; None -> 'n/a'."""
    return "n/a" if value is None else f"{value * 100:.1f}%"


def num(value, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def table(headers: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def retrieval_section(r: dict) -> list[str]:
    s, p, kw = r["ranking"]["summary"], r["production"]["summary"], r["keyword_baseline"]["summary"]
    kwp = r["keyword_baseline"]["production"]
    out = [
        "## 1. Retrieval",
        f"Embeddings: `{r['model']}` ({r['provider']}). Relevance floor in production: {r['min_relevance']}. "
        f"{s['questions']} answerable questions (+ {p['unanswerable']} the knowledge base does not answer).",
        "",
        "### 1a. Ranking quality (similarity ranking of all chunks, no floor)",
        table(["k", "hit@k (retrieval@k)", "recall@k", "precision@k", "max possible precision@k"],
              [[k, pct(s[f"hit@{k}"]), pct(s[f"recall@{k}"]), pct(s[f"precision@{k}"]), pct(s[f"max_precision@{k}"])]
               for k in (1, 3, 5)]),
        "",
        f"MRR: **{num(s['mrr'])}**. Most questions have one relevant section, so precision@k is capped at "
        "the 'max possible' column; read precision@k relative to that cap.",
        "",
        "By question kind:",
        table(["kind", "questions", "hit@1", "hit@3", "recall@3"],
              [[kind, v["questions"], pct(v["hit@1"]), pct(v["hit@3"]), pct(v["recall@3"])]
               for kind, v in r["ranking"]["by_kind"].items()]),
        "",
    ]
    misses = r["ranking"]["misses_at_1"]
    if misses:
        out += ["Top-1 misses (right section not ranked first):", ""]
        out += [f"- `{m['id']}` \"{m['question']}\": expected {m['relevant']}, got {m['retrieved'][:3]} "
                f"(top score {num(m['scores'][0])})" for m in misses]
        out.append("")
    out += [
        "### 1b. Production retriever (what the LLM sees: floor + MMR, top 3)",
        table(["metric", "value"], [
            ["hit@3", pct(p["hit@3"])],
            ["recall@3", pct(p["recall@3"])],
            ["precision@3", pct(p["precision@3"])],
            ["context precision (relevant share of what is returned)", pct(p["context_precision"])],
            ["sections returned per answerable question", num(p["avg_sections_returned"], 2)],
            ["false abstentions (answerable, nothing returned)", pct(p["false_abstention_rate"])],
            ["correct abstentions (unanswerable, nothing returned)", pct(p["correct_abstention_rate"])],
        ]),
        "",
        f"Unanswerable questions that still retrieved passages: {', '.join(p['unanswerable_leaks']) or 'none'}. "
        "For these, the grounding instruction (answer only from the passages, otherwise the fallback "
        "sentence) and the confidence level are what keep the answer honest.",
        "",
        "### 1c. Keyword retriever (offline fallback) as a baseline",
        table(["metric", "keyword", "vector"], [
            ["hit@1", pct(kw["hit@1"]), pct(s["hit@1"])],
            ["hit@3", pct(kw["hit@3"]), pct(s["hit@3"])],
            ["MRR", num(kw["mrr"]), num(s["mrr"])],
            ["correct abstentions", pct(kwp["correct_abstention_rate"]), pct(p["correct_abstention_rate"])],
        ]),
        "",
    ]
    return out


def confidence_section(c: dict) -> list[str]:
    out = [
        "## 2. Confidence",
        f"Signal: the best similarity score of a question. AUROC (answerable vs unanswerable): "
        f"**{num(c['auroc'])}** (1.0 = perfect separation, 0.5 = chance). "
        f"Answerable scores {num(c['answerable_score_range'][0])}–{num(c['answerable_score_range'][1])}; "
        f"unanswerable {num(c['unanswerable_score_range'][0])}–{num(c['unanswerable_score_range'][1])}.",
        "",
        "If the relevance floor were set to *t*:",
        table(["floor t", "answerable questions answered", "unanswerable questions blocked", "balanced accuracy"],
              [[row["threshold"], pct(row["answered"]), pct(row["abstained"]), pct(row["balanced"])]
               for row in c["thresholds"]]),
        "",
    ]
    best = c["best_threshold"]
    if best:
        out += [f"Best single floor on this set: {best['threshold']} (answers {pct(best['answered'])}, "
                f"blocks {pct(best['abstained'])}). A single floor has to trade one against the other, so the "
                "chatbot keeps a lower floor and reports a confidence level instead.", ""]
    if c["levels"]:
        out += [
            f"Confidence levels as assigned by the chatbot (high >= {c['bands']['high']}, "
            f"medium >= {c['bands']['medium']}, low = above the floor but below medium, none = nothing retrieved):",
            table(["level", "questions", "answerable", "unanswerable", "top-1 correct (answerable)"],
                  [[level, v["questions"], v["answerable"], v["unanswerable"], pct(v["top1_accuracy"])]
                   for level, v in c["levels"].items()]),
            "",
            "Note: the bands were chosen on this same question set, so these numbers are in-sample; "
            "a held-out set would give an unbiased estimate.",
            "",
        ]
    return out


def answers_section(a: dict, judged: bool) -> list[str]:
    s = a["summary"]
    out = [
        "## 3. Answers: faithfulness and correctness (real agent, FAQ cache off)",
        table(["metric", "value"], [
            ["questions answered (errors)", f"{s['questions'] - s['errors']} ({s['errors']})"],
            ["search tool used before answering", pct(s["search_tool_used"])],
            ["faithfulness of factual answers (LLM judge: supported claims / claims)",
             pct(s["faithfulness"]) if judged else "not run"],
            ["fully faithful answers (every claim supported)", pct(s["fully_faithful_rate"]) if judged else "not run"],
            ["numeric grounding (numbers found in retrieved text)", pct(s["numeric_grounding"])],
            ["key-fact recall (answerable questions)", pct(s["key_fact_recall"])],
            ["correct abstention (unanswerable: fallback sentence or polite scope decline)",
             f"{pct(s['correct_abstention_rate'])} ({s['unanswerable_fallback']} fallback, "
             f"{s['unanswerable_declined']} declined)"],
            ["false abstention (answerable questions)", pct(s["false_abstention_rate"])],
        ]),
        "",
    ]
    if s["by_confidence_level"]:
        out += ["Outcome by confidence level:",
                table(["level", "questions", "unanswerable", "abstained", "key-fact recall", "faithfulness"],
                      [[lvl, v["questions"], v["unanswerable"], v["abstained"], pct(v["key_fact_recall"]),
                        pct(v["faithfulness"]) if judged else "-"] for lvl, v in s["by_confidence_level"].items()]),
                ""]
    problems = [r for r in a["rows"] if "error" not in r and (
        r["numeric"]["unsupported_numbers"]
        or (r["outcome"] == "answered" and "judge" in r and r["judge"]["score"] < 1.0)
        or (r["answerable"] != (r["outcome"] == "answered")))]
    if problems:
        out += ["Answers to review:", ""]
        for r in problems:
            reasons = []
            if r["numeric"]["unsupported_numbers"]:
                reasons.append(f"numbers not in context: {r['numeric']['unsupported_numbers']}")
            if r["outcome"] == "answered" and "judge" in r and r["judge"]["unsupported_claims"]:
                reasons.append(f"unsupported claims: {r['judge']['unsupported_claims']}")
            if r["answerable"] and r["outcome"] != "answered":
                reasons.append(f"{r['outcome']} although the KB answers it")
            if not r["answerable"] and r["outcome"] == "answered":
                reasons.append("answered although the KB does not cover it")
            answer = r["answer"].replace("\n", " ")
            out.append(f"- `{r['id']}` \"{r['question']}\" → \"{answer[:220]}\" ({'; '.join(reasons)})")
        out.append("")
    errors = [r for r in a["rows"] if "error" in r]
    if errors:
        out += ["Errors:", ""] + [f"- `{r['id']}`: {r['error'][:200]}" for r in errors] + [""]
    return out


def render(results: dict) -> str:
    """The whole report."""
    out = [
        "# RAG evaluation report",
        f"Generated {datetime.now():%d %b %Y %H:%M} with `python -m greenfield.evaluation` "
        f"on `evaluation_data/rag_eval_set.json` ({results['question_count']} labelled questions).",
        "",
    ]
    out += retrieval_section(results["retrieval"])
    out += confidence_section(results["retrieval"]["confidence"])
    if results.get("answers"):
        out += answers_section(results["answers"], judged=results["judged"])
    else:
        out += ["## 3. Answers", "Not run (use `--answers rules` or `--answers judge`; needs a Gemini API key).", ""]
    return "\n".join(out)
