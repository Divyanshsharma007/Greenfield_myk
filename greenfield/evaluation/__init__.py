"""
Evaluation of the RAG module (run with `python -m greenfield.evaluation`).

    metrics.py         hit@k (retrieval@k), recall@k, precision@k, MRR, AUROC, thresholds
    retrieval_eval.py  run labelled questions through a retriever and summarise
    faithfulness.py    answer checks: numeric grounding, LLM judge, key facts, abstention
    runner.py          wiring: temp data folder, retrievers, the real agent, confidence analysis
    report.py          Markdown report
    __main__.py        command line

The labelled questions live in evaluation_data/rag_eval_set.json; reports are
written to evaluation_data/reports/.
"""
