# RAG evaluation report
Generated 14 Dec 2026 13:02 with `python -m greenfield.evaluation` on `evaluation_data/rag_eval_set.json` (54 labelled questions).

## 1. Retrieval
Embeddings: `models/gemini-embedding-001@768` (gemini). Relevance floor in production: 0.6. 42 answerable questions (+ 12 the knowledge base does not answer).

### 1a. Ranking quality (similarity ranking of all chunks, no floor)
| k | hit@k (retrieval@k) | recall@k | precision@k | max possible precision@k |
|---|---|---|---|---|
| 1 | 88.1% | 84.5% | 88.1% | 100.0% |
| 3 | 100.0% | 96.4% | 33.3% | 35.7% |
| 5 | 100.0% | 98.8% | 21.0% | 21.4% |

MRR: **0.940**. Most questions have one relevant section, so precision@k is capped at the 'max possible' column; read precision@k relative to that cap.

By question kind:
| kind | questions | hit@1 | hit@3 | recall@3 |
|---|---|---|---|---|
| direct | 27 | 88.9% | 100.0% | 100.0% |
| multi-section | 3 | 100.0% | 100.0% | 50.0% |
| noisy | 3 | 100.0% | 100.0% | 100.0% |
| paraphrase | 9 | 77.8% | 100.0% | 100.0% |

Top-1 misses (right section not ranked first):

- `price-3` "How long does a general service take?": expected ['Services & Pricing'], got ['Pick-up & Drop', 'Services & Pricing', 'Loaner Cars'] (top score 0.681)
- `price-6` "How long does the AC check and refill take?": expected ['Services & Pricing'], got ['Waiting Area', 'Services & Pricing', 'Loaner Cars'] (top score 0.639)
- `price-8` "Are taxes included in your prices?": expected ['Services & Pricing'], got ['Payment', 'Services & Pricing', 'Cancellation Policy'] (top score 0.605)
- `price-9` "Will I pay extra if parts need replacing?": expected ['Services & Pricing'], got ['Loaner Cars', 'Services & Pricing', 'Pick-up & Drop'] (top score 0.672)
- `pickup-3` "How far away do you pick up cars?": expected ['Pick-up & Drop'], got ['Loaner Cars', 'Pick-up & Drop', 'Hours'] (top score 0.673)

### 1b. Production retriever (what the LLM sees: floor + MMR, top 3)
| metric | value |
|---|---|
| hit@3 | 97.6% |
| recall@3 | 94.0% |
| precision@3 | 32.5% |
| context precision (relevant share of what is returned) | 48.4% |
| sections returned per answerable question | 2.43 |
| false abstentions (answerable, nothing returned) | 0.0% |
| correct abstentions (unanswerable, nothing returned) | 16.7% |

Unanswerable questions that still retrieved passages: none-1, none-2, none-3, none-6, none-7, none-8, none-9, none-10, none-11, none-12. For these, the grounding instruction (answer only from the passages, otherwise the fallback sentence) and the confidence level are what keep the answer honest.

### 1c. Keyword retriever (offline fallback) as a baseline
| metric | keyword | vector |
|---|---|---|
| hit@1 | 83.3% | 88.1% |
| hit@3 | 97.6% | 100.0% |
| MRR | 0.905 | 0.940 |
| correct abstentions | 58.3% | 16.7% |

## 2. Confidence
Signal: the best similarity score of a question. AUROC (answerable vs unanswerable): **0.967** (1.0 = perfect separation, 0.5 = chance). Answerable scores 0.605–0.762; unanswerable 0.559–0.659.

If the relevance floor were set to *t*:
| floor t | answerable questions answered | unanswerable questions blocked | balanced accuracy |
|---|---|---|---|
| 0.55 | 100.0% | 0.0% | 50.0% |
| 0.6 | 100.0% | 16.7% | 58.3% |
| 0.62 | 97.6% | 50.0% | 73.8% |
| 0.64 | 92.9% | 83.3% | 88.1% |
| 0.66 | 85.7% | 100.0% | 92.9% |
| 0.68 | 59.5% | 100.0% | 79.8% |
| 0.7 | 45.2% | 100.0% | 72.6% |

Best single floor on this set: 0.6611 (answers 85.7%, blocks 100.0%). A single floor has to trade one against the other, so the chatbot keeps a lower floor and reports a confidence level instead.

Confidence levels as assigned by the chatbot (high >= 0.7, medium >= 0.66, low = above the floor but below medium, none = nothing retrieved):
| level | questions | answerable | unanswerable | top-1 correct (answerable) |
|---|---|---|---|---|
| high | 19 | 19 | 0 | 100.0% |
| medium | 17 | 17 | 0 | 82.4% |
| low | 16 | 6 | 10 | 66.7% |
| none | 2 | 0 | 2 | n/a |

Note: the bands were chosen on this same question set, so these numbers are in-sample; a held-out set would give an unbiased estimate.

## 3. Answers: faithfulness and correctness (real agent, FAQ cache off)
| metric | value |
|---|---|
| questions answered (errors) | 54 (0) |
| search tool used before answering | 92.6% |
| faithfulness of factual answers (LLM judge: supported claims / claims) | 100.0% |
| fully faithful answers (every claim supported) | 100.0% |
| numeric grounding (numbers found in retrieved text) | 100.0% |
| key-fact recall (answerable questions) | 100.0% |
| correct abstention (unanswerable: fallback sentence or polite scope decline) | 100.0% (8 fallback, 4 declined) |
| false abstention (answerable questions) | 0.0% |

Outcome by confidence level:
| level | questions | unanswerable | abstained | key-fact recall | faithfulness |
|---|---|---|---|---|---|
| high | 17 | 0 | 0 | 100.0% | 100.0% |
| medium | 20 | 1 | 1 | 100.0% | 100.0% |
| low | 12 | 6 | 6 | 100.0% | 100.0% |
| keyword/no-search | 5 | 5 | 5 | n/a | n/a |
