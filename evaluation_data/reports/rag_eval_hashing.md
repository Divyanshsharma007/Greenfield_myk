# RAG evaluation report
Generated 14 Dec 2026 12:46 with `python -m greenfield.evaluation` on `evaluation_data/rag_eval_set.json` (54 labelled questions).

## 1. Retrieval
Embeddings: `hashing` (hashing). Relevance floor in production: 0.1. 42 answerable questions (+ 12 the knowledge base does not answer).

### 1a. Ranking quality (similarity ranking of all chunks, no floor)
| k | hit@k (retrieval@k) | recall@k | precision@k | max possible precision@k |
|---|---|---|---|---|
| 1 | 73.8% | 71.4% | 73.8% | 100.0% |
| 3 | 85.7% | 85.7% | 31.0% | 35.7% |
| 5 | 92.9% | 92.9% | 20.0% | 21.4% |

MRR: **0.806**. Most questions have one relevant section, so precision@k is capped at the 'max possible' column; read precision@k relative to that cap.

By question kind:
| kind | questions | hit@1 | hit@3 | recall@3 |
|---|---|---|---|---|
| direct | 27 | 81.5% | 92.6% | 92.6% |
| multi-section | 3 | 66.7% | 100.0% | 100.0% |
| noisy | 3 | 66.7% | 66.7% | 66.7% |
| paraphrase | 9 | 55.6% | 66.7% | 66.7% |

Top-1 misses (right section not ranked first):

- `hours-1` "What time do you open on Saturday?": expected ['Hours'], got ['Loaner Cars', 'Hours', 'Contact'] (top score 0.105)
- `hours-3` "What are your weekday hours?": expected ['Hours'], got ['Cancellation Policy', 'Contact', 'Waiting Area'] (top score 0.283)
- `hours-6` "What are your opening hours?": expected ['Hours'], got ['Cancellation Policy', 'Contact', 'Waiting Area'] (top score 0.283)
- `price-3` "How long does a general service take?": expected ['Services & Pricing'], got ['Pick-up & Drop', 'Services & Pricing', 'Waiting Area'] (top score 0.231)
- `wait-4` "Can I wait there during a tyre rotation?": expected ['Waiting Area', 'Services & Pricing'], got ['Contact', 'Services & Pricing', 'Waiting Area'] (top score 0.177)
- `cancel-2` "Is there a fee if I cancel at the last minute?": expected ['Cancellation Policy'], got ['Contact', 'Payment', 'Pick-up & Drop'] (top score 0.000)
- `cancel-4` "Until when can I cancel for free?": expected ['Cancellation Policy'], got ['Pick-up & Drop', 'Waiting Area', 'Cancellation Policy'] (top score 0.129)
- `pickup-2` "Can you collect my car from home for an oil change?": expected ['Pick-up & Drop'], got ['Services & Pricing', 'Contact', 'Payment'] (top score 0.106)
- `pickup-3` "How far away do you pick up cars?": expected ['Pick-up & Drop'], got ['Contact', 'Payment', 'Pick-up & Drop'] (top score 0.000)
- `contact-2` "How can I get in touch with the service department?": expected ['Contact'], got ['Services & Pricing', 'Pick-up & Drop', 'Waiting Area'] (top score 0.184)
- `noisy-1` "wat time u open on sat": expected ['Hours'], got ['Contact', 'Loaner Cars', 'Payment'] (top score 0.158)

### 1b. Production retriever (what the LLM sees: floor + MMR, top 3)
| metric | value |
|---|---|
| hit@3 | 76.2% |
| recall@3 | 76.2% |
| precision@3 | 27.8% |
| context precision (relevant share of what is returned) | 74.3% |
| sections returned per answerable question | 1.40 |
| false abstentions (answerable, nothing returned) | 11.9% |
| correct abstentions (unanswerable, nothing returned) | 91.7% |

Unanswerable questions that still retrieved passages: none-3. For these, the grounding instruction (answer only from the passages, otherwise the fallback sentence) and the confidence level are what keep the answer honest.

### 1c. Keyword retriever (offline fallback) as a baseline
| metric | keyword | vector |
|---|---|---|
| hit@1 | 83.3% | 73.8% |
| hit@3 | 97.6% | 85.7% |
| MRR | 0.905 | 0.806 |
| correct abstentions | 58.3% | 91.7% |

## 2. Confidence
Signal: the best similarity score of a question. AUROC (answerable vs unanswerable): **0.924** (1.0 = perfect separation, 0.5 = chance). Answerable scores 0.000–0.596; unanswerable 0.000–0.225.

If the relevance floor were set to *t*:
| floor t | answerable questions answered | unanswerable questions blocked | balanced accuracy |
|---|---|---|---|
| 0.02 | 92.9% | 91.7% | 92.3% |
| 0.05 | 92.9% | 91.7% | 92.3% |
| 0.1 | 88.1% | 91.7% | 89.9% |
| 0.15 | 64.3% | 91.7% | 78.0% |
| 0.2 | 50.0% | 91.7% | 70.8% |
| 0.3 | 28.6% | 100.0% | 64.3% |

Best single floor on this set: 0.053 (answers 92.9%, blocks 91.7%). A single floor has to trade one against the other, so the chatbot keeps a lower floor and reports a confidence level instead.

## 3. Answers
Not run (use `--answers rules` or `--answers judge`; needs a Gemini API key).
