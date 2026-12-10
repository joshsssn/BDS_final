# Business Data Science final project: requirement checklist

This page maps every requirement of the course's group project brief, every promise of our proposal
(`proposal/proposal.tex`) and the instructor's written feedback on the proposal (both shared by the instructor, not
stored in this repository) to the file that meets it and to the way it is measured. Result numbers are not copied here: they live in `results/` and in the report, so there is a
single source for every figure.

Summary of the project and of what is new for this course: [README, first section](../../README.md#business-data-science-final-project-new-contributions).

## Instructor feedback

| Feedback | How we address it |
| --- | --- |
| "Very interesting proposal, particularly the combination of GraphRAG, document RAG and fine-tuning." | All three are built and evaluated: GraphRAG (`app/agent/`), document RAG (`rag/`, `data/docs/`), fine-tuning (`classifier/`). |
| "You can build on your Graph Databases project, provided that the new contributions for this course are clearly identified ..." | README table "Inherited vs new", with file paths; only the new parts are evaluated, and the evaluation of the Graph Databases project is not part of our numbers. |
| "... and evaluated independently." | New test set of 20 questions on the real graph and the documents (`eval/`), plus a fresh held-out set of 10 written after the fixes (`eval/questions_fresh.jsonl`), scored by its own script into named folders (`results/rag_eval_v1/` (first run), `results/rag_eval_v2/` (after generic fixes, + `_before_crash_fix`), `results/rag_eval_fresh/` (fresh held-out set, + `_before_crash_fix`)); classifier: 5-fold stratified cross-validation of the fine-tuned model and two baselines (`results/classifier/cv_README.md`, main result) and one held-out split (`results/classifier/README.md`). Each part has its own offline tests (`tests/test_bds_*.py`). |
| "Publicly available professional football statistics are acceptable, provided that no private or sensitive personal information is used." | The graph holds only public Transfermarkt data (CC0): names, clubs, positions, transfers, market values. No salaries, contracts, contacts or health data. Questions about private facts are refused (test item N03, salary). Headlines are public news titles; only headline-level fields are published, no article text. |

## Course brief

| Brief requirement | Where | Status / evidence |
| --- | --- | --- |
| A business need where an AI assistant helps | README "The need", report section 1 | scouts and analysts: profiles, selling clubs, rules, real moves vs gossip |
| RAG: at least 30 documents | `data/docs/` (46 documents: 3 regulations, 43 Wikipedia articles), `data/docs/manifest.csv` | met |
| RAG: answers from the documents, cites its sources | `rag/retrieve.py`, `app/agent/graph.py` (documents node, writer, verifier), citations `Doc:<doc_id>#<section>` | measured by "correct citations" in `results/rag_eval_v1/` (first run), `results/rag_eval_v2/` (after generic fixes, + `_before_crash_fix`), `results/rag_eval_fresh/` (fresh held-out set, + `_before_crash_fix`) |
| RAG: refuses when the answer is not there | `app/agent/scope.py` (deterministic refusals), retrieval score threshold `RAG_MIN_SCORE`, verifier | measured by "correct refusals" in `results/rag_eval_v1/` (first run), `results/rag_eval_v2/` (after generic fixes, + `_before_crash_fix`), `results/rag_eval_fresh/` (fresh held-out set, + `_before_crash_fix`) |
| RAG test set: 20 questions with expected answer, 5 with no answer | `eval/questions.jsonl` (20 items, N01-N05 unanswerable), protocol `eval/README.md` | met; results in `results/rag_eval_v1/`, `results/rag_eval_v2/` and the fresh set `results/rag_eval_fresh/` (report §3.2) |
| Fine-tuning: at least 300 labelled examples, at least 3 categories | `data/headlines/labelled.csv` (1,780 headlines, 4 classes) | met; class counts in `bds_final.ipynb` section 2.3 |
| Fine-tuning: held-out test set never used for training | `data/headlines/test.csv` (20 %); for the single split, only `classifier.evaluate` and `classifier.baselines` read it; validation is carved out of `train.csv` (`classifier/data.py`). The main evaluation is a 5-fold CV (`classifier/cross_validate.py`, `results/classifier/cv_README.md`) in which every headline is held out once and each fold model is retrained without it; the published Hub model never saw `test.csv` | met |
| Compare with the base model and a plain prompt | `classifier/baselines.py` (zero-shot base model, plain LLM prompt), `classifier/evaluate.py` | main result `results/classifier/cv_README.md` (5-fold CV, mean ± sd); single split `results/classifier/README.md` |
| Public demo: Gradio app on a Hugging Face Space | `space/`, <https://huggingface.co/spaces/Joshssn/football-scout-assistant> | question box, headline box, "About / limits" tab |
| Demo handles an input with no answer in the data | refusals in `app/agent/scope.py` and the router; example in the Space ("What fee did Real Madrid pay Tottenham in 2013?") | covered by N01-N05 of the test set |
| Code that runs top to bottom and reproduces the results, with the data or a link | `bds_final.ipynb` (generated by `scripts/make_notebook.py`), data in the repo, graph dump at <https://huggingface.co/datasets/Joshssn/football-scout-graph> | README "Quick start" |
| Report, 5 pages max, PDF | `report/` | need, what we built and why, results with numbers, working and failing examples, next steps, AI-tools note |
| Measured honestly: failures shown and understood | `results/rag_eval_*/report.md` (missing facts and citations per failed question), `results/classifier/errors.csv` and `README.md` (misclassified headlines per system) | the deterministic score is strict on purpose; the LLM judge is reported in its own column |
| Everything in English | code, docs, app, report | the inherited Graph Databases code keeps some French comments |
| No scraping of sites that forbid it; data shareable | `classifier/collect_headlines.py`: RSS feeds and archived copies of the same RSS feeds on the Internet Archive (`--targeted`) only, robots.txt checked per host, rate limited; GDELT-derived headlines from sites disallowing crawlers (talkSPORT, Football365, TEAMtalk) excluded; only headline, URL, source, date and label published (raw feed snapshots kept local). BBC, Guardian and Daily Mail reserve text-and-data mining, so the headline data is shared for this course only (report §2.4) | met, with this caveat |

## Proposal promises

| Promise | Where |
| --- | --- |
| GraphRAG: a LangGraph agent plans up to 6 parameterised graph tool calls and retrieves the exact sub-graph | `app/agent/graph.py`, `app/agent/tools.py` (the document search counts in the same budget of 6) |
| Every claim cites its ids; a deterministic verifier removes unsupported claims | `app/agent/graph.py` verifier, extended to document claims (ids, figures, article numbers, quotes) |
| Document RAG with an embedding index over regulation and Wikipedia chunks; the same router | `rag/` (`BAAI/bge-small-en-v1.5`, hybrid with BM25), router routes `graph`, `documents`, `both` or refuses |
| 20-question test set (5 unanswerable): correct answers, citations, refusals | `eval/`, `results/rag_eval_v1/` (first run), `results/rag_eval_v2/` (after generic fixes, + `_before_crash_fix`), `results/rag_eval_fresh/` (fresh held-out set, + `_before_crash_fix`) |
| Headlines from Guardian, BBC Sport, Sky Sports RSS and GDELT; LLM pre-label, checked by hand; 4 classes | `classifier/collect_headlines.py`, `data/headlines/annotations.csv`, `data/headlines/disagreements.csv`. Deviation: two LLM annotators + LLM adjudicator, then a human check of 304 labels (`data/headlines/human_check.csv`); GDELT dropped, Internet Archive snapshots of the same feeds added (report §2.4) |
| DistilBERT fine-tuned; held-out 20 %; accuracy and macro-F1 vs zero-shot and plain LLM | `classifier/train.py`, `classifier/baselines.py`, `classifier/evaluate.py`, `results/classifier/` |
| Model published | <https://huggingface.co/Joshssn/football-transfer-headline-classifier> (`classifier/hub.py` writes the card from the test metrics) |
| Gradio demo on a public Space with a question box and a headline box | `space/app.py` |
| Example 1: left-backs under 23 below 10 M€ in the Premier League | test item G01 |
| Example 2: three clubs in one season (FIFA RSTP Article 5) | test item D01 |
| Example 3: "Chelsea in talks to sign Benfica midfielder" -> rumour | `bds_final.ipynb`, classifier section (and the Space's headline box) |
| Example 4: "What fee did Real Madrid pay Tottenham in 2013?" -> refuses, data starts in 2015 | test item N01 (`app/agent/scope.py` `coverage_refusal`) |

## Where the results are

| Part | Files |
| --- | --- |
| Assistant test set | `results/rag_eval_v1/`, `results/rag_eval_v2_before_crash_fix/`, `results/rag_eval_v2/` (20 questions) and `results/rag_eval_fresh_before_crash_fix/`, `results/rag_eval_fresh/` (fresh set of 10): `report.md`, `metrics.json`, cached `answers.jsonl` each; `results/rag_eval/` is the default output folder (a copy of v1) |
| Scorer check without network | `results/rag_eval_dryrun/` (fake assistant, two failures on purpose) |
| Headline classifier | 5-fold CV: `results/classifier/cv_README.md`, `cv_metrics.json`, `cv_predictions.csv`; single split: `results/classifier/README.md`, `metrics.json`, `predictions.csv`, `errors.csv`, `confusion_<system>.png` |
| Everything, in order | `bds_final.ipynb` |
