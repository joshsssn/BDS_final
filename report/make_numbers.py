"""Write report/numbers.tex: every number quoted in the report, read from the result files.

No number of the report is typed by hand. This script reads the data and result files of the project and writes
one ``\\newcommand`` per number (plus a few ready-made table rows). A file that does not exist yet, or a field it
does not have, gives a red ``??`` in the PDF, so that a missing result is visible rather than silently wrong.

Sources
-------
- ``data/graph_dump/manifest.json``: node and relationship counts of the Neo4j graph (inherited);
- ``data/docs/manifest.csv`` and ``data/docs/*.txt``: the document corpus (documents, kinds, words);
- ``data/rag_index/meta.json`` and ``rag/retrieve.py``: chunks, embedding model, retrieval constants;
- ``data/headlines/raw.csv``, ``annotations.csv``, ``labelled.csv``, ``train.csv``, ``test.csv``: the headline
  dataset (pools, class counts per sample, inter-annotator agreement and Cohen's kappa);
- ``data/headlines/human_check.csv`` (review scope) and ``human_check_summary.json`` (corrections, after review);
- ``results/classifier/metrics.json``, ``train_log.json``, ``predictions.csv``, ``predictions_llm.json``: the
  classifier (3 systems, per class, and on the ``rss_random`` part of the test set, computed here);
- ``results/classifier/cv_metrics.json``: the stratified k-fold cross-validation (mean and sd over folds);
- ``results/rag_eval_v1``, ``rag_eval_v2`` and ``rag_eval_fresh`` (and their ``_before_crash_fix`` archives),
  ``metrics.json``: the assistant.

Usage: ``python report/make_numbers.py`` (from the repository root or anywhere).
"""

from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "numbers.tex"
HEAD = ROOT / "data" / "headlines"
CLF = ROOT / "results" / "classifier"
LABELS = ["rumour", "confirmed", "denied_collapsed", "not_transfer"]
LABEL_KEY = {"rumour": "Rumour", "confirmed": "Confirmed", "denied_collapsed": "Denied", "not_transfer": "Not"}
SYSTEMS = {"finetuned": "Ft", "zeroshot": "Zs", "llm": "Llm"}
RUNS = {"VOne": "rag_eval_v1", "VTwoPre": "rag_eval_v2_before_crash_fix", "VTwo": "rag_eval_v2",
        "FreshPre": "rag_eval_fresh_before_crash_fix", "Fresh": "rag_eval_fresh"}
CATEGORIES = {"graph": "Graph", "documents": "Docs", "both": "Both", "no_answer": "None"}
MISSING = r"\missing"

macros: dict[str, str] = {}
problems: list[str] = []


# ---------------------------------------------------------------- helpers
def put(name: str, value) -> None:
    """Record one macro; None means missing (red ??)."""
    if not re.fullmatch(r"[A-Za-z]+", name):
        raise ValueError(f"bad macro name {name!r}: letters only")
    macros[name] = MISSING if value is None else str(value)


def missing(name: str, why: str) -> None:
    put(name, None)
    problems.append(f"{name}: {why}")


def load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except json.JSONDecodeError as error:
        problems.append(f"{path.relative_to(ROOT)}: invalid JSON ({error})")
        return None


def load_csv(path: Path) -> list[dict] | None:
    if not path.exists():
        return None
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def get(obj, *keys):
    for key in keys:
        if not isinstance(obj, dict) or key not in obj:
            return None
        obj = obj[key]
    return obj


def thousands(n) -> str | None:
    return None if n is None else f"{int(n):,}".replace(",", "{,}")


def dec(x, digits: int = 2) -> str | None:
    return None if x is None else f"{float(x):.{digits}f}"


def pct(x, digits: int = 0) -> str | None:
    return None if x is None else f"{100 * float(x):.{digits}f}\\,\\%"


def frac(correct, total) -> str | None:
    return None if correct is None or total is None else f"{correct}/{total}"


def label_f(label: str) -> str:
    """Suffix of the per-class F1 macros: F + class key (FRumour, FDenied...)."""
    return "F" + LABEL_KEY[label]


def tex_escape(text: str) -> str:
    repl = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
            "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(repl.get(c, c) for c in text)


def macro_f1_and_acc(gold: list[str], pred: list[str]) -> tuple[float, float, dict]:
    """Accuracy, macro-F1 over the labels present in gold or pred, per-class F1 (same as sklearn's defaults)."""
    from sklearn.metrics import accuracy_score, f1_score  # pylint: disable=import-outside-toplevel
    labels = [lab for lab in LABELS if lab in set(gold) | set(pred)]
    per = f1_score(gold, pred, labels=labels, average=None, zero_division=0)
    return (accuracy_score(gold, pred), f1_score(gold, pred, labels=labels, average="macro", zero_division=0),
            dict(zip(labels, per)))


# ---------------------------------------------------------------- graph (inherited)
def graph() -> None:
    manifest = load_json(ROOT / "data" / "graph_dump" / "manifest.json")
    put("NGraphNodes", thousands(get(manifest, "counts", "nodes")))
    put("NGraphRels", thousands(get(manifest, "counts", "relationships")))


# ---------------------------------------------------------------- documents
def documents() -> None:
    rows = load_csv(ROOT / "data" / "docs" / "manifest.csv")
    if rows is None:
        for name in ("NDocs", "NDocsReg", "NDocsWiki", "NDocWords"):
            missing(name, "data/docs/manifest.csv not found")
    else:
        kinds = Counter(r["kind"] for r in rows)
        put("NDocs", len(rows))
        put("NDocsReg", kinds.get("regulation", 0))
        put("NDocsWiki", kinds.get("wikipedia", 0))
        words = 0
        for r in rows:
            path = ROOT / "data" / "docs" / f"{r['doc_id']}.txt"
            if path.exists():
                words += len(path.read_text(encoding="utf-8").split())
            else:
                problems.append(f"document {r['doc_id']} listed in the manifest but missing")
        put("NDocWords", thousands(round(words, -3)))
    meta = load_json(ROOT / "data" / "rag_index" / "meta.json")
    put("NChunks", thousands(get(meta, "n_chunks")))
    model = get(meta, "model")
    put("EmbModel", None if model is None else r"\texttt{" + tex_escape(model) + "}")
    put("EmbDim", get(meta, "dimension"))
    put("ChunkTarget", get(meta, "chunking", "target_words"))
    put("ChunkMax", get(meta, "chunking", "max_words"))
    put("ChunkOverlap", get(meta, "chunking", "overlap_words"))
    retrieve = ROOT / "rag" / "retrieve.py"
    source = retrieve.read_text(encoding="utf-8") if retrieve.exists() else ""
    for name, const in (("RagDenseWeight", "DENSE_WEIGHT"), ("RagMinScore", "DEFAULT_MIN_SCORE"),
                        ("RagContextExtra", "CONTEXT_EXTRA")):
        match = re.search(rf"^{const}\s*=\s*([0-9.]+)", source, re.M)
        put(name, match.group(1) if match else None)


# ---------------------------------------------------------------- headlines
def excluded_sources() -> set[str] | None:
    """EXCLUDED_SOURCES of classifier/build_dataset.py, read from its source (no import, no side effect)."""
    path = ROOT / "classifier" / "build_dataset.py"
    if not path.exists():
        return None
    match = re.search(r"^EXCLUDED_SOURCES\s*=\s*\{([^}]*)\}", path.read_text(encoding="utf-8"), re.M)
    return set(re.findall(r"[\"']([^\"']+)[\"']", match.group(1))) if match else None


def headlines() -> None:  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    raw = load_csv(HEAD / "raw.csv")
    ann = load_csv(HEAD / "annotations.csv")
    lab = load_csv(HEAD / "labelled.csv")
    train = load_csv(HEAD / "train.csv")
    test = load_csv(HEAD / "test.csv")

    if raw is not None:
        archive = sum(r["source"].endswith("_archive") for r in raw)
        put("NRawRss", thousands(len(raw) - archive))
        put("NRawArchive", thousands(archive))
        put("NRawAll", thousands(len(raw)))
        live_sources = sorted({r["source"] for r in raw if not r["source"].endswith("_archive")})
        put("NRssSources", len(live_sources))
    else:
        for name in ("NRawRss", "NRawArchive", "NRawAll", "NRssSources"):
            missing(name, "data/headlines/raw.csv not found")

    if ann is not None:
        put("NAnnotated", thousands(len(ann)))
        if raw is not None:
            archive_ids = {r["id"] for r in raw if r["source"].endswith("_archive")}
            put("NAnnotRss", thousands(sum(a["id"] not in archive_ids for a in ann)))
            put("NAnnotArchive", thousands(sum(a["id"] in archive_ids for a in ann)))
        # agreement on the headlines that are in the dataset (labelled.csv), so it matches the other counts
        kept_ids = {r["id"] for r in lab} if lab is not None else {a["id"] for a in ann}
        kept = [a for a in ann if a["id"] in kept_ids]
        a_lab = [a["label_a"] for a in kept]
        b_lab = [a["label_b"] for a in kept]
        agree = sum(x == y for x, y in zip(a_lab, b_lab))
        put("AnnAgree", pct(agree / len(kept), 1))
        put("NDisagree", len(kept) - agree)
        try:
            from sklearn.metrics import cohen_kappa_score  # pylint: disable=import-outside-toplevel
            put("AnnKappa", dec(cohen_kappa_score(a_lab, b_lab), 2))
        except ImportError:
            missing("AnnKappa", "scikit-learn not installed")
        put("NDropped", sum(a["final"] == "drop" for a in ann))
        excluded = excluded_sources()
        if raw is not None and excluded is not None:
            source_of = {r["id"]: r["source"] for r in raw}
            # same rule as classifier/build_dataset.py: annotated, not dropped, source in EXCLUDED_SOURCES
            put("NExcluded", sum(source_of.get(a["id"]) in excluded and a["final"] != "drop" for a in ann))
            put("NExcludedRaw", sum(r["source"] in excluded for r in raw))
        else:
            missing("NExcluded", "EXCLUDED_SOURCES not found in classifier/build_dataset.py")
            put("NExcludedRaw", None)
    else:
        for name in ("NAnnotated", "NAnnotRss", "NAnnotArchive", "AnnAgree", "NDisagree", "AnnKappa", "NDropped"):
            missing(name, "data/headlines/annotations.csv not found")

    if lab is not None:
        put("NLabelled", thousands(len(lab)))
        put("NLabRssSources", len({r["source"] for r in lab if r.get("sample") == "rss_random"}))
        put("NAdjudicated", sum(r["label_method"] == "adjudicated" for r in lab))
        rows = []
        for sample, key in (("rss_random", "Rss"), ("targeted_archive", "Arch")):
            part = [r for r in lab if r.get("sample") == sample]
            counts = Counter(r["label"] for r in part)
            put(f"NLab{key}", thousands(len(part)))
            for label in LABELS:
                put(f"NLab{key}{LABEL_KEY[label]}", thousands(counts.get(label, 0)))
            put(f"PctLab{key}Transfer",
                pct(1 - counts.get("not_transfer", 0) / len(part), 0) if part else None)
            name = r"random live RSS" if sample == "rss_random" else r"targeted archive"
            rows.append(f"{name} & {len(part):,} & " + " & ".join(f"{counts.get(lab_, 0):,}" for lab_ in LABELS)
                        + r" \\")
        counts = Counter(r["label"] for r in lab)
        for label in LABELS:
            put(f"NLab{LABEL_KEY[label]}", thousands(counts.get(label, 0)))
        rows.append(r"\midrule all & " + f"{len(lab):,} & " + " & ".join(f"{counts.get(x, 0):,}" for x in LABELS)
                    + r" \\")
        put("RowsLabelCounts", "\n".join(rows).replace(",", "{,}"))
        archive_sources = Counter(r["source"] for r in lab if r.get("sample") == "targeted_archive")
        for src, key in (("bbc_archive", "Bbc"), ("dailymail_archive", "Mail"), ("skysports_archive", "Sky")):
            put(f"NArch{key}", archive_sources.get(src, 0))
    else:
        missing("NLabelled", "data/headlines/labelled.csv not found")

    put("NTrain", thousands(len(train)) if train is not None else None)
    if test is not None:
        put("NTest", thousands(len(test)))
        for sample, key in (("rss_random", "Rss"), ("targeted_archive", "Arch")):
            put(f"NTest{key}", sum(r.get("sample") == sample for r in test))
        counts = Counter(r["label"] for r in test)
        for label in LABELS:
            put(f"NTest{LABEL_KEY[label]}", counts.get(label, 0))
        rss = Counter(r["label"] for r in test if r.get("sample") == "rss_random")
        for label in LABELS:
            put(f"NTestRss{LABEL_KEY[label]}", rss.get(label, 0))
    else:
        missing("NTest", "data/headlines/test.csv not found")


def human_check() -> None:
    """Review scope: the rows actually reviewed (summary, after review) or else the planned sheet."""
    sheet = load_csv(HEAD / "human_check.csv")
    summary = load_json(HEAD / "human_check_summary.json")
    if sheet is None:
        for name in ("HcReviewed", "HcDisagree", "HcSample", "HcAiFlagged", "HcAiReviewed"):
            missing(name, "data/headlines/human_check.csv not found")
    else:
        flagged = [r for r in sheet if (r.get("ai_suggestion") or "").strip()
                   and r["ai_suggestion"].strip() != r["current_label"]]
        put("HcAiFlagged", len(flagged) if "ai_suggestion" in sheet[0] else None)
        put("HcAiReviewed", sum(bool((r.get("ai_suggestion") or "").strip()) for r in sheet)
            if "ai_suggestion" in sheet[0] else None)
        rows = sheet
        if summary is not None and "reviewed" in sheet[0]:
            rows = [r for r in sheet if (r.get("reviewed") or "").strip() == "1"]  # rows the human actually reviewed
        counts = Counter(r["current_label"] for r in rows if r["why"] != "disagreement")
        for label in LABELS:
            put(f"HcSample{LABEL_KEY[label]}", counts.get(label, 0))
        put("HcPlanned", len(sheet))
    if summary is not None:
        put("HcReviewed", get(summary, "reviewed"))
        put("HcDisagree", get(summary, "reviewed_disagreements"))
        put("HcSample", get(summary, "reviewed_sample"))
    elif sheet is not None:
        put("HcReviewed", len(sheet))
        put("HcDisagree", sum(r["why"] == "disagreement" for r in sheet))
        put("HcSample", sum(r["why"] != "disagreement" for r in sheet))
    for name, key in (("HcCorrected", "corrected"), ("HcCorrectedDisagree", "corrected_disagreements"),
                      ("HcCorrectedSample", "corrected_sample")):
        value = get(summary, key)
        if value is None:
            missing(name, "data/headlines/human_check_summary.json not written yet (human review pending)")
        else:
            put(name, value)
    reviewed = get(summary, "reviewed")
    corrected = get(summary, "corrected")
    put("HcCorrectedPct", pct(corrected / reviewed, 1) if reviewed and corrected is not None else None)
    sample_n, sample_fix = get(summary, "reviewed_sample"), get(summary, "corrected_sample")
    put("HcSampleErrPct", pct(sample_fix / sample_n, 1) if sample_n and sample_fix is not None else None)


# ---------------------------------------------------------------- classifier
def classifier() -> None:  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    metrics = load_json(CLF / "metrics.json")
    if metrics is None:
        problems.append("results/classifier/metrics.json not found")
    put("ClfNTest", get(metrics, "n_test"))
    rows = []
    names = {"finetuned": "Fine-tuned DistilBERT (ours)", "zeroshot": "Zero-shot NLI (DistilBERT-MNLI)",
             "llm": r"Plain LLM prompt (\texttt{qwen3.7-flash})"}
    for system, key in SYSTEMS.items():
        sysm = get(metrics, "systems", system)
        if sysm is None:
            problems.append(f"classifier system {system!r} not in metrics.json")
        put(f"Clf{key}Acc", dec(get(sysm, "accuracy"), 3))
        put(f"Clf{key}MF", dec(get(sysm, "macro_f1"), 3))
        cells = [dec(get(sysm, "accuracy"), 3), dec(get(sysm, "macro_f1"), 3)]
        for label in LABELS:
            f1 = dec(get(sysm, "per_class", label, "f1"), 2)
            put(f"Clf{key}F{LABEL_KEY[label]}", f1)
            cells.append(f1)
        rows.append(names[system] + " & " + " & ".join(MISSING if c is None else c for c in cells))
    # rss_random / targeted_archive parts of the test set, computed from the per-headline predictions
    preds = load_csv(CLF / "predictions.csv")
    sample_of = {r["id"]: r.get("sample") for r in (load_csv(HEAD / "labelled.csv") or [])}
    for r in load_csv(HEAD / "test.csv") or []:
        sample_of.setdefault(r["id"], r.get("sample"))
    for system, key in SYSTEMS.items():
        for sample, skey in (("rss_random", "Rss"), ("targeted_archive", "Arch")):
            part = [p for p in preds or [] if sample_of.get(p["id"]) == sample and p.get(system)]
            if not part:
                put(f"Clf{key}{skey}Acc", None)
                put(f"Clf{key}{skey}MF", None)
                continue
            acc, mf1, _ = macro_f1_and_acc([p["gold"] for p in part], [p[system] for p in part])
            put(f"Clf{key}{skey}Acc", dec(acc, 3))
            put(f"Clf{key}{skey}MF", dec(mf1, 3))
            if system == "finetuned":
                put(f"ClfN{skey}", len(part))
    for i, (system, key) in enumerate(SYSTEMS.items()):
        rows[i] += " & " + " & ".join(macros[f"Clf{key}{s}{m}"] for s in ("Rss",) for m in ("Acc", "MF")) + r" \\"
    put("RowsClassifier", "\n".join(rows))
    # confusion counts per system: Cm<System><Gold><Pred> (CmRumNot etc. without system = fine-tuned)
    short = {"rumour": "Rum", "confirmed": "Conf", "denied_collapsed": "Den", "not_transfer": "Not"}
    for system, key in SYSTEMS.items():
        cm = get(metrics, "systems", system, "confusion_matrix")
        idx = {lab: i for i, lab in enumerate(cm["labels"])} if cm else {}
        m = cm["matrix"] if cm else None
        put(f"Clf{key}Errors", sum(m[i][j] for i in range(len(m)) for j in range(len(m)) if i != j) if m else None)
        for g in LABELS:
            for p in LABELS:
                value = m[idx[g]][idx[p]] if m and g in idx and p in idx else None
                put(f"Cm{key}{short[g]}{short[p]}", value)
                if system == "finetuned":
                    put(f"Cm{short[g]}{short[p]}", value)
    log = load_json(CLF / "train_log.json")
    put("TrainN", thousands(get(log, "n_train")))
    put("TrainNVal", get(log, "n_val"))
    put("TrainBestEpoch", get(log, "best_epoch"))
    put("TrainValMF", dec(get(log, "best_val", "val_macro_f1"), 3))
    secs = get(log, "train_seconds")
    put("TrainSeconds", None if secs is None else round(secs))
    put("TrainGpu", None if get(log, "gpu") is None else tex_escape(get(log, "gpu").replace("NVIDIA GeForce ", "")))
    for name, key in (("TrainMaxLen", "max_len"), ("TrainBatch", "batch_size"), ("TrainEpochs", "epochs"),
                      ("TrainLr", "lr")):
        value = get(log, "config", key)
        put(name, None if value is None else (f"{value:.0e}".replace("e-0", "e-") if key == "lr" else value))
    # comparison words, so that the text never states a direction the numbers contradict
    def compare(a: str, b: str) -> str | None:
        x, y = macros.get(a), macros.get(b)
        if x in (None, MISSING) or y in (None, MISSING):
            return None
        return "above" if float(x) > float(y) else "below" if float(x) < float(y) else "equal to"
    put("ClfFtVsLlm", compare("ClfFtMF", "ClfLlmMF"))
    put("ClfFtVsLlmRss", compare("ClfFtRssMF", "ClfLlmRssMF"))
    put("ClfFtVsLlmArch", compare("ClfFtArchMF", "ClfLlmArchMF"))
    for label in LABELS:
        put(f"ClfFtVsLlm{LABEL_KEY[label]}", compare(f"ClfFt{label_f(label)}", f"ClfLlm{label_f(label)}"))
    llm = load_json(CLF / "predictions_llm.json")
    put("ClfLlmFallbacks", get(llm, "fallbacks"))
    put("ClfLlmCalls", get(llm, "calls_batches"))
    put("ClfLlmSeconds", None if get(llm, "seconds") is None else round(get(llm, "seconds")))
    put("ClfLlmN", get(llm, "n"))
    put("ClfLlmRequested", get(llm, "requested"))
    zs = load_json(CLF / "predictions_zeroshot.json")
    put("ClfZsSeconds", dec(get(zs, "seconds"), 1))


def classifier_cv() -> None:  # pylint: disable=too-many-locals,too-many-statements
    """Stratified k-fold cross-validation (results/classifier/cv_metrics.json): mean and sample sd over folds."""
    cv = load_json(CLF / "cv_metrics.json")
    if cv is None:
        problems.append("results/classifier/cv_metrics.json not found (run python -m classifier.cross_validate)")
    put("ClfCvK", get(cv, "n_folds"))
    put("ClfCvN", thousands(get(cv, "n")))
    sizes = get(cv, "fold_sizes")
    put("ClfCvFoldSize", None if not sizes else (f"{min(sizes)}" if min(sizes) == max(sizes)
                                                  else f"{min(sizes)}--{max(sizes)}"))
    folds_ft = get(cv, "systems", "finetuned", "folds") or []
    den = [get(f, "per_class", "denied_collapsed", "support") for f in folds_ft]
    put("ClfCvNDeniedFold", None if not den or None in den else
        (f"{min(den)}" if min(den) == max(den) else f"{min(den)}--{max(den)}"))
    names = {"finetuned": "Fine-tuned DistilBERT (ours)", "zeroshot": "Zero-shot NLI (DistilBERT-MNLI)",
             "llm": "Plain LLM prompt (Qwen)"}

    def pm(stat, digits: int) -> str | None:
        m, s = get(stat, "mean"), get(stat, "std")
        return None if m is None or s is None else f"{m:.{digits}f}\\,{{\\scriptsize$\\pm${s:.{digits}f}}}"

    rows = []
    for system, key in SYSTEMS.items():
        summ = get(cv, "systems", system, "summary")
        if cv is not None and summ is None:
            problems.append(f"classifier system {system!r} not in cv_metrics.json")
        cells = []
        for metric, mkey, digits in (("accuracy", "Acc", 3), ("macro_f1", "MF", 3)):
            put(f"Clf{key}Cv{mkey}", dec(get(summ, metric, "mean"), 3))
            put(f"Clf{key}Cv{mkey}Sd", dec(get(summ, metric, "std"), 3))
            cells.append(pm(get(summ, metric), digits))
        for label in LABELS:
            stat = get(summ, "per_class_f1", label)
            put(f"Clf{key}CvF{LABEL_KEY[label]}", dec(get(stat, "mean"), 2))
            put(f"Clf{key}CvF{LABEL_KEY[label]}Sd", dec(get(stat, "std"), 2))
            cells.append(pm(stat, 2))
        cells.append(macros.get(f"Clf{key}MF"))  # single held-out split, secondary
        rows.append(names[system] + " & " + " & ".join(MISSING if c in (None, MISSING) else c for c in cells)
                    + r" \\")
        cm = get(cv, "systems", system, "pooled", "confusion_matrix")
        short = {"rumour": "Rum", "confirmed": "Conf", "denied_collapsed": "Den", "not_transfer": "Not"}
        idx = {lab: i for i, lab in enumerate(cm["labels"])} if cm else {}
        for g in LABELS:
            for p in LABELS:
                put(f"CmCv{key}{short[g]}{short[p]}", cm["matrix"][idx[g]][idx[p]] if cm else None)
    put("RowsClassifierCv", "\n".join(rows))

    # comparison words from the CV means; "clearly" only when the gap exceeds both systems' fold sd
    def compare(a: str, b: str) -> str | None:
        x, y = macros.get(a), macros.get(b)
        if x in (None, MISSING) or y in (None, MISSING):
            return None
        return "above" if float(x) > float(y) else "below" if float(x) < float(y) else "equal to"

    put("ClfCvFtVsLlm", compare("ClfFtCvMF", "ClfLlmCvMF"))
    for label in LABELS:
        put(f"ClfCvFtVsLlm{LABEL_KEY[label]}", compare(f"ClfFtCvF{LABEL_KEY[label]}", f"ClfLlmCvF{LABEL_KEY[label]}"))
    ft, llm = get(cv, "systems", "finetuned", "summary", "macro_f1"), get(cv, "systems", "llm", "summary", "macro_f1")
    if ft and llm:
        gap = abs(ft["mean"] - llm["mean"])
        put("ClfCvGap", dec(gap, 3))
        put("ClfCvGapVsSd", "larger than" if gap > max(ft["std"], llm["std"]) else "within")
    else:
        put("ClfCvGap", None)
        put("ClfCvGapVsSd", None)
    ft_fold_mf = [f.get("macro_f1") for f in folds_ft if f.get("macro_f1") is not None]
    put("ClfFtCvMFMin", dec(min(ft_fold_mf), 3) if ft_fold_mf else None)
    put("ClfFtCvMFMax", dec(max(ft_fold_mf), 3) if ft_fold_mf else None)
    folds_llm = get(cv, "systems", "llm", "folds") or []
    if folds_ft and len(folds_ft) == len(folds_llm):
        wins = sum(b["macro_f1"] > a["macro_f1"] for a, b in zip(folds_ft, folds_llm))
        put("ClfCvLlmWins", f"{wins} of {len(folds_ft)}")
    else:
        put("ClfCvLlmWins", None)
    stats = get(cv, "llm_stats")
    put("ClfCvLlmRequested", get(stats, "requested"))
    put("ClfCvLlmFallbacks", get(stats, "fallbacks"))
    secs = sum(f.get("train_seconds") or 0 for f in get(cv, "finetuned_folds") or [])
    put("ClfCvTrainMinutes", round(secs / 60) if secs else None)


# ---------------------------------------------------------------- assistant evaluation
def rag() -> None:
    status_lines = []
    for key, folder in RUNS.items():
        metrics = load_json(ROOT / "results" / folder / "metrics.json")
        if metrics is None:
            problems.append(f"results/{folder}/metrics.json not found (evaluation not run yet)")
        overall = get(metrics, "overall")
        put(f"Rag{key}N", get(overall, "questions"))
        for name, field in (("Ans", "answer"), ("Cit", "citations"), ("Ref", "refusal")):
            put(f"Rag{key}{name}", frac(get(overall, field, "correct"), get(overall, field, "total")))
            put(f"Rag{key}{name}Pct", pct(get(overall, field, "rate")))
        put(f"Rag{key}Judge", frac(get(overall, "judge", "correct"), get(overall, "judge", "total"))
            if get(overall, "judge", "total") else ("not run" if metrics is not None else None))
        put(f"Rag{key}LatMed", dec(get(overall, "latency_p50_s"), 1))
        put(f"Rag{key}LatHigh", dec(get(overall, "latency_p95_s"), 1))
        put(f"Rag{key}Errors", get(overall, "errors"))
        for cat, ckey in CATEGORIES.items():
            block = get(metrics, "by_category", cat)
            if metrics is not None and block is None:
                put(f"Rag{key}Ans{ckey}", "--")
                put(f"Rag{key}Cit{ckey}", "--")
                put(f"Rag{key}Ref{ckey}", "--")
                continue
            put(f"Rag{key}Ans{ckey}", frac(get(block, "answer", "correct"), get(block, "answer", "total")))
            put(f"Rag{key}Cit{ckey}", frac(get(block, "citations", "correct"), get(block, "citations", "total"))
                if get(block, "citations", "total") else ("n/a" if block else None))
            put(f"Rag{key}Ref{ckey}", frac(get(block, "refusal", "correct"), get(block, "refusal", "total")))
        retrieval = get(metrics, "retrieval") if isinstance(metrics, dict) else None
        if isinstance(retrieval, list) and retrieval:
            put(f"Rag{key}RetDoc", frac(sum(bool(r.get("doc_hit")) for r in retrieval), len(retrieval)))
            put(f"Rag{key}RetPassage", frac(sum(bool(r.get("passage_hit")) for r in retrieval), len(retrieval)))
        else:
            put(f"Rag{key}RetDoc", "not run" if metrics is not None else None)
            put(f"Rag{key}RetPassage", "not run" if metrics is not None else None)
        put(f"Rag{key}Refused", sum(bool(q.get("refused")) for q in get(metrics, "questions") or [])
            if metrics is not None else None)
        # per-question status, used as \qstatus{VTwo}{G05}
        for q in get(metrics, "questions") or []:
            ok = "pass" if q.get("answer_correct") else "fail"
            status_lines.append(rf"\expandafter\def\csname qs@{key}@{q['id']}\endcsname{{{ok}}}")
        if metrics is not None:
            failed = [q["id"] for q in get(metrics, "questions") or [] if not q.get("answer_correct")]
            put(f"Rag{key}Failed", ", ".join(failed) if failed else "none")
        else:
            put(f"Rag{key}Failed", None)
    put("QStatusDefs", "%\n".join(status_lines) if status_lines else "")


# ---------------------------------------------------------------- write
def write() -> None:
    lines = [
        "% Generated by report/make_numbers.py on " + datetime.now().isoformat(timespec="seconds") + ". Do not edit.",
        r"\providecommand{\missing}{\textcolor{red}{\textbf{??}}}",
    ]
    status_defs = macros.pop("QStatusDefs", "")
    for name, value in macros.items():
        lines.append(rf"\newcommand{{\{name}}}{{{value}}}")
    lines += [r"\makeatletter", status_defs,
              r"\newcommand{\qstatus}[2]{\ifcsname qs@#1@#2\endcsname\csname qs@#1@#2\endcsname\else\missing\fi}",
              r"\makeatother"]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    for step in (graph, documents, headlines, human_check, classifier, classifier_cv, rag):
        try:
            step()
        except Exception as error:  # pylint: disable=broad-except
            problems.append(f"{step.__name__}: {type(error).__name__}: {error}")
    write()
    still = sorted(name for name, value in macros.items() if value == MISSING)
    print(f"wrote {OUT.relative_to(ROOT)}: {len(macros)} macros, {len(still)} missing")
    if still:
        print("missing (red ?? in the PDF): " + ", ".join(still))
    for problem in problems:
        print("  note: " + problem)
    return 0


if __name__ == "__main__":
    sys.exit(main())
