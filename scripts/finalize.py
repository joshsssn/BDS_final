"""Rebuild the BDS deliverables from the labelled headlines.

The human check of the labels is already applied to ``data/headlines/annotations.csv`` (its record is
``human_check.csv`` and ``human_check_summary.json``, see ``data/headlines/ANNOTATION.md``).

    python scripts/finalize.py                       # steps 1-8 (``python -m scripts.finalize`` works too)
    python scripts/finalize.py --no-push             # same, without pushing the model to the Hub
    python scripts/finalize.py --skip-cv             # same, without the 5-fold cross-validation (step 3, ~15 min)
    python scripts/finalize.py --dry-run             # only numbers + PDF + notebook + summary (steps 5-8)

Steps (the script stops at the first failing step, except the Space restart (step 4) and step 7, which only warn):

1. ``python -m classifier.build_dataset``: rebuild labelled.csv, train.csv, test.csv;
2. ``python -m classifier.run_all --with-llm``: train, zero-shot and LLM baselines, evaluate (LLM answers are
   cached, so only headlines never sent before cost anything);
3. ``python -m classifier.cross_validate``: 5-fold CV of the three systems (the main classifier result in the
   report), so it never goes stale after a relabel (skipped with ``--skip-cv``);
4. ``python -m classifier.hub``: push the model and its card to the Hub, then restart the Space
   (``Joshssn/football-scout-assistant``) so it reloads the new model; a failed restart is only a warning
   (both skipped with ``--no-push``);
5. ``python report/make_numbers.py``: regenerate report/numbers.tex from the result files;
6. ``latexmk -pdf`` in report/, then remove the auxiliary files (report.pdf is kept);
7. ``python -m scripts.make_notebook --execute``: regenerate bds_final.ipynb and execute a fast copy (every
   RUN_* flag False); the executed copy, with its outputs, replaces bds_final.ipynb only if no cell errored
   (otherwise the previous bds_final.ipynb is restored and a warning is printed);
8. print a summary and the page count of report.pdf (warning if more than 5 pages).
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
PDF = REPORT / "report.pdf"
NOTEBOOK = ROOT / "bds_final.ipynb"
MAX_PAGES = 5
SPACE_ID = "Joshssn/football-scout-assistant"
AUX_SUFFIXES = (".aux", ".log", ".out", ".fls", ".fdb_latexmk", ".synctex.gz", ".toc", ".bbl", ".blg", ".xdv")


def log(message: str) -> None:
    """Print a timestamped progress line."""
    print(f"[finalize {time.strftime('%H:%M:%S')}] {message}", flush=True)


def run(step: str, cmd: list[str], cwd: Path = ROOT) -> None:
    """Run one step; stop the whole script if it fails."""
    log(f"{step}: {' '.join(cmd)}")
    start = time.time()
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    result = subprocess.run(cmd, cwd=cwd, env=env, check=False)
    if result.returncode != 0:
        log(f"{step} FAILED (exit code {result.returncode}) after {time.time() - start:.0f}s: stopping.")
        sys.exit(result.returncode)
    log(f"{step} done in {time.time() - start:.0f}s")


def clean_aux() -> None:
    """Remove the LaTeX auxiliary files of report.tex (report.pdf is kept)."""
    for path in REPORT.iterdir():
        if path.name.startswith("report") and path.name.endswith(AUX_SUFFIXES):
            path.unlink()


def page_count() -> int | None:
    """Number of pages of report.pdf, or None if pypdf is not installed."""
    try:
        from pypdf import PdfReader  # pylint: disable=import-outside-toplevel
    except ImportError:
        log("pypdf not installed: cannot count pages (pip install pypdf)")
        return None
    return len(PdfReader(str(PDF)).pages)


def missing_macros() -> list[str]:
    """Names of the numbers.tex macros still defined as \\missing."""
    numbers = REPORT / "numbers.tex"
    if not numbers.exists():
        return []
    return re.findall(r"\\newcommand\{\\(\w+)\}\{\\missing\}", numbers.read_text(encoding="utf-8"))


def restart_space() -> None:
    """Restart the HF Space so it reloads the model; log a warning (never stop) if it fails."""
    try:
        from huggingface_hub import HfApi  # pylint: disable=import-outside-toplevel
        HfApi().restart_space(SPACE_ID)
    except Exception as exc:  # pylint: disable=broad-exception-caught
        log(f"step 4/8 WARNING: could not restart the Space {SPACE_ID} ({exc}); continuing.")
        return
    log(f"step 4/8 Space {SPACE_ID} restarted, it reloads the model in ~2 min")


def notebook() -> bool:
    """Regenerate bds_final.ipynb and replace it by its executed copy; keep the previous file if a cell fails."""
    step = "step 7/8 notebook"
    executed = ROOT / "bds_final.executed.tmp.ipynb"
    backup = ROOT / "bds_final.backup.tmp.ipynb"
    cmd = [sys.executable, "-m", "scripts.make_notebook", "--execute", str(executed)]
    log(f"{step}: {' '.join(cmd)}")
    start = time.time()
    if NOTEBOOK.exists():
        shutil.copy2(NOTEBOOK, backup)
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    result = subprocess.run(cmd, cwd=ROOT, env=env, check=False)
    ok = result.returncode == 0 and executed.exists()
    if ok:
        shutil.move(str(executed), str(NOTEBOOK))
        log(f"{step} done in {time.time() - start:.0f}s: bds_final.ipynb now carries the outputs")
    else:
        if backup.exists():
            shutil.copy2(backup, NOTEBOOK)
        log(f"{step} WARNING (exit code {result.returncode}) after {time.time() - start:.0f}s: "
            "a cell errored or the run failed, the previous bds_final.ipynb is kept.")
    for tmp in (executed, backup):
        tmp.unlink(missing_ok=True)
    return ok


def main(argv: list[str] | None = None) -> None:
    """Parse the arguments and run the steps."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--no-push", action="store_true", help="do not push the model to the Hub (step 4)")
    parser.add_argument("--dry-run", action="store_true", help="only numbers, PDF and notebook (steps 5-8)")
    parser.add_argument("--skip-cv", action="store_true", help="skip the 5-fold cross-validation (step 3)")
    args = parser.parse_args(argv)
    py = sys.executable
    done = []

    if not args.dry_run:
        run("step 1/8 dataset", [py, "-m", "classifier.build_dataset"])
        run("step 2/8 classifier", [py, "-m", "classifier.run_all", "--with-llm"])
        done += ["dataset rebuilt", "classifier trained and evaluated"]
        if args.skip_cv:
            log("step 3 skipped (--skip-cv): results/classifier/cv_metrics.json may be stale")
        else:
            run("step 3/8 cross-validation", [py, "-m", "classifier.cross_validate"])
            done.append("5-fold cross-validation rerun")
        if args.no_push:
            log("step 4 skipped (--no-push)")
        else:
            run("step 4/8 hub", [py, "-m", "classifier.hub"])
            restart_space()
            done.append("model pushed to the Hub, Space restarted")
    else:
        log("--dry-run: steps 1-4 skipped")

    run("step 5/8 numbers", [py, str(REPORT / "make_numbers.py")])
    done.append("report/numbers.tex regenerated")
    latexmk = ["latexmk", "-pdf", "-silent", "-interaction=nonstopmode", "-halt-on-error", "report.tex"]
    run("step 6/8 pdf", latexmk, cwd=REPORT)
    clean_aux()
    done.append("report/report.pdf compiled")

    if notebook():
        done.append("bds_final.ipynb regenerated and executed (with outputs)")
    else:
        done.append("bds_final.ipynb NOT updated (notebook execution failed, see warning above)")

    log("step 8/8 summary")
    pages = page_count()
    for item in done:
        print(f"  - {item}")
    print(f"  - report.pdf: {pages if pages is not None else '?'} page(s)")
    still = missing_macros()
    if still:
        print(f"  - {len(still)} number(s) still missing (red ?? in the PDF): {', '.join(still)}")
    if pages is not None and pages > MAX_PAGES:
        print(f"  WARNING: report.pdf has {pages} pages, the brief allows at most {MAX_PAGES}.")


if __name__ == "__main__":
    main()
