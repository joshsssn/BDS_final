"""Whole classifier pipeline in one command: train -> baselines -> evaluate (-> optional Hub push).

Usage
-----
    python -m classifier.run_all                  # train + zero-shot + evaluate (free, local)
    python -m classifier.run_all --with-llm       # also the paid LLM baseline (cached afterwards)
    python -m classifier.run_all --skip-train     # reuse models/headline-classifier
    python -m classifier.run_all --push-to-hub    # push the model + card once evaluated
"""

from __future__ import annotations

import argparse

from classifier import baselines, evaluate, train
from classifier.data import MODEL_DIR, RESULTS_DIR


def main(argv: list[str] | None = None) -> None:
    """Run the pipeline steps in order."""
    parser = argparse.ArgumentParser(description="Train, run the baselines and evaluate the headline classifier.")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--results-dir", default=str(RESULTS_DIR))
    parser.add_argument("--output-dir", default=str(MODEL_DIR), help="where the fine-tuned model is saved")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-zeroshot", action="store_true")
    parser.add_argument("--with-llm", action="store_true", help="run the LLM baseline (paid on first run)")
    parser.add_argument("--llm-size", choices=["small", "large"], default="small")
    parser.add_argument("--push-to-hub", action="store_true")
    args = parser.parse_args(argv)

    config = train.TrainConfig(data_dir=args.data_dir, output_dir=args.output_dir, results_dir=args.results_dir)
    if not args.skip_train:
        train.train(config)
    if not args.skip_zeroshot:
        baselines.run_baseline("zeroshot", "test", args.data_dir, args.results_dir)
    if args.with_llm:
        baselines.run_baseline("llm", "test", args.data_dir, args.results_dir, size=args.llm_size)
    evaluate.evaluate(config.output_dir, args.data_dir, args.results_dir)
    if args.push_to_hub:
        from classifier.hub import push_to_hub  # pylint: disable=import-outside-toplevel

        push_to_hub(config.output_dir, args.results_dir)


if __name__ == "__main__":
    main()
