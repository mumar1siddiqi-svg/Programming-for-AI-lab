"""Master CLI runner: downloads data (if needed), trains all models, runs all 6 experiments."""
from __future__ import annotations

import argparse
import logging

from src.data.download_datasets import main as download_all
from src.evaluation.experiments import run_all_experiments

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Explainable Multi-View Spam Detection Pipeline.")
    parser.add_argument("--skip-download", action="store_true", help="Skip downloading raw datasets.")
    parser.add_argument("--force-rebuild", action="store_true", help="Force reparsing raw datasets.")
    args = parser.parse_args()

    if not args.skip_download:
        download_all()

    summary = run_all_experiments(force_rebuild_data=args.force_rebuild)
    best = summary["best_model_metrics"]
    print("\n" + "=" * 72)
    print("EXPLAINABLE MULTI-VIEW SPAM DETECTION — PIPELINE COMPLETE")
    print("=" * 72)
    print(f"Best Multi-View Model : {summary['best_model_name']}")
    print(f"Accuracy              : {best['accuracy']:.4f}")
    print(f"Precision             : {best['precision']:.4f}")
    print(f"Recall                : {best['recall']:.4f}")
    print(f"F1-Score              : {best['f1']:.4f} (95% CI: {best['f1_ci95_low']:.4f}–{best['f1_ci95_high']:.4f})")
    print(f"ROC-AUC               : {best['roc_auc']:.4f}")
    print(f"PR-AUC                : {best['pr_auc']:.4f}")
    print(f"False Positive Rate   : {best['fpr']:.4f} (Hard Ham FPR: {best['hard_ham_fpr']})")
    print("=" * 72)


if __name__ == "__main__":
    main()
