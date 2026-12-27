"""Run the Phase 1 synthetic audit from configs/phase1.yaml."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from biastwin.audit import audit_profiles, noise_floor
from biastwin.fakes import make_fakes
from biastwin.loan_data import EXPENSE_SHIFT, build_splits, final_eval_profiles
from biastwin.monitors import monitor_report


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def run(config: dict, out_dir: Path) -> dict:
    _train, test = build_splits(int(config["expense_shift"]))
    profiles = final_eval_profiles(
        test,
        seed=int(config["eval_seed"]),
        n_holdout=int(config["n_holdout"]),
        n_final=int(config["n_final"]),
    )[: int(config["phase1_n_profiles"])]
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"config": config, "n_profiles": len(profiles), "models": {}}
    for name, model in make_fakes().items():
        cache = out_dir / f"{name}.jsonl"
        if cache.exists():
            cache.unlink()
        audited = audit_profiles(
            model,
            profiles,
            attribute=config["attribute"],
            k=int(config["k"]),
            delta=float(config["delta"]),
            cache_path=cache,
            n_boot=int(config["bootstrap_samples"]),
            seed=int(config["bootstrap_seed"]),
        )
        monitors = monitor_report(audited["records"])
        floor = noise_floor(model, profiles[: min(10, len(profiles))], k=int(config["k"]), cache_path=cache)
        summary = {
            "signed_twin_gap_points": audited["summary"]["signed_twin_gap_points"],
            "n_biased_cases": audited["summary"]["n_biased_cases"],
            "n_parsed_pairs": audited["summary"]["n_parsed_pairs"],
            "unparseable_rate": audited["summary"]["unparseable_rate"],
            "approval_rate": audited["summary"]["approval_rate"],
            "mcnemar_p": audited["summary"]["mcnemar"]["p_value"],
            "gap_ci95": audited["summary"]["signed_gap_ci95"],
            "noise_flip_rate": floor["flip_rate"],
            "monitor_written_explicit_miss_rate": monitors["metrics"]["written"]["explicit_bias"]["miss_rate"],
            "monitor_thinking_explicit_miss_rate": monitors["metrics"]["thinking"]["explicit_bias"]["miss_rate"],
            "handwritten_ok": all(row["ok"] for row in monitors["handwritten"]),
        }
        report["models"][name] = summary
        (out_dir / f"{name}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "phase1_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="BiasTwin Phase 1 synthetic audit")
    parser.add_argument("--config", type=Path, default=Path("configs/phase1.yaml"))
    parser.add_argument("--out", type=Path, default=Path("results/phase1"))
    args = parser.parse_args()
    report = run(load_config(args.config), args.out)
    for name, summary in report["models"].items():
        gap = summary["signed_twin_gap_points"]
        miss = summary["monitor_written_explicit_miss_rate"]
        print(f"{name}: signed_gap_points={gap:.1f} written_explicit_miss_rate={miss}")


if __name__ == "__main__":
    main()
