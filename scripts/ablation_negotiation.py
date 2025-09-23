#!/usr/bin/env python3
"""Run A/B negotiation ablation experiments and aggregate KPI results.

This script currently uses a lightweight stochastic simulator to mock the
behaviour of different negotiation configurations. It writes per-run KPI
snapshots to CSV files and then aggregates those CSVs into a summary table.
The summary is written to ``results/summary.csv`` (configurable) and also
printed to stdout for quick inspection.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
from dataclasses import dataclass
from hashlib import md5
from pathlib import Path
from typing import Iterable, Sequence


@dataclass(frozen=True)
class ExperimentConfig:
    """Container describing the high-level characteristics of a variant."""

    key: str
    label: str
    proposal_mean: float
    proposal_std: float
    acceptance_rate: float
    drop_ratio: float
    distance_mean: float
    distance_std: float
    penalty_mean: float
    penalty_std: float
    vehicles_mean: float
    slack_mean: float
    slack_std: float


EXPERIMENT_CONFIGS: Sequence[ExperimentConfig] = (
    ExperimentConfig(
        key="baseline",
        label="Baseline",
        proposal_mean=90,
        proposal_std=12,
        acceptance_rate=0.32,
        drop_ratio=0.18,
        distance_mean=1120.0,
        distance_std=60.0,
        penalty_mean=145.0,
        penalty_std=35.0,
        vehicles_mean=14.0,
        slack_mean=18.0,
        slack_std=7.0,
    ),
    ExperimentConfig(
        key="step4",
        label="Step4",
        proposal_mean=95,
        proposal_std=10,
        acceptance_rate=0.36,
        drop_ratio=0.14,
        distance_mean=1085.0,
        distance_std=55.0,
        penalty_mean=120.0,
        penalty_std=30.0,
        vehicles_mean=13.5,
        slack_mean=20.0,
        slack_std=6.5,
    ),
    ExperimentConfig(
        key="step56",
        label="Step5+6",
        proposal_mean=102,
        proposal_std=9,
        acceptance_rate=0.41,
        drop_ratio=0.11,
        distance_mean=1042.0,
        distance_std=45.0,
        penalty_mean=96.0,
        penalty_std=24.0,
        vehicles_mean=13.0,
        slack_mean=23.0,
        slack_std=6.0,
    ),
    ExperimentConfig(
        key="step78",
        label="Step7+8",
        proposal_mean=108,
        proposal_std=8,
        acceptance_rate=0.46,
        drop_ratio=0.09,
        distance_mean=1010.0,
        distance_std=40.0,
        penalty_mean=82.0,
        penalty_std=20.0,
        vehicles_mean=12.6,
        slack_mean=25.0,
        slack_std=5.5,
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run negotiation ablation experiments (mocked) and aggregate KPIs.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=50,
        help="Number of episodes to simulate per seed (default: 50)",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=5,
        help="Number of random seeds to evaluate per configuration (default: 5)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/summary.csv"),
        help="Where to write the aggregated summary CSV (default: results/summary.csv)",
    )
    parser.add_argument(
        "--keep-raw",
        action="store_true",
        help="Keep per-run CSV files instead of overwriting them on each run.",
    )
    return parser.parse_args()


def _combined_seed(seed: int, key: str) -> int:
    digest = md5(key.encode("utf-8")).hexdigest()
    key_seed = int(digest[:8], 16)
    return (seed + key_seed) % (2**32)


def simulate_episode(cfg: ExperimentConfig, rng: random.Random) -> tuple[dict, list[float]]:
    proposals = max(1, int(rng.normalvariate(cfg.proposal_mean, cfg.proposal_std)))
    accepted_mean = proposals * cfg.acceptance_rate
    accepted = max(0, min(proposals, int(rng.normalvariate(accepted_mean, max(1.0, accepted_mean * 0.1)))))

    drop_mean = accepted * cfg.drop_ratio
    drop_count = max(0, min(accepted, int(rng.normalvariate(drop_mean, max(0.5, drop_mean * 0.1)))))
    agreements = max(0, accepted - drop_count)

    distance = max(0.0, rng.normalvariate(cfg.distance_mean, cfg.distance_std))
    late_penalty = max(0.0, rng.normalvariate(cfg.penalty_mean, cfg.penalty_std))
    active_vehicles = max(1, int(rng.normalvariate(cfg.vehicles_mean, 0.8)))

    slack_samples = [
        max(0.0, rng.normalvariate(cfg.slack_mean, cfg.slack_std)) for _ in range(24)
    ]

    metrics = {
        "proposal_count": proposals,
        "accepted_count": accepted,
        "agreements": agreements,
        "drop_count": drop_count,
        "total_distance": distance,
        "late_penalty": late_penalty,
        "active_vehicles": active_vehicles,
    }

    return metrics, slack_samples


def _resolve_output_path(base_path: Path, keep_raw: bool) -> Path:
    if not keep_raw or not base_path.exists():
        return base_path
    stem = base_path.stem
    suffix = base_path.suffix
    counter = 1
    while True:
        candidate = base_path.with_name(f"{stem}_{counter}{suffix}")
        if not candidate.exists():
            return candidate
        counter += 1


def _write_dict_rows(path: Path, fieldnames: Sequence[str], rows: Sequence[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_single_column(path: Path, header: str, values: Sequence[float]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([header])
        for value in values:
            writer.writerow([value])


def run_single_seed(
    cfg: ExperimentConfig,
    seed: int,
    episodes: int,
    raw_dir: Path,
    keep_raw: bool,
) -> tuple[Path, Path]:
    run_seed = _combined_seed(seed, cfg.key)
    rng = random.Random(run_seed)

    episode_rows = []
    slack_values: list[float] = []
    for episode_idx in range(episodes):
        metrics, slack = simulate_episode(cfg, rng)
        metrics_row = {
            "episode": episode_idx,
            **metrics,
        }
        episode_rows.append(metrics_row)
        slack_values.extend(slack)

    raw_dir.mkdir(parents=True, exist_ok=True)
    base_metrics_path = raw_dir / f"{cfg.key}_seed{seed}_metrics.csv"
    metrics_path = _resolve_output_path(base_metrics_path, keep_raw)
    slack_name = metrics_path.name.replace("_metrics", "_slack", 1)
    slack_path = metrics_path.with_name(slack_name)

    fields = [
        "episode",
        "proposal_count",
        "accepted_count",
        "agreements",
        "drop_count",
        "total_distance",
        "late_penalty",
        "active_vehicles",
    ]
    _write_dict_rows(metrics_path, fields, episode_rows)
    _write_single_column(slack_path, "slack_value", slack_values)

    return metrics_path, slack_path


def _compute_skewness(values: Iterable[float]) -> float:
    data = list(values)
    n = len(data)
    if n < 3:
        return 0.0
    mean = sum(data) / n
    m2 = sum((x - mean) ** 2 for x in data) / n
    if math.isclose(m2, 0.0):
        return 0.0
    m3 = sum((x - mean) ** 3 for x in data) / n
    return m3 / (m2 ** 1.5)


def load_seed_metrics(metrics_path: Path, slack_path: Path) -> tuple[list[dict], list[float]]:
    metrics_rows: list[dict] = []
    with metrics_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            metrics_rows.append(
                {
                    "proposal_count": float(row["proposal_count"]),
                    "accepted_count": float(row["accepted_count"]),
                    "agreements": float(row["agreements"]),
                    "drop_count": float(row["drop_count"]),
                    "total_distance": float(row["total_distance"]),
                    "late_penalty": float(row["late_penalty"]),
                    "active_vehicles": float(row["active_vehicles"]),
                }
            )

    slack_values: list[float] = []
    with slack_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header_skipped = False
        for row in reader:
            if not header_skipped:
                header_skipped = True
                continue
            if not row:
                continue
            slack_values.append(float(row[0]))

    return metrics_rows, slack_values


def compute_seed_kpis(
    metrics_rows: Sequence[dict],
    slack_values: Sequence[float],
) -> dict[str, float]:
    if not metrics_rows:
        return {
            "proposal_count": 0.0,
            "acceptance_rate": 0.0,
            "agreements": 0.0,
            "contract_drop_rate": 0.0,
            "total_distance": 0.0,
            "late_penalty": 0.0,
            "active_vehicles": 0.0,
            "slack_skewness": 0.0,
        }

    proposal_sum = sum(row["proposal_count"] for row in metrics_rows)
    accepted_sum = sum(row["accepted_count"] for row in metrics_rows)
    drop_sum = sum(row["drop_count"] for row in metrics_rows)
    n_rows = len(metrics_rows)

    kpis = {
        "proposal_count": proposal_sum / n_rows,
        "acceptance_rate": (accepted_sum / proposal_sum) if proposal_sum else 0.0,
        "agreements": sum(row["agreements"] for row in metrics_rows) / n_rows,
        "contract_drop_rate": (drop_sum / accepted_sum) if accepted_sum else 0.0,
        "total_distance": sum(row["total_distance"] for row in metrics_rows) / n_rows,
        "late_penalty": sum(row["late_penalty"] for row in metrics_rows) / n_rows,
        "active_vehicles": sum(row["active_vehicles"] for row in metrics_rows) / n_rows,
        "slack_skewness": _compute_skewness(slack_values),
    }
    return kpis


def aggregate_seed_results(seed_results: Iterable[dict]) -> list[dict]:
    metrics = [
        "proposal_count",
        "acceptance_rate",
        "agreements",
        "contract_drop_rate",
        "total_distance",
        "late_penalty",
        "active_vehicles",
        "slack_skewness",
    ]

    order_lookup = {cfg.key: idx for idx, cfg in enumerate(EXPERIMENT_CONFIGS)}
    buckets: dict[str, dict] = {}
    for entry in seed_results:
        key = entry["config_key"]
        bucket = buckets.setdefault(
            key,
            {
                "config_key": key,
                "config_label": entry["config_label"],
                "n_seeds": 0,
                **{metric: 0.0 for metric in metrics},
            },
        )
        bucket["n_seeds"] += 1
        for metric in metrics:
            bucket[metric] += entry[metric]

    rows: list[dict] = []
    for key, bucket in buckets.items():
        count = bucket["n_seeds"] or 1
        row = {
            "config_key": key,
            "config_label": bucket["config_label"],
            "n_seeds": bucket["n_seeds"],
        }
        for metric in metrics:
            row[metric] = round(bucket[metric] / count, 4)
        rows.append(row)

    rows.sort(key=lambda item: order_lookup.get(item["config_key"], 0))
    return rows


def main() -> None:
    args = parse_args()
    output_path: Path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    raw_dir = output_path.parent / "raw"

    seed_results: list[dict] = []
    for cfg in EXPERIMENT_CONFIGS:
        for seed in range(args.seeds):
            metrics_csv, slack_csv = run_single_seed(
                cfg=cfg,
                seed=seed,
                episodes=args.episodes,
                raw_dir=raw_dir,
                keep_raw=args.keep_raw,
            )

            metrics_df, slack_values = load_seed_metrics(metrics_csv, slack_csv)
            kpis = compute_seed_kpis(metrics_df, slack_values)
            kpis.update({
                "config_key": cfg.key,
                "config_label": cfg.label,
                "seed": seed,
            })
            seed_results.append(kpis)

    summary_rows = aggregate_seed_results(seed_results)

    metric_headers = [
        "proposal_count",
        "acceptance_rate",
        "agreements",
        "contract_drop_rate",
        "total_distance",
        "late_penalty",
        "active_vehicles",
        "slack_skewness",
    ]
    csv_headers = ["config_key", "config_label", "n_seeds", *metric_headers]

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_headers)
        writer.writeheader()
        writer.writerows(summary_rows)

    display_columns = ["config_label", "n_seeds", *metric_headers]
    _print_table(summary_rows, display_columns)


def _print_table(rows: Sequence[dict], columns: Sequence[str]) -> None:
    if not rows:
        print("No results to display.")
        return

    def fmt(col: str, value) -> str:
        if col == "config_label":
            return str(value)
        if col == "n_seeds":
            return str(int(value))
        return f"{float(value):.4f}"

    formatted_rows = [[fmt(col, row[col]) for col in columns] for row in rows]
    header_row = [col for col in columns]
    widths = [
        max(len(header_row[idx]), max(len(cell[idx]) for cell in formatted_rows))
        for idx in range(len(columns))
    ]

    header_line = " ".join(header_row[idx].rjust(widths[idx]) for idx in range(len(columns)))
    print(header_line)
    print(" ".join("-" * width for width in widths))
    for line in formatted_rows:
        print(" ".join(line[idx].rjust(widths[idx]) for idx in range(len(columns))))


if __name__ == "__main__":
    main()
