import argparse
from pathlib import Path
import re

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


METRIC_COLUMNS = (
    "AnatomyGradCorr_Input",
    "AnatomyGradCorr_Target",
    "AnatomyNMI_Input",
    "AnatomyNMI_Target",
)

METRIC_LABELS = {
    "AnatomyGradCorr_Input": "GradCorr (Input)",
    "AnatomyGradCorr_Target": "GradCorr (Target)",
    "AnatomyNMI_Input": "NMI (Input)",
    "AnatomyNMI_Target": "NMI (Target)",
}

METRIC_COLORS = {
    "AnatomyGradCorr_Input": "#4C78A8",
    "AnatomyGradCorr_Target": "#F58518",
    "AnatomyNMI_Input": "#54A24B",
    "AnatomyNMI_Target": "#E45756",
}

PLOT_TITLE_FONTSIZE = 20
PLOT_AXIS_LABEL_FONTSIZE = 17
PLOT_TICK_FONTSIZE = 14
PLOT_LEGEND_FONTSIZE = 14

PREFERRED_LABEL_ORDER = [
    "small + echonet",
    "big + echonet",
    "small + real",
    "big + real",
]


def _parse_exp_index(name: str) -> int | None:
    m = re.match(r"^exp(\d+)", name, flags=re.IGNORECASE)
    if not m:
        return None
    return int(m.group(1))


def _find_last_exp_dirs(runs_root: Path, last_n: int) -> list[Path]:
    if not runs_root.exists():
        raise FileNotFoundError(f"Runs root not found: {runs_root}")

    candidates: list[tuple[int, str, Path]] = []
    for d in runs_root.iterdir():
        if not d.is_dir():
            continue
        idx = _parse_exp_index(d.name)
        if idx is None:
            continue
        candidates.append((idx, d.name.lower(), d))

    if not candidates:
        raise FileNotFoundError(f"No exp* folders found under: {runs_root}")

    candidates.sort(key=lambda x: (x[0], x[1]))
    if last_n <= 0:
        raise ValueError("--last_n must be >= 1")
    if len(candidates) < last_n:
        raise ValueError(
            f"Requested last {last_n} exp folders, but only found {len(candidates)} under {runs_root}"
        )
    return [x[2] for x in candidates[-last_n:]]


def _resolve_test_metric_csvs(run_dir: Path) -> list[Path]:
    by_epoch_dir = run_dir / "test" / "by_epoch"
    by_epoch_csvs = sorted(by_epoch_dir.glob("test_metrics_e*.csv"))
    if by_epoch_csvs:
        return by_epoch_csvs

    final_csv = run_dir / "test" / "test_metrics.csv"
    if final_csv.is_file():
        return [final_csv]

    found = sorted(run_dir.rglob("test_metrics.csv"))
    if len(found) == 1:
        return found
    if len(found) > 1:
        raise RuntimeError(
            f"Multiple test_metrics.csv files found under {run_dir}. "
            "Pass explicit --runs with unambiguous run folders."
        )

    raise FileNotFoundError(
        f"No test metrics CSV found in {run_dir}. "
        "Expected test/by_epoch/test_metrics_e*.csv or test/test_metrics.csv."
    )


def _run_label_from_dir(run_dir: Path) -> str:
    run_name = run_dir.name
    m = re.match(r"^exp\d+_(.+)$", run_name, flags=re.IGNORECASE)
    core = m.group(1) if m else run_name
    parts = [p for p in core.split("_") if p]
    if len(parts) >= 2:
        model = parts[0]
        if model.lower() == "geogain":
            model = "small"
        elif model.lower() == "default":
            model = "big"
        dataset = "_".join(parts[1:])
        return f"{model} + {dataset}"
    return core.replace("_", " ")


def _load_run_record(run_dir: Path) -> dict:
    csv_paths = _resolve_test_metric_csvs(run_dir)
    metric_lists: dict[str, list[np.ndarray]] = {m: [] for m in METRIC_COLUMNS}

    for csv_path in csv_paths:
        df = pd.read_csv(csv_path)
        for metric_name in METRIC_COLUMNS:
            if metric_name not in df.columns:
                continue
            vals = pd.to_numeric(df[metric_name], errors="coerce").to_numpy(dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            if vals.size > 0:
                metric_lists[metric_name].append(vals)

    metric_values: dict[str, np.ndarray] = {}
    missing: list[str] = []
    for metric_name in METRIC_COLUMNS:
        chunks = metric_lists[metric_name]
        if not chunks:
            missing.append(metric_name)
            continue
        metric_values[metric_name] = np.concatenate(chunks, axis=0)

    if missing:
        raise ValueError(
            f"Missing finite values for {', '.join(missing)} in run: {run_dir}"
        )

    return {
        "run_dir": str(run_dir),
        "run_name": run_dir.name,
        "label": _run_label_from_dir(run_dir),
        "csv_count": len(csv_paths),
        "csv_paths": [str(p) for p in csv_paths],
        "metrics": metric_values,
    }


def _build_summary(records: list[dict]) -> pd.DataFrame:
    rows = []
    for rec in records:
        for metric_name in METRIC_COLUMNS:
            vals = rec["metrics"][metric_name]
            rows.append(
                {
                    "run_name": rec["run_name"],
                    "run_label": rec["label"],
                    "metric": metric_name,
                    "samples": int(vals.size),
                    "mean": float(np.mean(vals)),
                    "median": float(np.median(vals)),
                    "std": float(np.std(vals)),
                    "p10": float(np.percentile(vals, 10)),
                    "p90": float(np.percentile(vals, 90)),
                    "min": float(np.min(vals)),
                    "max": float(np.max(vals)),
                    "source_csv_count": int(rec["csv_count"]),
                }
            )
    return pd.DataFrame(rows)


def _reorder_records(records: list[dict]) -> list[dict]:
    order_map = {name: i for i, name in enumerate(PREFERRED_LABEL_ORDER)}
    return sorted(
        records,
        key=lambda r: (
            order_map.get(str(r.get("label", "")).lower(), 10_000),
            str(r.get("label", "")).lower(),
        ),
    )


def _plot(records: list[dict], out_path: Path, title: str, dpi: int, y_scale: str = "linear") -> None:
    group_centers = np.arange(1, len(records) + 1, dtype=np.float64)
    offsets = np.linspace(-0.30, 0.30, num=len(METRIC_COLUMNS))
    width = 0.13

    box_values: list[np.ndarray] = []
    box_positions: list[float] = []
    box_metric_names: list[str] = []
    for run_idx, rec in enumerate(records):
        c = group_centers[run_idx]
        for metric_idx, metric_name in enumerate(METRIC_COLUMNS):
            vals = rec["metrics"][metric_name]
            box_values.append(vals)
            box_positions.append(float(c + offsets[metric_idx]))
            box_metric_names.append(metric_name)

    fig_w = max(10.5, 1.8 * len(records) + 3.0)
    fig, ax = plt.subplots(figsize=(fig_w, 7.2))

    bp = ax.boxplot(
        box_values,
        positions=box_positions,
        widths=width,
        patch_artist=True,
        showfliers=False,
    )

    for patch, metric_name in zip(bp["boxes"], box_metric_names):
        patch.set_facecolor(METRIC_COLORS[metric_name])
        patch.set_alpha(0.34)
        patch.set_edgecolor("#2F2F2F")
    for med in bp["medians"]:
        med.set_color("#2F2F2F")
        med.set_linewidth(1.6)

    if y_scale == "log":
        if any(np.any(v <= 0.0) for v in box_values):
            raise ValueError("Log-scale plotting requires strictly positive metric values.")
        ax.set_yscale("log")

    rng = np.random.default_rng(2026)
    for pos, vals, metric_name in zip(box_positions, box_values, box_metric_names):
        jitter = rng.uniform(-0.030, 0.030, size=vals.shape[0])
        ax.scatter(
            np.full(vals.shape[0], pos, dtype=np.float64) + jitter,
            vals,
            s=18,
            alpha=0.50,
            color=METRIC_COLORS[metric_name],
            edgecolors="none",
        )

    for c in group_centers[:-1]:
        ax.axvline(c + 0.5, color="#DDDDDD", linewidth=0.9, zorder=0)

    ax.set_xlim(0.45, float(len(records)) + 0.55)
    ax.set_xticks(group_centers)
    ax.set_xticklabels([r["label"] for r in records])
    ax.set_title(title, fontsize=PLOT_TITLE_FONTSIZE, fontweight="bold", pad=13)
    ax.set_xlabel("Model + Dataset", fontsize=PLOT_AXIS_LABEL_FONTSIZE, labelpad=9)
    ax.set_ylabel("Metric value", fontsize=PLOT_AXIS_LABEL_FONTSIZE, labelpad=9)
    ax.tick_params(axis="both", labelsize=PLOT_TICK_FONTSIZE)
    ax.grid(True, axis="y", alpha=0.28, linewidth=0.9)
    ax.legend(
        handles=[
            Patch(
                facecolor=METRIC_COLORS[m],
                edgecolor=METRIC_COLORS[m],
                alpha=0.34,
                label=METRIC_LABELS[m],
            )
            for m in METRIC_COLUMNS
        ],
        loc="best",
        fontsize=PLOT_LEGEND_FONTSIZE,
        frameon=True,
    )
    plt.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def _out_path_for_scale(base_path: Path, y_scale: str, write_suffix: bool) -> Path:
    if not write_suffix:
        return base_path
    return base_path.with_name(f"{base_path.stem}_{y_scale}{base_path.suffix}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=(
            "Create a unified anatomy-metric boxplot (Input + Target) "
            "across the latest experiment folders."
        )
    )
    ap.add_argument(
        "--runs",
        nargs="+",
        default=None,
        help=(
            "Explicit run directories (e.g. runs/exp40_default_real). "
            "If omitted, the script uses the last --last_n exp* folders under --runs_root."
        ),
    )
    ap.add_argument(
        "--runs_root",
        type=str,
        default="runs",
        help="Root folder that contains exp* run directories.",
    )
    ap.add_argument(
        "--last_n",
        type=int,
        default=4,
        help="How many latest exp* folders to use when --runs is omitted.",
    )
    ap.add_argument(
        "--out",
        type=str,
        default="runs/inference_compare/unified_anatomy_metrics_last4.png",
        help="Output image path.",
    )
    ap.add_argument(
        "--summary_csv",
        type=str,
        default="runs/inference_compare/unified_anatomy_metrics_last4_summary.csv",
        help="Output summary CSV path.",
    )
    ap.add_argument(
        "--title",
        type=str,
        default="Anatomy Metrics (Input/Target) Across Last 4 Experiments",
        help="Plot title.",
    )
    ap.add_argument(
        "--y_scale",
        type=str,
        choices=("both", "linear", "log"),
        default="linear",
        help=(
            "Y-axis scale. "
            "`both` writes two files (suffixes `_linear` and `_log`)."
        ),
    )
    ap.add_argument("--dpi", type=int, default=300, help="Figure DPI.")
    args = ap.parse_args()

    if args.runs:
        run_dirs = [Path(p) for p in args.runs]
    else:
        run_dirs = _find_last_exp_dirs(Path(args.runs_root), last_n=int(args.last_n))

    records = [_load_run_record(rd) for rd in run_dirs]
    records = _reorder_records(records)

    out_path = Path(args.out)
    summary_path = Path(args.summary_csv)

    scales = ("linear", "log") if args.y_scale == "both" else (args.y_scale,)
    use_suffix = len(scales) > 1
    saved_plot_paths: list[Path] = []
    for scale in scales:
        plot_out_path = _out_path_for_scale(out_path, y_scale=scale, write_suffix=use_suffix)
        plot_title = f"{args.title} ({scale})"
        _plot(
            records=records,
            out_path=plot_out_path,
            title=plot_title,
            dpi=int(args.dpi),
            y_scale=scale,
        )
        saved_plot_paths.append(plot_out_path)

    summary = _build_summary(records)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_path, index=False)

    print("Unified anatomy plot(s) saved to:")
    for pp in saved_plot_paths:
        print(" ", pp)
    print("Anatomy summary saved to:")
    print(" ", summary_path)
    print("\nRuns used:")
    for rec in records:
        print(" ", rec["run_name"], f"(source CSVs: {rec['csv_count']})")
    print("\nSummary:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
