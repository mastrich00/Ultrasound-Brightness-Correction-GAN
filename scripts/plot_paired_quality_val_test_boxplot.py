import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch


TEST_COLOR = "#4C78A8"  # blue
VAL_COLOR = "#F58518"   # orange


def _read_values_csv(csv_path: Path, value_type: str) -> tuple[list[str], dict[str, np.ndarray]]:
    """Read a metrics-values CSV and return metric order plus per-metric numeric arrays."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Values CSV not found: {csv_path}")

    metric_order: list[str] = []
    metric_values: dict[str, list[float]] = {}

    with csv_path.open("r", newline="", encoding="utf-8") as f_csv:
        reader = csv.DictReader(f_csv)
        required = {"value_type", "metric", "value"}
        missing = [k for k in required if k not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(
                f"CSV {csv_path} is missing required columns: {', '.join(missing)}"
            )

        for row in reader:
            # Keep only the requested value family (relative vs absolute).
            if str(row.get("value_type", "")).strip().lower() != value_type:
                continue
            metric = str(row.get("metric", "")).strip()
            if not metric:
                continue
            try:
                value = float(row.get("value", "nan"))
            except Exception:
                continue
            if not np.isfinite(value):
                continue
            if metric not in metric_values:
                # Preserve first-seen metric order for stable plotting.
                metric_values[metric] = []
                metric_order.append(metric)
            metric_values[metric].append(value)

    if not metric_values:
        raise ValueError(f"No finite '{value_type}' rows found in: {csv_path}")

    return metric_order, {k: np.asarray(v, dtype=np.float64) for k, v in metric_values.items()}


def _resolve_default_values_csv(run_dir: Path, split: str) -> Path:
    """Resolve the default values CSV for one split from final output or latest per-epoch output."""
    final_csv = run_dir / split / "paired_quality" / f"paired_metrics_diff_boxplot_{split}_values.csv"
    if final_csv.is_file():
        return final_csv

    per_epoch_root = run_dir / split / "per_epoch"
    candidates = sorted(
        per_epoch_root.glob(f"e*/paired_quality/paired_metrics_diff_boxplot_{split}_values.csv")
    )
    if candidates:
        return candidates[-1]

    raise FileNotFoundError(
        f"Could not find values CSV for split '{split}' under run dir: {run_dir}"
    )


def _resolve_values_path(cli_path: str | None, run_dir: Path | None, split: str) -> Path:
    """Resolve a split CSV path from CLI input or auto-discovery under run_dir."""
    if cli_path:
        return Path(cli_path).expanduser().resolve()
    if run_dir:
        return _resolve_default_values_csv(run_dir, split)
    raise ValueError(f"Provide --{split}_values or --run_dir.")


def _auto_out_path(run_dir: Path, value_type: str) -> Path:
    out_dir = run_dir / "paired_quality_compare"
    return out_dir / f"paired_metrics_diff_boxplot_test_vs_val_{value_type}.png"


def _resolve_out_path(
    cli_out: str | None,
    run_dir: Path | None,
    value_type: str,
    test_values_path: Path,
) -> Path:
    """Resolve output path from explicit CLI path, run_dir default, or test CSV location."""
    if cli_out:
        return Path(cli_out).expanduser().resolve()
    if run_dir:
        return _auto_out_path(run_dir, value_type)
    return test_values_path.with_name(
        f"paired_metrics_diff_boxplot_test_vs_val_{value_type}.png"
    )


def _style_box_group(boxplot: dict[str, list], color: str) -> None:
    """Apply consistent box styling for one split."""
    for box in boxplot["boxes"]:
        box.set_facecolor(color)
        box.set_alpha(0.36)


def _plot_grouped_boxplot(
    metrics: list[str],
    test_map: dict[str, np.ndarray],
    val_map: dict[str, np.ndarray],
    out_path: Path,
    value_type: str,
    title: str | None,
    dpi: int,
) -> None:
    n = len(metrics)
    fig_w = max(12.0, 0.95 * n + 3.0)
    fig, ax = plt.subplots(figsize=(fig_w, 6.8))

    centers = np.arange(1, n + 1, dtype=np.float64)
    offset = 0.18
    width = 0.32

    # Build data arrays in the displayed metric order so both splits stay aligned.
    test_data = [test_map[m] for m in metrics]
    val_data = [val_map[m] for m in metrics]

    bp_test = ax.boxplot(
        test_data,
        positions=centers - offset,
        widths=width,
        patch_artist=True,
        showfliers=False,
    )
    bp_val = ax.boxplot(
        val_data,
        positions=centers + offset,
        widths=width,
        patch_artist=True,
        showfliers=False,
    )

    _style_box_group(bp_test, TEST_COLOR)
    _style_box_group(bp_val, VAL_COLOR)
    for med in bp_test["medians"] + bp_val["medians"]:
        med.set_color("#1f1f1f")
        med.set_linewidth(1.5)

    # Overlay raw samples with jitter for quick distribution inspection.
    rng = np.random.default_rng(2026)
    for idx, metric in enumerate(metrics):
        tv = test_map[metric]
        vv = val_map[metric]
        xt = rng.normal(loc=centers[idx] - offset, scale=0.032, size=tv.size)
        xv = rng.normal(loc=centers[idx] + offset, scale=0.032, size=vv.size)
        ax.scatter(xt, tv, s=11, alpha=0.38, color=TEST_COLOR, edgecolors="none")
        ax.scatter(xv, vv, s=11, alpha=0.38, color=VAL_COLOR, edgecolors="none")

    all_abs = np.abs(np.concatenate(test_data + val_data))
    non_zero_abs = all_abs[all_abs > 0.0]
    y_label = "Relative signed improvement (+ better)" if value_type == "relative" else "Signed improvement (+ better)"
    if non_zero_abs.size >= 5:
        # Switch to symlog only when the spread is wide enough to justify it.
        lo = float(np.percentile(non_zero_abs, 5))
        hi = float(np.percentile(non_zero_abs, 95))
        if hi > max(lo, 1e-8) * 20.0:
            linthresh = max(1e-3, float(np.percentile(non_zero_abs, 25)))
            ax.set_yscale("symlog", linthresh=linthresh)
            y_label = f"{y_label} (symlog)"

    ax.axhline(0.0, color="#444444", linewidth=1.1)
    ax.set_xticks(centers)
    ax.set_xticklabels(metrics, rotation=32, ha="right")
    ax.set_xlabel("Metric")
    ax.set_ylabel(y_label)
    ax.set_title(
        title
        or (
            "Relative paired improvement distribution: test vs validation"
            if value_type == "relative"
            else "Paired improvement distribution: test vs validation"
        )
    )
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(
        handles=[
            Patch(facecolor=TEST_COLOR, edgecolor=TEST_COLOR, alpha=0.36, label="Test"),
            Patch(facecolor=VAL_COLOR, edgecolor=VAL_COLOR, alpha=0.36, label="Validation"),
        ],
        loc="best",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=(
            "Plot test (blue) and validation (orange) paired-quality boxplots side-by-side "
            "from exported raw value CSVs."
        )
    )
    ap.add_argument(
        "--run_dir",
        type=str,
        default=None,
        help=(
            "Run directory (e.g. runs/exp29_default_echonet). "
            "Used to auto-resolve values CSVs when --test_values/--val_values are omitted."
        ),
    )
    ap.add_argument(
        "--test_values",
        type=str,
        default=None,
        help="CSV from test paired-quality export (paired_metrics_diff_boxplot_test_values.csv).",
    )
    ap.add_argument(
        "--val_values",
        type=str,
        default=None,
        help="CSV from validation paired-quality export (paired_metrics_diff_boxplot_val_values.csv).",
    )
    ap.add_argument(
        "--value_type",
        choices=("relative", "absolute"),
        default="relative",
        help="Which value family to plot from the CSV.",
    )
    ap.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output PNG path. Defaults to <run_dir>/paired_quality_compare/...",
    )
    ap.add_argument(
        "--title",
        type=str,
        default=None,
        help="Optional custom plot title.",
    )
    ap.add_argument("--dpi", type=int, default=150, help="Saved figure DPI.")
    args = ap.parse_args()

    run_dir = Path(args.run_dir).expanduser().resolve() if args.run_dir else None
    test_values_path = _resolve_values_path(args.test_values, run_dir, "test")
    val_values_path = _resolve_values_path(args.val_values, run_dir, "val")
    out_path = _resolve_out_path(args.out, run_dir, args.value_type, test_values_path)

    test_metric_order, test_map = _read_values_csv(test_values_path, args.value_type)
    _, val_map = _read_values_csv(val_values_path, args.value_type)
    # Keep the test CSV ordering, but only metrics available in both splits.
    shared_metrics = [m for m in test_metric_order if m in val_map]
    if not shared_metrics:
        raise ValueError(
            "No shared metrics found between test and validation CSVs for "
            f"value_type={args.value_type!r}."
        )

    _plot_grouped_boxplot(
        metrics=shared_metrics,
        test_map=test_map,
        val_map=val_map,
        out_path=out_path,
        value_type=args.value_type,
        title=args.title,
        dpi=int(args.dpi),
    )
    print(f"Saved side-by-side plot: {out_path}")
    print(f"Test values: {test_values_path}")
    print(f"Validation values: {val_values_path}")
    print(f"Metrics plotted ({len(shared_metrics)}): {', '.join(shared_metrics)}")


if __name__ == "__main__":
    main()
