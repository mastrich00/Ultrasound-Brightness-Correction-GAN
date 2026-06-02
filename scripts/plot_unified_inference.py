"""Build unified inference-time plots across multiple experiment runs."""

import argparse
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_RUN_DIRS = [
    "runs/exp40_default_real",
    "runs/exp41_geogain_real",
    "runs/exp42_default_echonet",
    "runs/exp43_geogain_echonet",
]

PREFERRED_LABEL_ORDER = [
    "big + real",
    "small + real",
    "big + echonet",
    "small + echonet",
]

TIME_COLUMN_CANDIDATES = (
    "inference_time_ms",
    "InferenceTimeMs",
    "latency_ms",
    "time_ms",
)

PLOT_COLORS = ["#4C78A8", "#F58518", "#54A24B", "#B279A2", "#E45756", "#72B7B2"]


def _resolve_inference_csv(path_str: str) -> Path:
    """Resolve a run directory or direct CSV path to inference_times_test.csv."""
    p = Path(path_str)
    if p.is_file():
        if p.name.lower() != "inference_times_test.csv":
            raise FileNotFoundError(f"Expected inference_times_test.csv file, got: {p}")
        return p

    if not p.exists():
        raise FileNotFoundError(f"Path does not exist: {p}")

    if p.is_dir():
        direct = p / "test" / "inference_times_test.csv"
        if direct.is_file():
            return direct

        found = list(p.rglob("inference_times_test.csv"))
        if len(found) == 1:
            return found[0]
        if len(found) > 1:
            raise RuntimeError(
                f"Multiple inference_times_test.csv files found under {p}. "
                "Pass the exact file path instead."
            )
        raise FileNotFoundError(f"No inference_times_test.csv found under {p}")

    raise FileNotFoundError(f"Unsupported path type: {p}")


def _pick_time_column(df: pd.DataFrame) -> str:
    """Pick the first known inference-time column present in the CSV."""
    for col in TIME_COLUMN_CANDIDATES:
        if col in df.columns:
            return col
    raise KeyError(
        "No inference-time column found. Expected one of: "
        + ", ".join(TIME_COLUMN_CANDIDATES)
    )


def _run_label_from_csv(csv_path: Path) -> str:
    """Create a readable run label from folder naming conventions."""
    # .../runs/<run_name>/test/inference_times_test.csv
    parent = csv_path.parent
    run_name = parent.parent.name if (parent.name == "test" and parent.parent.exists()) else csv_path.stem

    # Convert expXX_model_dataset -> model + dataset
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


def _most_common_device(df: pd.DataFrame) -> str:
    """Return the most frequent non-null device label (or 'unknown')."""
    if "device" not in df.columns:
        return "unknown"

    non_null = df["device"].dropna().astype(str)
    if non_null.empty:
        return "unknown"
    return non_null.mode().iat[0]


def _load_record(path_str: str) -> dict:
    """Load one CSV and return normalized plotting/summary fields."""
    csv_path = _resolve_inference_csv(path_str)
    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"CSV is empty: {csv_path}")

    time_col = _pick_time_column(df)
    vals = pd.to_numeric(df[time_col], errors="coerce").to_numpy(dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        raise ValueError(f"No finite inference-time values in: {csv_path}")

    return {
        "label": _run_label_from_csv(csv_path),
        "csv_path": str(csv_path),
        "device": _most_common_device(df),
        "values": vals,
    }


def _build_summary(records: list[dict]) -> pd.DataFrame:
    """Compute summary statistics used in the exported CSV."""
    rows = []
    for rec in records:
        v = rec["values"]
        rows.append(
            {
                "run": rec["label"],
                "samples": int(v.size),
                "mean_ms": float(np.mean(v)),
                "median_ms": float(np.median(v)),
                "std_ms": float(np.std(v)),
                "p10_ms": float(np.percentile(v, 10)),
                "p90_ms": float(np.percentile(v, 90)),
                "min_ms": float(np.min(v)),
                "max_ms": float(np.max(v)),
                "device": rec["device"],
                "csv_path": rec["csv_path"],
            }
        )
    return pd.DataFrame(rows)


def _reorder_records(records: list[dict]) -> list[dict]:
    """Apply preferred label ordering, then alphabetical fallback."""
    order_map = {name: i for i, name in enumerate(PREFERRED_LABEL_ORDER)}
    return sorted(
        records,
        key=lambda r: (
            order_map.get(str(r.get("label", "")).lower(), 10_000),
            str(r.get("label", "")).lower(),
        ),
    )


def _style_boxplot(bp: dict) -> None:
    """Apply consistent styling across all generated box plots."""
    for i, patch in enumerate(bp["boxes"]):
        patch.set_facecolor(PLOT_COLORS[i % len(PLOT_COLORS)])
        patch.set_alpha(0.30)
        patch.set_edgecolor("#2F2F2F")
    for med in bp["medians"]:
        med.set_color("#2F2F2F")
        med.set_linewidth(1.7)


def _whisker_bounds(bp: dict, idx: int) -> tuple[float, float]:
    """Return the low/high whisker bounds for a given box index."""
    low_whisker = bp["whiskers"][2 * idx]
    high_whisker = bp["whiskers"][2 * idx + 1]
    low_y = float(np.min(low_whisker.get_ydata()))
    high_y = float(np.max(high_whisker.get_ydata()))
    return low_y, high_y


def _annotation_anchor(label: str, median: float, low_y: float, high_y: float) -> tuple[float, int, str]:
    """Choose annotation placement to reduce label overlap between runs."""
    label_l = label.lower()
    if ("geogain" in label_l) or ("small" in label_l):
        return high_y, 8, "bottom"
    if ("default" in label_l) or ("big" in label_l):
        return low_y, -8, "top"
    return median, 6, "bottom"


def _plot(records: list[dict], out_path: Path, title: str, dpi: int, y_scale: str = "linear") -> None:
    """Render one box+scatter comparison plot for a selected y-axis scale."""
    labels = [r["label"] for r in records]
    values = [r["values"] for r in records]

    fig_w = max(10.0, 1.8 * len(labels) + 3.0)
    fig, ax = plt.subplots(figsize=(fig_w, 6.0))

    bp = ax.boxplot(values, labels=labels, patch_artist=True, showfliers=False)
    _style_boxplot(bp)

    if y_scale == "log":
        if any(np.any(v <= 0.0) for v in values):
            raise ValueError("Log-scale plotting requires strictly positive inference times.")
        ax.set_yscale("log")

    # Fixed seed keeps point jitter deterministic across runs.
    rng = np.random.default_rng(2026)
    for i, vals in enumerate(values, start=1):
        jitter = rng.uniform(-0.08, 0.08, size=vals.shape[0])
        ax.scatter(
            np.full(vals.shape[0], float(i), dtype=np.float64) + jitter,
            vals,
            s=15,
            alpha=0.45,
            color=PLOT_COLORS[(i - 1) % len(PLOT_COLORS)],
            edgecolors="none",
        )
        med = float(np.median(vals))
        low_y, high_y = _whisker_bounds(bp, i - 1)
        anchor_y, y_off, v_align = _annotation_anchor(str(labels[i - 1]), med, low_y, high_y)
        ax.annotate(
            f"med={med:.2f} ms\nn={vals.size}",
            xy=(i, anchor_y),
            xytext=(0, y_off),
            textcoords="offset points",
            ha="center",
            va=v_align,
            fontsize=8,
            annotation_clip=False,
        )

    ax.set_title(title)
    ax.set_ylabel("Inference time per sample (ms)")
    ax.set_xlabel("Model + Dataset")
    ax.grid(True, axis="y", alpha=0.25)
    ax.margins(y=0.18)
    plt.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def _out_path_for_scale(base_path: Path, y_scale: str, write_suffix: bool) -> Path:
    """Return output path with optional scale suffix."""
    if not write_suffix:
        return base_path
    return base_path.with_name(f"{base_path.stem}_{y_scale}{base_path.suffix}")


def main() -> None:
    """Parse CLI args, build plots, and write the summary CSV."""
    ap = argparse.ArgumentParser(
        description="Create a unified inference-time comparison plot across multiple runs."
    )
    ap.add_argument(
        "--runs",
        nargs="+",
        default=DEFAULT_RUN_DIRS,
        help=(
            "Run directories or inference_times_test.csv files. "
            "Default uses exp40-exp43."
        ),
    )
    ap.add_argument(
        "--out",
        type=str,
        default="runs/inference_compare/unified_inference_exp40_exp43.png",
        help="Output image path.",
    )
    ap.add_argument(
        "--summary_csv",
        type=str,
        default="runs/inference_compare/unified_inference_exp40_exp43_summary.csv",
        help="Output summary CSV path.",
    )
    ap.add_argument(
        "--title",
        type=str,
        default="Test Inference-Time Comparison",
        help="Plot title.",
    )
    ap.add_argument(
        "--y_scale",
        type=str,
        choices=("both", "linear", "log"),
        default="both",
        help=(
            "Y-axis scale. "
            "`both` writes two files (suffixes `_linear` and `_log`)."
        ),
    )
    ap.add_argument("--dpi", type=int, default=180, help="Figure DPI.")
    args = ap.parse_args()

    records = [_load_record(p) for p in args.runs]
    records = _reorder_records(records)

    # Use canonical ordering for cross-run comparison.
    out_path = Path(args.out)
    summary_path = Path(args.summary_csv)
    scales = ("linear", "log") if args.y_scale == "both" else (args.y_scale,)
    use_suffix = len(scales) > 1
    saved_plot_paths = []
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

    print("Unified inference plot(s) saved to:")
    for pp in saved_plot_paths:
        print(" ", pp)
    print("Inference summary saved to:")
    print(" ", summary_path)
    print("\nSummary (ms):")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
