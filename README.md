# Ultrasound Quality Correction

This repository trains ultrasound image correction models from paired "bad settings" and "good settings" B-mode clips. It includes:

- Manual video alignment for real paired good/bad recordings.
- A manual gain-map GUI for creating TGC/gain supervision maps.
- FFmpeg-based dataset extraction into temporal windows.
- EchoNet curved-probe and standalone linear synthetic data generation.
- PyTorch training for the default Retinex-style model and the GeoGain model.
- Single-run and multi-split experiment training.
- Video inference, desktop UI inference, validation, test, TGC, paired-quality, CPU-benchmark, export, and run-consistency utilities.

The most important real-data workflow is:

1. Put raw clips into `scene_*/good` and `scene_*/bad` folders.
2. Align each bad clip to its good reference with `scripts/manual_align_good_bad_videos.py`.
3. Draw or adjust manual correction gain maps with `scripts/manual_gain_map_gui.py`.
4. Extract frames/windows and import gain maps with `scripts/prepare_from_videos_ffmpeg.py`.
5. Train with `train.py --data_root <derived-dataset>`.

The examples below use PowerShell paths. On macOS/Linux, keep the same arguments and replace the shell variable syntax.

## Setup

Install Python dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install FFmpeg separately and make sure both `ffmpeg` and `ffprobe` are on `PATH`:

```powershell
ffmpeg -version
ffprobe -version
```

For GPU training, install the PyTorch build that matches your CUDA version if the default `requirements.txt` install does not pick the right one.

## Output Safety

Most commands in this repository write directly to the paths you pass in, and several scripts overwrite or append files if those paths already exist. For reproducible runs:

- Use a fresh `--out_dir` for every preprocessing run.
- Set a fresh `save.out_dir` in the YAML config before every training run.
- Use `--dry_run` first when a utility supports it.
- Keep the exact launch command next to the run artifacts.

Important overwrite behavior:

- `scripts/prepare_from_videos_ffmpeg.py` clears existing extracted PNGs inside target frame folders and overwrites `--log`.
- `train.py` writes `config_used.yaml`, metrics CSV/JSON files, checkpoints, samples, and appends to `epoch_log.csv` / `epoch_log.jsonl` under `save.out_dir`.
- In the current code, `config_used.yaml` is written before the CLI `--data_root` override is applied, so the saved config can still show the original YAML `data.root`. The run itself uses the override.
- Multi-split experiment mode prepares split datasets and run folders under the controller config's `save.out_dir`.

## Raw Data Layout

Real paired data should be organized by scene:

```text
data/my_study_raw/
  scene_001/
    good/
      reference.mp4
    bad/
      low_gain.mp4
      wrong_tgc.mp4
  scene_002/
    good/
      reference.mp4
    bad/
      overgain.mp4
```

`good` means the target/reference clip. `bad` means the clip that should be corrected.

Pairing rules:

- If a good and bad video have the same filename stem, they are paired together.
- Remaining bad videos are paired with an anchor good video from the same scene.
- For reproducible work, use one good reference per scene or matching filename stems. If a scene has several good references, give every bad clip a matching good filename stem.

Supported video extensions include `.mp4`, `.avi`, `.mov`, `.mkv`, `.mpg`, `.mpeg`, and `.m4v`.

## Step 1: Manual Video Alignment

Run the alignment UI on the raw scene folders:

```powershell
$raw = "data/my_study_raw"
$aligned = "data/my_study_aligned"

python scripts/manual_align_good_bad_videos.py --dataset_root $raw --align_json "$raw/manual_alignment.json" --export_out_root $aligned
```

The UI shows four panels: good frame, transformed bad frame, overlay, and absolute difference.

Useful controls:

- `,` / `.`: previous / next preview frame.
- `a` / `d`: temporal frame offset by -1 / +1. `A` / `D` changes by 5.
- `j` / `l`, `i` / `k`: x/y shift.
- `c` / `v`: rotation.
- `w` / `e`, `g` / `h`: x/y scale.
- `y` / `u`, `o` / `p`: x/y shear.
- `1` / `2`, `3` / `4`: keystone x/y.
- `[` / `]`: overlay alpha.
- `b`: cycle border mode.
- `z`: toggle auto-zoom.
- `s`: save current pair.
- `n`: save current pair and move to next.
- `x`: skip current pair.
- `q`: quit.

Outputs:

```text
data/my_study_raw/manual_alignment.json
data/my_study_aligned/
  scene_001/
    good/*.mp4
    bad/*.mp4
  scene_002/
    good/*.mp4
    bad/*.mp4
```

To align first and export later:

```powershell
python scripts/manual_align_good_bad_videos.py --dataset_root $raw --align_json "$raw/manual_alignment.json" --skip_export
python scripts/manual_align_good_bad_videos.py --dataset_root $raw --align_json "$raw/manual_alignment.json" --export_only --export_out_root $aligned
```

Use `--max_frames 200` if you want faster preview loading while aligning. Export still uses the full videos.

## Step 2: Manual Gain-Map Creation

After alignment, open the manual gain-map editor on the aligned videos:

```powershell
python scripts/manual_gain_map_gui.py --cfg config/geogain_linear_real_paired.yaml --dataset_root $aligned --init_mode ones --prefer_existing
```

The editor works in correction-gain space: values above `1.0` brighten the bad input, values below `1.0` darken it. It saves one `.npz` map per bad video:

```text
data/my_study_aligned/gain_maps/
  scene_001/
    low_gain.npz
    wrong_tgc.npz
  scene_002/
    overgain.npz
```

The `.npz` files contain `gain`, `delta`, `mask`, and metadata. By default they are saved as correction maps, and the extraction script converts them into the degradation-GT direction expected by the training config.

Useful controls:

- Left mouse drag: increase local correction gain.
- Right mouse drag: decrease local correction gain.
- Mouse wheel: brush radius.
- Drag the depth-vs-gain plot: shape the vertical/depth gain profile.
- `[` / `]`: brush radius.
- `-` / `=`: brush strength.
- `t`: toggle round/horizontal brush.
- `m`: toggle mask application.
- `o`: toggle mask outline.
- `z`: undo.
- `b`: smooth the 2D gain map.
- `k`: smooth the depth profile line.
- `r`: reset current map.
- `0`: reset overall gain knob to `1.0`.
- `,` / `.`: previous / next preview frame.
- `s`: save current video.
- `n`: save and move to next video.
- `x`: discard current edits and move to next video.
- `p`: previous video.
- `h`: toggle help.
- `q`: quit.

To continue only videos that still need maps:

```powershell
python scripts/manual_gain_map_gui.py --cfg config/geogain_linear_real_paired.yaml --dataset_root $aligned --only_missing
```

Quality check while editing: `Bad*Gain` should look closer to `Good Input` without destroying anatomy or making the foreground uniformly flat.

## Step 3: Extract Training Frames and Windows

Convert aligned videos plus manual gain maps into the training dataset layout:

```powershell
$derived = "data/my_study_aligned/derived"

python scripts/prepare_from_videos_ffmpeg.py --dataset_root $aligned --out_dir $derived --layout paired --fps 25 --win 5 --frame_gap_seconds 0 --max_windows_per_video 0 --generate_test_split --test_ratio 0.1 --split_ratio 0.8 --log "$derived/prepare_ffmpeg.log"
```

Important options:

- `--fps`: extraction frame rate.
- `--win`: temporal window length. The configs use `5`.
- `--frame_gap_seconds 0`: adjacent frames. Use `0.25` for wider temporal spacing.
- `--max_windows_per_video 0`: keep all possible windows. Use a small number like `5` for quick experiments.
- `--generate_test_split --test_ratio 0.1`: create train/val/test scene splits.
- `--crop_top_frac` and `--crop_lr_frac`: optional crop if your videos include labels or borders.
- `--gain_maps_root`: optional override. By default it reads `$aligned/gain_maps`.

Expected output:

```text
data/my_study_aligned/derived/
  frames/train/good/...
  frames/train/bad/...
  windows/train/good/<pair_id>/seq_00000/f00.png ... f04.png
  windows/train/bad/<pair_id>/seq_00000/f00.png ... f04.png
  windows/train/degrade_gt/<pair_id>/seq_00000/center.npz
  windows/val/...
  windows/test/...
  meta/...
```

At the end, the script prints a window summary and a `degrade_gt` summary. For a fully mapped dataset, the number of `degrade_gt` files should match the number of paired windows.

## Step 4: Train

For the recommended real linear-probe GeoGain model:

```powershell
python train.py --cfg config/geogain_linear_real_paired.yaml --data_root $derived
```

For the default Retinex-style paired baseline:

```powershell
python train.py --cfg config/real_paired.yaml --data_root $derived
```

`--data_root` overrides `data.root` in the YAML config, so you do not need to edit the config just to point at a local derived dataset.

Training writes outputs under the config's `save.out_dir`, for example:

```text
runs/geogain_linear_real_paired/
  config_used.yaml
  epoch_log.csv
  epoch_log.jsonl
  checkpoints/ckpt_e0001.pt
  samples/
  tgc_eval/
  test/
```

Useful config fields to adjust before a run:

- `save.out_dir`: choose a new run folder.
- `device`: use `cuda` for GPU or `cpu` for CPU-only debugging.
- `train.batch_size`: lower this if you run out of memory.
- `train.epochs`: number of epochs.
- `train.num_workers`: set to `0` if multiprocessing causes problems on Windows.
- `data.height` / `data.width`: training resize resolution.
- `data.split_test`: use `test` when you generated a test split; set to empty string to disable final test evaluation.

The real paired configs are already set up for manual gain supervision:

```yaml
degrade:
  enabled: false
  paired_only: true
train:
  predict_gain: true
  use_degradation_gt: true
  degradation_gt_gain_direction: degradation
  intensity_only: true
```

## Other Data Preprocessing Workflows

### EchoNet Curved-TGC Data

For EchoNet-style curved-probe clips, prepare paired synthetic curved-TGC windows with:

```powershell
$echonet = "data/echonet"
$echonet_derived = "data/echonet_derived"

python scripts/prepare_echonet_curved_pairs.py --video_dir $echonet --out_dir $echonet_derived --output_mode windows --win 5 --frame_gap_seconds 0 --max_windows_per_video 2 --generate_test_split --test_ratio 0.1 --split_ratio 0.8 --extensions "*.avi"
```

Expected output:

```text
data/echonet_derived/
  windows/train/good/<video_id>/seq_00000/f00.png ... f04.png
  windows/train/bad/<video_id>/seq_00000/f00.png ... f04.png
  windows/train/degrade_gt/<video_id>/seq_00000/center.npz
  windows/val/...
  windows/test/...
  meta/...
  summary.json
```

Use `--output_mode both` if you also want paired full clips under `clips/{train,val,test}/{good,bad}` for qualitative inspection or inference testing. Use `--no_test_split` when you only want train/val.

Train the EchoNet baseline and GeoGain variants with:

```powershell
python train.py --cfg config/echonet_synthetic.yaml --data_root $echonet_derived
python train.py --cfg config/geogain_curved_echonet.yaml --data_root $echonet_derived
```

### Standalone Linear Synthetic Data

The linear synthetic generator is useful for synthetic data development, previews, and legacy experiments:

```powershell
$linear_synth = "data/linear_synth_windows"

python datasets/generate_synth_data.py --mode windows --output-dir $linear_synth --num-scenes 100 --windows-per-scene 20 --frames-per-window 5 --seed 1337 --num-workers 1
```

This writes:

```text
data/linear_synth_windows/
  input_windows/img_0000_w000_in_f0.png ...
  label_windows/img_0000_w000_label.png
```

To generate paired MP4 clips instead:

```powershell
python datasets/generate_synth_data.py --mode videos --output-dir data/linear_synth_videos --num-scenes 20 --videos-per-scene 2 --video-seconds 2 --fps 10 --seed 1337 --num-workers 1
```

Video mode writes `input_videos/*.mp4` and `label_videos/*.mp4`. The current `train.py` configs expect the derived `windows/<split>/...` layout described above, so use the real-data or EchoNet preparation scripts for direct training, or adapt/convert this legacy synthetic layout before training.

### Legacy Flat Video Extraction

For an unpaired folder of ordinary videos, `scripts/prepare_from_videos.py` can extract train/val windows:

```powershell
python scripts/prepare_from_videos.py --video_dir data/clean_videos --out_dir data/clean_videos_derived --fps 25 --win 5 --split_ratio 0.8 --frame_gap_seconds 0.25 --max_windows_per_video 0
```

This writes `frames/{train,val}` and `windows/{train,val}` without good/bad pairing. For training with this layout, copy a config and enable on-the-fly degradation (`degrade.enabled: true`) instead of the paired/manual-GT settings used by the real paired configs.

## Quick Smoke Test

Use a tiny extraction first to confirm the full path works before spending time on the complete dataset:

```powershell
$derived_smoke = "data/my_study_aligned/derived_smoke"

python scripts/prepare_from_videos_ffmpeg.py --dataset_root $aligned --out_dir $derived_smoke --layout paired --fps 10 --win 5 --frame_gap_seconds 0 --max_windows_per_video 2 --split_ratio 0.8 --log "$derived_smoke/prepare_ffmpeg.log"
python train.py --cfg config/geogain_linear_real_paired.yaml --data_root $derived_smoke
```

For a true short smoke train, copy the config and reduce `train.epochs`, `data.height`, `data.width`, and `save.out_dir`.

## Multi-Split Experiment Runs

`train.py` also supports controller configs that prepare a fresh split and then train multiple model configs for comparison.

Real paired multi-split controller:

```powershell
python train.py --cfg config/experiment_real_multisplit.yaml
```

EchoNet multi-split controller:

```powershell
python train.py --cfg config/experiment_echonet_multisplit.yaml
```

Before launching, edit the controller YAML:

- `save.out_dir`: experiment output root.
- `experiment.num_splits`: how many split seeds to run in this launch.
- `experiment.split_start_index`: offset for chunked runs.
- `experiment.keep_prepared_data`: whether to keep generated split datasets.
- `experiment.prep.args.dataset_root`: real paired aligned dataset root.
- `experiment.prep.args.video_dir`: EchoNet source video root.
- `experiment.models`: model names and config files to compare.

In experiment mode, `--data_root` is ignored because each split gets its own generated derived dataset. Outputs are written under:

```text
runs/<experiment_name>/experiment/
  splits/split_XX_seed_YYYY/derived/
  runs/split_XX_seed_YYYY/<model_name>/
  summary/
```

## Evaluating Data and Runs

Run basic validation metrics from a trained checkpoint:

```powershell
python scripts/eval_metrics.py --cfg config/geogain_linear_real_paired.yaml --data_root $derived --ckpt "runs/geogain_linear_real_paired/checkpoints/ckpt_e0040.pt" --device cuda
```

`scripts/eval_metrics.py` evaluates the config's `data.split_val`; it does not take a `--split` argument. For test-set metrics, use the final test evaluation that `train.py` runs when `test.enabled: true` and `data.split_test: test`, or copy the config and set `data.split_val: test`.

Run TGC-style analysis on frames:

```powershell
python tgc_eval.py --frames-dir data/clip_frames --output-csv runs/tgc_metrics.csv --output-json runs/tgc_metrics.json
```

Run TGC-style analysis on a video against a reference:

```powershell
python tgc_eval.py --video data/videos/carotis_1.mov --ref-video data/videos/carotis_2.mov --output-csv runs/tgc_video_metrics.csv --output-json runs/tgc_video_metrics.json
```

Optional perceptual extras for LPIPS and FID-like evaluation:

```powershell
python -m pip install .[fid]
```

`train.py` can also run clip-level TGC validation each epoch through `val.tgc_eval` in the config. Outputs are written under the run directory, usually in `tgc_eval/` and per-epoch validation folders.

## Inference

Run full-video correction from a trained checkpoint:

```powershell
python video_infer.py --checkpoint "runs/geogain_linear_real_paired/checkpoints/ckpt_e0040.pt" --input-video "data/videos/input.mov" --output-video "runs/inference/input_corrected.mp4" --prefer-ema --summary-json "runs/inference/input_corrected_summary.json"
```

Useful options:

- `--device auto|cpu|cuda`: inference device.
- `--batch-size`: temporal-window batch size.
- `--win`: temporal window size; keep it consistent with the training config.
- `--disable-stabilization`: turn off temporal gain stabilization.
- `--gain-amp`, `--gain-gamma`, `--blend-to-gain`, `--suppress-residual`: post-processing controls.

Launch the desktop inference UI with:

```powershell
python ui_inference.py
```

The UI needs a desktop session and the GUI dependencies from `requirements.txt`.

## CPU Benchmarks

For existing single-run folders, inspect the CPU benchmark plan first:

```powershell
python scripts/run_cpu_inference_benchmark.py --runs runs/real_paired runs/geogain_linear_real_paired --real_root $derived --out_root runs_cpu/real_pair_benchmark --dry_run
```

Remove `--dry_run` to run the benchmark. Use `--echonet_root` for EchoNet runs or `--data_root` to override every run's dataset root.

For multi-split experiment folders:

```powershell
python scripts/benchmark_cpu_multisplit_fps.py --experiment_dirs runs/real_multisplit_compare/experiment --out_dir runs_cpu/rq2_cpu_fps_benchmark --dry_run
```

Useful options:

- `--recreate_missing_splits`: regenerate missing split datasets from the experiment config.
- `--real_dataset_root` / `--echonet_video_dir`: override source data used for split recreation.
- `--delete_split_after_benchmark`: delete recreated split data after benchmarking.
- `--export_qualitative_gain_maps`: also export sampled bad/reference/gain-map folders.

## Qualitative and Expert-Eval Exports

Export real multi-split artifacts for expert review:

```powershell
python scripts/export_real_expert_eval.py --experiment_dir runs/real_multisplit_compare/experiment --out_dir runs/real_multisplit_compare/expert_eval_exports --models default geogain --eval_split test --max_samples_per_run 20 --dry_run
```

Remove `--dry_run` to write the exports. The script can also recreate missing split datasets with `--recreate_missing_splits --dataset_root <real-aligned-root>`.

Export EchoNet gain-map previews:

```powershell
python scripts/export_echonet_gain_maps_png.py --data_root $echonet_derived --split val --source windows --selection largest_effect --num 12 --out_dir previews/echonet_gain_maps
```

Export EchoNet bad/gain/good triplets:

```powershell
python scripts/export_echonet_bad_gain_good.py --data_root $echonet_derived --split val --selection largest_diff --num 12 --out_dir previews/echonet_triplets
```

Plot common comparison summaries:

```powershell
python scripts/plot_unified_inference.py --runs runs/real_paired runs/geogain_linear_real_paired --out runs/inference_compare/unified_inference.png --summary_csv runs/inference_compare/unified_inference_summary.csv
python scripts/plot_unified_anatomy_metrics.py --runs runs/real_paired runs/geogain_linear_real_paired --out runs/inference_compare/anatomy_metrics.png --summary_csv runs/inference_compare/anatomy_metrics_summary.csv
python scripts/plot_paired_quality_val_test_boxplot.py --run_dir runs/geogain_linear_real_paired
```

## Cross-Run Consistency Analysis

Analyze whether paired-quality metric improvements are consistent across repeated runs:

```powershell
python scripts/analyze_paired_quality_run_consistency.py --runs runs/exp40_default_real runs/exp41_geogain_real --splits val test --center median --interval bootstrap_ci --out_dir runs/paired_quality_run_consistency
```

Replot from an existing summary CSV:

```powershell
python scripts/analyze_paired_quality_run_consistency.py --run_level_csv runs/paired_quality_run_consistency/run_level_summary.csv --center median --interval iqr --out_dir runs/paired_quality_run_consistency_replot
```

## Troubleshooting

- `ffmpeg and ffprobe not found on PATH`: install FFmpeg and restart the terminal.
- `No good/bad video pairs found`: check that each `scene_*` folder contains both `good/` and `bad/` subfolders with supported video files.
- `degrade_gt` count is zero: create manual maps first, or pass the correct `--gain_maps_root`.
- The GUI window does not appear: run from a desktop session with OpenCV GUI support, not a headless terminal.
- Training runs out of GPU memory: lower `train.batch_size`, `data.height`, and `data.width`.
- Windows DataLoader issues: set `train.num_workers: 0` in the config.
- Very small datasets may not create usable splits. Use at least two scenes for train/val and at least three scenes for train/val/test.

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.
