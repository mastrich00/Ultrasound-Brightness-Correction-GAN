"""
Datasets for training from single videos.

- SynthPairsDataset: single frames, on-the-fly degrade -> (bad, good).
- WindowDataset: temporal windows from videos. Only the **center frame**
  is degraded to become the "bad" input; neighbors remain clean for context.

Returns both the clean window and the degraded center so the training loop
can replace the center frame and feed a mixed window to the generator.
"""

import glob
import os
import random

import cv2
import numpy as np
import torch
import torch.utils.data as data
import torchvision.transforms.functional as TF

from datasets.degrade import BadSettingsSynth
from utils.ops import to_float01


def _list_png_files(seq_dir):
    """Return a stable frame ordering for one sequence directory."""
    return sorted(glob.glob(os.path.join(seq_dir, "*.png")))


def warp_to_target(src_tensor, tgt_tensor, max_disp=3.0):
    """
    Safely warp src_tensor to tgt_tensor using bounded Farnebäck flow.
    If flow is unreliable, returns src_tensor unchanged.

    Args:
        src_tensor: torch [1,H,W] or [H,W], float [0,1]
        tgt_tensor: torch [1,H,W] or [H,W], float [0,1]
        max_disp: maximum allowed displacement in pixels
    """
    src = src_tensor.detach().cpu().numpy()
    tgt = tgt_tensor.detach().cpu().numpy()

    if src.ndim == 3 and src.shape[0] == 1:
        src = src[0]
    if tgt.ndim == 3 and tgt.shape[0] == 1:
        tgt = tgt[0]

    height, width = src.shape

    # Convert to uint8 for Farnebäck
    src_u8 = (np.clip(src, 0.0, 1.0) * 255).astype(np.uint8)
    tgt_u8 = (np.clip(tgt, 0.0, 1.0) * 255).astype(np.uint8)

    # Estimate flow
    flow = cv2.calcOpticalFlowFarneback(
        src_u8,
        tgt_u8,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0,
    )

    # --- SAFETY CHECKS ---

    # Flow magnitude
    mag = np.linalg.norm(flow, axis=2)
    mean_mag = mag.mean()
    max_mag = mag.max()

    # Reject nonsense flow
    if not np.isfinite(mean_mag) or max_mag > 40.0:
        # Flow is unreliable → do NOT warp
        return src_tensor.clone()

    print(f"[reg] mean flow: {mean_mag:.2f}, max flow: {max_mag:.2f} - not rejected")

    # Clamp flow to small motion (critical)
    flow = np.clip(flow, -max_disp, max_disp)

    # Build remap grid
    grid_x, grid_y = np.meshgrid(np.arange(width), np.arange(height))
    map_x = (grid_x + flow[..., 0]).astype(np.float32)
    map_y = (grid_y + flow[..., 1]).astype(np.float32)

    # Warp with BORDER_REPLICATE (NOT CONSTANT)
    warped = cv2.remap(
        src,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    warped = np.clip(warped, 0.0, 1.0).astype(np.float32)
    return torch.from_numpy(warped).unsqueeze(0)


def imread_gray_float(path, H=None, W=None):
    """Load PNG/JPG as grayscale float [0,1] with optional resize."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"Failed to read {path}")
    if H is not None and W is not None:
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    img = torch.from_numpy(img).unsqueeze(0)  # [1,H,W], uint8
    return to_float01(img)  # [1,H,W], float in [0,1]


def _load_npz_map_float(path, key, H=None, W=None):
    with np.load(path) as data:
        if key not in data:
            return None
        arr = data[key]
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim > 2:
        arr = np.squeeze(arr)
    if arr.ndim != 2:
        return None
    if H is not None and W is not None and (arr.shape[0] != H or arr.shape[1] != W):
        arr = cv2.resize(arr, (W, H), interpolation=cv2.INTER_LINEAR)
    return torch.from_numpy(arr).unsqueeze(0)


def _load_npz_vector_float(path, key, length=None):
    with np.load(path) as data:
        if key not in data:
            return None
        arr = data[key]
    arr = np.asarray(arr, dtype=np.float32).reshape(-1)
    if length is not None:
        if arr.size < int(length):
            return None
        arr = arr[: int(length)]
    return torch.from_numpy(arr)


def _apply_window_augmentations(
    frames,
    bad_center,
    good_center,
    aug_cfg,
    rng=None,
    sample_mode="unpaired_good",
    aux_maps=None,
):
    """
    Realistic window augmentation with pair-preserving behavior.

    For paired samples, geometric transforms are still applied jointly, but
    photometric jitter is kept conservative so that `good_center` remains a
    plausible "good settings" target.
    """
    if not aug_cfg or not aug_cfg.get("enabled", False):
        if aux_maps is None:
            return frames, bad_center, good_center
        return frames, bad_center, good_center, aux_maps

    _r = random.Random(rng)
    T, _, H, W = frames.shape
    if aux_maps is not None:
        aux_maps = {k: v.clone() for k, v in aux_maps.items()}

    is_paired = sample_mode == "paired"
    paired_safe_mode = is_paired and bool(aug_cfg.get("preserve_paired_good", True))
    has_gt_aux = is_paired and (aux_maps is not None) and ("degrade_gt_gain" in aux_maps)
    disable_paired_photometric_if_gt = bool(aug_cfg.get("disable_paired_photometric_if_gt", True))
    disable_paired_photometric = has_gt_aux and disable_paired_photometric_if_gt

    def _apply_gain_gamma(x, gain, gamma):
        return (x * gain).clamp_min(0.0).pow(gamma).clamp(0.0, 1.0)

    def _sample_gain(std):
        if std <= 0:
            return 1.0
        return max(0.05, float(_r.gauss(1.0, std)))

    def _apply_to_aux_maps(transform):
        """Apply the same spatial transform to every auxiliary map."""
        if aux_maps is None:
            return
        for key in list(aux_maps.keys()):
            aux_maps[key] = transform(aux_maps[key])

    def _resize_3d(x, out_h, out_w):
        return torch.nn.functional.interpolate(
            x.unsqueeze(0), size=(out_h, out_w), mode="bilinear", align_corners=False
        ).squeeze(0)

    def _fix_size(x, target_h, target_w):
        h, w = x.shape[-2], x.shape[-1]
        if h > target_h:
            sh = (h - target_h) // 2
            x = x[..., sh:sh + target_h, :]
        elif h < target_h:
            pad_top = (target_h - h) // 2
            pad_bottom = target_h - h - pad_top
            x = torch.nn.functional.pad(
                x, (0, 0, pad_top, pad_bottom), mode="constant", value=0.0
            )
        if w > target_w:
            sw = (w - target_w) // 2
            x = x[..., :, sw:sw + target_w]
        elif w < target_w:
            pad_left = (target_w - w) // 2
            pad_right = target_w - w - pad_left
            x = torch.nn.functional.pad(
                x, (pad_left, pad_right, 0, 0), mode="constant", value=0.0
            )
        return x

    def _zero_exposed_edge_3d(x, shift):
        if shift > 0:
            x[:, :, :shift] = 0.0
        else:
            x[:, :, shift:] = 0.0
        return x

    # 1) horizontal flip
    if _r.random() < float(aug_cfg.get("hflip_prob", 0.0)):
        frames = torch.flip(frames, dims=[3])
        bad_center = torch.flip(bad_center, dims=[2])
        good_center = torch.flip(good_center, dims=[2])
        _apply_to_aux_maps(lambda x: torch.flip(x, dims=[2]))

    # 2) small lateral translation (roll + zero-pad at exposed edge)
    max_tx = int(aug_cfg.get("translate_px", 0))
    if max_tx > 0:
        tx = _r.randint(-max_tx, max_tx)
        if tx != 0:
            frames = torch.roll(frames, shifts=tx, dims=3)
            bad_center = torch.roll(bad_center, shifts=tx, dims=2)
            good_center = torch.roll(good_center, shifts=tx, dims=2)
            _apply_to_aux_maps(lambda x: torch.roll(x, shifts=tx, dims=2))
            if tx > 0:
                frames[:, :, :, :tx] = 0.0
                bad_center[:, :, :tx] = 0.0
                good_center[:, :, :tx] = 0.0
            else:
                frames[:, :, :, tx:] = 0.0
                bad_center[:, :, tx:] = 0.0
                good_center[:, :, tx:] = 0.0
            _apply_to_aux_maps(lambda x: _zero_exposed_edge_3d(x, tx))

    # 3) small isotropic scale (zoom)
    smin = float(aug_cfg.get("scale_min", 1.0))
    smax = float(aug_cfg.get("scale_max", 1.0))
    if smin > smax:
        smin, smax = smax, smin
    if smin < 1.0 or smax > 1.0:
        scale = _r.uniform(smin, smax)
        if abs(scale - 1.0) > 1e-6:
            new_h = max(1, int(round(H * scale)))
            new_w = max(1, int(round(W * scale)))
            frames = torch.nn.functional.interpolate(
                frames, size=(new_h, new_w), mode="bilinear", align_corners=False
            )
            bad_center = torch.nn.functional.interpolate(
                bad_center.unsqueeze(0), size=(new_h, new_w), mode="bilinear", align_corners=False
            ).squeeze(0)
            good_center = torch.nn.functional.interpolate(
                good_center.unsqueeze(0), size=(new_h, new_w), mode="bilinear", align_corners=False
            ).squeeze(0)
            _apply_to_aux_maps(lambda x: _resize_3d(x, new_h, new_w))

            frames = _fix_size(frames, H, W)
            bad_center = _fix_size(bad_center.unsqueeze(0), H, W).squeeze(0)
            good_center = _fix_size(good_center.unsqueeze(0), H, W).squeeze(0)
            _apply_to_aux_maps(lambda x: _fix_size(x.unsqueeze(0), H, W).squeeze(0))

    # 4) global gain + gamma (shared across sample)
    gain_min = float(aug_cfg.get("gain_min", 1.0))
    gain_max = float(aug_cfg.get("gain_max", 1.0))
    gamma_min = float(aug_cfg.get("gamma_min", 1.0))
    gamma_max = float(aug_cfg.get("gamma_max", 1.0))
    if gain_min > gain_max:
        gain_min, gain_max = gain_max, gain_min
    if gamma_min > gamma_max:
        gamma_min, gamma_max = gamma_max, gamma_min

    if paired_safe_mode:
        paired_gain_jitter = abs(float(aug_cfg.get("paired_gain_jitter", 0.03)))
        paired_gamma_jitter = abs(float(aug_cfg.get("paired_gamma_jitter", 0.03)))
        gain_min = max(gain_min, 1.0 - paired_gain_jitter)
        gain_max = min(gain_max, 1.0 + paired_gain_jitter)
        gamma_min = max(gamma_min, 1.0 - paired_gamma_jitter)
        gamma_max = min(gamma_max, 1.0 + paired_gamma_jitter)

    if disable_paired_photometric:
        gain = 1.0
        gamma = 1.0
    else:
        gain = _r.uniform(gain_min, gain_max) if gain_min <= gain_max else 1.0
        gamma = _r.uniform(gamma_min, gamma_max) if gamma_min <= gamma_max else 1.0
    frames = _apply_gain_gamma(frames, gain, gamma)
    bad_center = _apply_gain_gamma(bad_center, gain, gamma)
    good_center = _apply_gain_gamma(good_center, gain, gamma)

    # 5) optional temporal gain jitter (off by default)
    if disable_paired_photometric:
        per_frame_gain_std = 0.0
    elif paired_safe_mode:
        per_frame_gain_std = float(aug_cfg.get("paired_per_frame_gain_std", 0.0))
    else:
        per_frame_gain_std = float(aug_cfg.get("per_frame_gain_std", 0.0))
    if per_frame_gain_std > 0:
        gains = [_sample_gain(per_frame_gain_std) for _ in range(T)]
        for t, g in enumerate(gains):
            frames[t] = (frames[t] * g).clamp(0.0, 1.0)
        center_gain = gains[T // 2]
        bad_center = (bad_center * center_gain).clamp(0.0, 1.0)
        good_center = (good_center * center_gain).clamp(0.0, 1.0)

    if paired_safe_mode and not disable_paired_photometric:
        bad_only_gain_std = float(aug_cfg.get("paired_bad_gain_std", 0.0))
        if bad_only_gain_std > 0:
            bad_center = (bad_center * _sample_gain(bad_only_gain_std)).clamp(0.0, 1.0)

    # Keep stronger corruptions away from paired targets by default.
    if not paired_safe_mode:
        noise_std = float(aug_cfg.get("gaussian_noise_std", 0.0))
        if noise_std > 0:
            frames = (frames + torch.randn_like(frames) * noise_std).clamp(0.0, 1.0)
            center_noise = torch.randn_like(bad_center) * noise_std
            bad_center = (bad_center + center_noise).clamp(0.0, 1.0)
            good_center = (good_center + center_noise).clamp(0.0, 1.0)

        if _r.random() < float(aug_cfg.get("blur_prob", 0.0)):
            k = int(aug_cfg.get("blur_kernel", 3))
            if k % 2 == 0:
                k += 1
            k = max(3, k)
            frames = TF.gaussian_blur(frames, kernel_size=[k, k])
            bad_center = TF.gaussian_blur(bad_center, kernel_size=[k, k])
            good_center = TF.gaussian_blur(good_center, kernel_size=[k, k])

        if _r.random() < float(aug_cfg.get("cutout_prob", 0.0)):
            max_size = int(min(H, W) * float(aug_cfg.get("cutout_max_frac", 0.2)))
            if max_size >= 4:
                ch = _r.randint(1, max_size)
                cw = _r.randint(1, max_size)
                top = _r.randint(0, H - ch)
                left = _r.randint(0, W - cw)
                frames[:, :, top:top + ch, left:left + cw] = 0.0
                bad_center[:, top:top + ch, left:left + cw] = 0.0
                good_center[:, top:top + ch, left:left + cw] = 0.0

        if T > 1 and _r.random() < float(aug_cfg.get("temporal_jitter_prob", 0.0)):
            choices = [i for i in range(T) if i != (T // 2)]
            pick = _r.choice(choices)
            tmp = frames[T // 2].clone()
            frames[T // 2] = frames[pick]
            frames[pick] = tmp
            bad_center = frames[T // 2].clone()
            good_center = frames[T // 2].clone()

        if (
            "mix_centers_pool" in aug_cfg
            and float(aug_cfg.get("mix_prob", 0.0)) > 0
            and isinstance(aug_cfg["mix_centers_pool"], list)
            and len(aug_cfg["mix_centers_pool"]) > 0
        ):
            if _r.random() < float(aug_cfg.get("mix_prob", 0.0)):
                pool = aug_cfg["mix_centers_pool"]
                center_tensor = pool[_r.randrange(len(pool))]
                if isinstance(center_tensor, torch.Tensor) and center_tensor.shape[-2:] == (H, W):
                    bad_center = center_tensor.clone()

    if aux_maps is None:
        return frames, bad_center, good_center
    return frames, bad_center, good_center, aux_maps


class SynthPairsDataset(data.Dataset):
    """
    Frame-level synthetic pairs for sanity checks and pretraining.

    Directory:
      data_root/frames/{split}/**/*.png
    """

    def __init__(self, data_root, split, H, W, degrade_cfg, identity_prob=0.1):
        self.paths = sorted(
            glob.glob(
                os.path.join(data_root, "frames", split, "**", "*.png"), recursive=True
            )
        )
        self.H, self.W = H, W
        self.synth = BadSettingsSynth(degrade_cfg)
        self.identity_prob = identity_prob

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        p = self.paths[idx]
        good = imread_gray_float(p, self.H, self.W)  # [1,H,W]
        # With small probability, keep identity to stabilize training.
        if random.random() < self.identity_prob:
            bad = good.clone()
            identity = 1.0
        else:
            bad = self.synth(good)  # degrade [1,H,W] -> [1,H,W]
            identity = 0.0
        return {
            "bad": bad,
            "good": good,
            "identity": torch.tensor([identity], dtype=good.dtype),
            "path": p,
        }


class WindowDataset(data.Dataset):
    """
    Temporal windows for main training.

    If the data tree contains both windows/{split}/good/... and windows/{split}/bad/...
    and config.degrade.enabled is False, the dataset will search for matching sequences
    and produce (frames=good_window, bad_center=bad_center, good_center=good_center) pairs.
    Otherwise (degrade.enabled True) it behaves as before: degrades center on-the-fly.
    """

    def __init__(
        self,
        data_root,
        split,
        win,
        H,
        W,
        degrade_cfg,
        identity_prob=0.1,
        augment_cfg=None,
        register_pairs=False,
        paired_neighbor_mode="good",
        paired_bad_neighbor_prob=0.0,
    ):
        self.win = win
        self.H, self.W = H, W
        self.identity_prob = identity_prob
        self.synth_enabled = bool(degrade_cfg.get("enabled", True))
        self.synth = BadSettingsSynth(degrade_cfg) if self.synth_enabled else None
        self.register_pairs = bool(register_pairs)
        mode = str(paired_neighbor_mode).strip().lower()
        if mode not in ("good", "bad", "mixed"):
            mode = "good"
        self.paired_neighbor_mode = mode
        self.paired_bad_neighbor_prob = float(min(1.0, max(0.0, paired_bad_neighbor_prob)))

        # find good and bad seq dirs if available
        good_base = os.path.join(data_root, "windows", split, "good")
        bad_base = os.path.join(data_root, "windows", split, "bad")
        self.paired_samples = []   # list of tuples (good_seq_dir, bad_seq_dir, degrade_gt_center_npz or None)
        self.unpaired_good = []    # fallback
        self.unpaired_bad = []
        self.split = split
        self.augment_cfg = augment_cfg or {}

        def collect_seqs(scene_dir):
            """Return dict {seq_basename: full_path} by searching recursively under scene_dir."""
            seq_map = {}
            if not os.path.isdir(scene_dir):
                return seq_map
            # look for seq_* at depth 1 or 2: scene/<vid>/seq_*  OR scene/seq_*
            # first try direct seq_* under scene_dir
            for d in sorted(glob.glob(os.path.join(scene_dir, "seq_*"))):
                seq_map[os.path.basename(d)] = d
            # then look one level deeper: scene/*/seq_*
            for sub in sorted(glob.glob(os.path.join(scene_dir, "*"))):
                if os.path.isdir(sub):
                    for d in sorted(glob.glob(os.path.join(sub, "seq_*"))):
                        if os.path.isdir(d):
                            # if same seq name already present, prefer the one directly under scene (keep existing)
                            seq_map.setdefault(os.path.basename(d), d)
            return seq_map

        if os.path.isdir(good_base) and os.path.isdir(bad_base) and not self.synth_enabled:
            # Match sequence names between good and bad
            for scene in sorted(os.listdir(good_base)):
                good_scene_dir = os.path.join(good_base, scene)
                bad_scene_dir = os.path.join(bad_base, scene)
                if not os.path.isdir(good_scene_dir):
                    continue
                good_seqs = collect_seqs(good_scene_dir)   # {seq_name: path}
                bad_seqs  = collect_seqs(bad_scene_dir) if os.path.isdir(bad_scene_dir) else {}
                # add pairs where both exist (match by seq basename)
                for name, gpath in good_seqs.items():
                    if name in bad_seqs:
                        rel_good = os.path.relpath(gpath, good_base)
                        gt_center_npz = os.path.join(
                            data_root, "windows", split, "degrade_gt", rel_good, "center.npz"
                        )
                        if not os.path.isfile(gt_center_npz):
                            gt_center_npz = None
                        self.paired_samples.append((gpath, bad_seqs[name], gt_center_npz))
                    else:
                        self.unpaired_good.append(gpath)
                # any bad-only sequences
                for name, bpath in bad_seqs.items():
                    if name not in good_seqs:
                        self.unpaired_bad.append(bpath)
        else:
            # fallback: collect any seq_* under windows/{split} recursively
            base = os.path.join(data_root, "windows", split)
            seq_dirs = sorted(glob.glob(os.path.join(base, "**", "seq_*"), recursive=True))
            for sd in seq_dirs:
                frames = sorted(glob.glob(os.path.join(sd, "*.png")))
                if len(frames) == win:
                    # treat as good-window fallback for synth mode
                    self.unpaired_good.append(sd)

        # build final sample list depending on availability
        self.samples = []
        if len(self.paired_samples) > 0:
            # If paired windows are available, use them
            for g, b, gt in self.paired_samples:
                self.samples.append({"mode": "paired", "good": g, "bad": b, "degrade_gt": gt})
        else:
            # use unpaired good windows (for synth) or unpaired bad if needed
            for g in self.unpaired_good:
                self.samples.append({"mode": "unpaired_good", "good": g})
            for b in self.unpaired_bad:
                self.samples.append({"mode": "unpaired_bad", "bad": b})

        if len(self.samples) == 0:
            raise RuntimeError("No window samples found. Run scripts/prepare_from_videos.py first.")

    def _select_paired_neighbor_source(self, idx):
        """
        Decide whether paired-sample neighbors come from the good or bad window.
        """
        mode = self.paired_neighbor_mode
        if mode == "good":
            return "good"
        if mode == "bad":
            return "bad"
        # Mixed mode: stochastic for train, deterministic hash for val/test.
        p_bad = self.paired_bad_neighbor_prob
        if self.split == "train":
            return "bad" if random.random() < p_bad else "good"
        key = (int(idx) * 1103515245 + 12345) & 0x7FFFFFFF
        frac = float(key) / float(0x7FFFFFFF)
        return "bad" if frac < p_bad else "good"

    def _list_sequence_paths(self, seq_dir):
        return _list_png_files(seq_dir)

    def _read_images(self, frame_paths):
        return [imread_gray_float(p, self.H, self.W) for p in frame_paths]

    def _load_sequence_images(self, seq_dir):
        """Load one sequence as ordered frame paths + grayscale tensors."""
        frame_paths = self._list_sequence_paths(seq_dir)
        images = self._read_images(frame_paths)
        return frame_paths, images

    def _load_sequence_stack(self, seq_dir):
        frame_paths, images = self._load_sequence_images(seq_dir)
        return frame_paths, torch.stack(images, dim=0)

    def _load_degrade_gt_maps(self, gt_path):
        """
        Load optional degradation supervision maps for paired samples.

        Returns:
            (gt_maps_dict_or_none, apex_xy_or_none)
        """
        if gt_path is None or not os.path.isfile(gt_path):
            return None, None

        gt_gain = _load_npz_map_float(gt_path, "gain", self.H, self.W)
        gt_delta = _load_npz_map_float(gt_path, "delta", self.H, self.W)
        gt_mask = _load_npz_map_float(gt_path, "mask", self.H, self.W)
        gt_depth = _load_npz_map_float(gt_path, "depth", self.H, self.W)
        gt_apex_xy = _load_npz_vector_float(gt_path, "apex_xy", length=2)

        if gt_gain is None or gt_delta is None or gt_mask is None:
            return None, gt_apex_xy

        gt_maps = {
            "degrade_gt_gain": gt_gain,
            "degrade_gt_delta": gt_delta,
            "degrade_gt_mask": gt_mask.clamp(0.0, 1.0),
        }
        if gt_depth is not None:
            gt_maps["degrade_gt_depth"] = gt_depth.clamp(0.0, 1.0)
        return gt_maps, gt_apex_xy

    def _maybe_apply_window_augmentations(
        self,
        frames,
        bad_center,
        good_center,
        sample_mode,
        aux_maps=None,
    ):
        """Apply train-time window augmentations, preserving tuple shape."""
        if self.split != "train" or not self.augment_cfg.get("enabled", False):
            if aux_maps is None:
                return frames, bad_center, good_center
            return frames, bad_center, good_center, aux_maps

        if aux_maps is None:
            return _apply_window_augmentations(
                frames,
                bad_center,
                good_center,
                self.augment_cfg,
                sample_mode=sample_mode,
            )
        return _apply_window_augmentations(
            frames,
            bad_center,
            good_center,
            self.augment_cfg,
            sample_mode=sample_mode,
            aux_maps=aux_maps,
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        if s["mode"] == "paired":
            # Paired mode: good/bad windows exist for the same sequence.
            good_paths = self._list_sequence_paths(s["good"])
            bad_paths = self._list_sequence_paths(s["bad"])

            # Keep the historical safety behavior: require at least `win` frames.
            if len(good_paths) < self.win or len(bad_paths) < self.win:
                raise IndexError(
                    f"Sequence too short: good={len(good_paths)}, bad={len(bad_paths)}, win={self.win}"
                )

            imgs_good = self._read_images(good_paths[:self.win])
            imgs_bad = self._read_images(bad_paths[:self.win])

            neighbor_source = self._select_paired_neighbor_source(idx)
            if neighbor_source == "bad":
                frames = torch.stack(imgs_bad, dim=0)
            else:
                frames = torch.stack(imgs_good, dim=0)
            center = self.win // 2
            bad_center = imgs_bad[center]
            good_center = imgs_good[center]

            gt_maps, gt_apex_xy = self._load_degrade_gt_maps(s.get("degrade_gt"))

            # Optional registration: align bad center to good center.
            if self.register_pairs:
                try:
                    bad_center = warp_to_target(bad_center, good_center)
                except Exception:
                    # On registration failure, keep the original bad center.
                    pass

            identity = 0.0
            if gt_maps is None:
                frames, bad_center, good_center = self._maybe_apply_window_augmentations(
                    frames,
                    bad_center,
                    good_center,
                    sample_mode=s["mode"],
                )
            else:
                frames, bad_center, good_center, gt_maps = self._maybe_apply_window_augmentations(
                    frames,
                    bad_center,
                    good_center,
                    sample_mode=s["mode"],
                    aux_maps=gt_maps,
                )

            out = {
                "frames": frames,
                "bad_center": bad_center,
                "good_center": good_center,
                "identity": torch.tensor([identity], dtype=good_center.dtype),
                "seq": (s["good"], s["bad"]),
            }
            if gt_maps is not None:
                out.update(gt_maps)
                if gt_apex_xy is not None:
                    out["degrade_gt_apex_xy"] = gt_apex_xy.to(dtype=good_center.dtype)
            return out

        elif s["mode"] == "unpaired_good":
            # Unpaired-good mode: degrade only the center frame on-the-fly.
            frames_paths, stack = self._load_sequence_stack(s["good"])
            center = stack[self.win // 2]
            if self.synth_enabled:
                if random.random() < self.identity_prob:
                    bad_center = center.clone()
                    identity = 1.0
                else:
                    bad_center = self.synth(center)
                    identity = 0.0
            else:
                # No synth and no paired bad -> treat center as both bad and good (identity)
                bad_center = center.clone()
                identity = 1.0
            stack, bad_center, center = self._maybe_apply_window_augmentations(
                stack,
                bad_center,
                center,
                sample_mode=s["mode"],
            )

            return {
                "frames": stack,
                "bad_center": bad_center,
                "good_center": center,
                "identity": torch.tensor([identity], dtype=center.dtype),
                "seq": frames_paths,
            }

        else:  # unpaired_bad
            # Only bad sequences available; use bad window as input and leave good center as same (no pair)
            frames_paths, stack = self._load_sequence_stack(s["bad"])
            center = stack[self.win // 2]
            bad_center = center
            good_center = center.clone()
            stack, bad_center, good_center = self._maybe_apply_window_augmentations(
                stack,
                bad_center,
                good_center,
                sample_mode=s["mode"],
            )

            return {
                "frames": stack,  # these are bad frames (less ideal)
                "bad_center": bad_center,
                "good_center": good_center,
                "identity": torch.tensor([1.0], dtype=center.dtype),
                "seq": frames_paths,
            }
