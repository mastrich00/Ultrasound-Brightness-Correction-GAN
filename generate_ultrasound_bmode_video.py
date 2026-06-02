"""
Synthetic Carotid-Artery B-mode Ultrasound Video Generator  (L11-5V)
=====================================================================
Generates B-mode videos that resemble a longitudinal/transverse carotid
artery scan:

  - Wide landscape image (probe covers ~5 cm lateral × 4.5 cm depth)
  - Bright near-field band at the top (skin / coupling-gel interface)
  - Subcutaneous fat layer (hypoechoic, coarse texture)
  - Muscle / connective tissue with fascial bright lines
  - Large anechoic carotid artery lumen (round, dark) with bright walls
  - Optional adjacent jugular vein (oval, anechoic)
  - Posterior acoustic enhancement directly below the artery
  - Strong depth attenuation → naturally dark bottom
  - Frame-to-frame variation simulates slight hand-tremor / breathing motion

Install
-------
    pip install pymust matplotlib numpy scipy

Usage
-----
    python generate_ultrasound_bmode_video.py
    python generate_ultrasound_bmode_video.py --n_frames 20 --fps 8
    python generate_ultrasound_bmode_video.py --help
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from scipy.ndimage import gaussian_filter, gaussian_filter1d

try:
    import pymust
    import pymust.utils
except ImportError:
    sys.exit("ERROR: pymust not installed.  pip install pymust")


# ─────────────────────────────────────────────────────────────────────────────
# Phantom building blocks
# ─────────────────────────────────────────────────────────────────────────────

def _rayleigh_tissue(rows: int, cols: int,
                     rng: np.random.Generator,
                     base: float = 0.15,
                     low_sigma: float = 7.0) -> np.ndarray:
    """Rayleigh-distributed speckle with low-frequency amplitude modulation."""
    lo = gaussian_filter(rng.standard_normal((rows, cols)),
                         sigma=low_sigma, mode="nearest")
    lo = (lo - lo.min()) / (lo.max() - lo.min() + 1e-12)
    hi = rng.rayleigh(scale=1.0, size=(rows, cols))
    return base * (0.5 + 0.5 * lo) * hi


def _blend_patch(phantom: np.ndarray, patch: np.ndarray,
                 r0: int, r1: int, blend: int = 4) -> None:
    """Write `patch` into phantom[r0:r1] with a smooth row-blend at edges."""
    h = r1 - r0
    ph = patch[:h]
    for i in range(min(blend, h // 2)):
        a = i / blend
        phantom[r0 + i]     = (1 - a) * phantom[r0 + i]     + a * ph[i]
        phantom[r1 - 1 - i] = (1 - a) * phantom[r1 - 1 - i] + a * ph[h - 1 - i]
    phantom[r0 + blend: r1 - blend] = ph[blend: h - blend]


def _add_layer(phantom: np.ndarray, rng: np.random.Generator,
               r0_frac: float, r1_frac: float,
               base: float, sigma: float) -> None:
    PZ, PX = phantom.shape
    r0, r1 = int(r0_frac * PZ), int(r1_frac * PZ)
    if r1 <= r0:
        return
    patch = _rayleigh_tissue(r1 - r0, PX, rng, base, sigma)
    _blend_patch(phantom, patch, r0, r1)


def _add_interface(phantom: np.ndarray,
                   z_frac: float, amplitude: float = 2.5,
                   thick: int = 2) -> None:
    """Bright specular reflector (fascia / tissue boundary)."""
    PZ = phantom.shape[0]
    row = int(z_frac * PZ)
    for t in range(-thick, thick + 1):
        r = np.clip(row + t, 0, PZ - 1)
        w = np.exp(-0.5 * (t / max(thick * 0.5, 0.5)) ** 2)
        phantom[r] = np.maximum(phantom[r], amplitude * w)


def _add_ellipse(phantom: np.ndarray,
                 cx_frac: float, cz_frac: float,
                 rx_frac: float, rz_frac: float,
                 fill: float,
                 wall: float = 0.0,
                 wall_t_frac: float = 0.006,
                 rng: np.random.Generator = None) -> None:
    """Paint an elliptical inclusion (anechoic or hyperechoic)."""
    PZ, PX = phantom.shape
    y, x   = np.ogrid[:PZ, :PX]
    cx, cz = cx_frac * PX, cz_frac * PZ
    rx, rz = rx_frac * PX, rz_frac * PZ
    d2  = ((x - cx) / rx) ** 2 + ((y - cz) / rz) ** 2
    interior = d2 <= 1.0

    if fill == 0.0:
        phantom[interior] = 0.0
    else:
        if rng is not None:
            phantom[interior] = fill * rng.rayleigh(0.5,
                                                     size=phantom[interior].shape)
        else:
            phantom[interior] = fill

    if wall > 0:
        rx2, rz2 = rx + wall_t_frac * PX, rz + wall_t_frac * PZ
        d2_out   = ((x - cx) / rx2) ** 2 + ((y - cz) / rz2) ** 2
        wall_mask = (d2 > 1.0) & (d2_out <= 1.0)
        phantom[wall_mask] = np.maximum(phantom[wall_mask], wall)


def _add_posterior_enhancement(phantom: np.ndarray,
                                cx_frac: float, cz_frac: float,
                                rx_frac: float, rz_frac: float,
                                gain: float = 2.5) -> None:
    """
    Bright zone directly below a vessel (posterior acoustic enhancement).
    Vessels let sound pass through, so tissue below appears brighter.
    """
    PZ, PX = phantom.shape
    cx, cz = cx_frac * PX, cz_frac * PZ
    rx, rz = rx_frac * PX, rz_frac * PZ
    bottom_of_vessel = int(cz + rz)

    for row in range(bottom_of_vessel, min(PZ, bottom_of_vessel + int(rz * 2.5))):
        depth = row - bottom_of_vessel
        fade  = np.exp(-depth / (rz * 1.5))
        half_w = int(rx * (1.0 - 0.2 * depth / (rz * 2.5 + 1e-9)))
        col_l = max(0, int(cx - half_w))
        col_r = min(PX, int(cx + half_w))
        phantom[row, col_l:col_r] *= (1.0 + (gain - 1.0) * fade)


def _apply_depth_attenuation(phantom: np.ndarray,
                              fc_hz: float,
                              depth_m: float,
                              atten_db_m_mhz: float = 60.0) -> np.ndarray:
    """
    Depth-dependent one-way attenuation (exponential roll-off).
    Use a higher coefficient than typical (60 vs 50) to push the bottom dark,
    matching the appearance of the reference carotid image.
    """
    PZ = phantom.shape[0]
    fc_mhz  = fc_hz / 1e6
    depths  = np.linspace(0.0, depth_m, PZ)
    atten   = 10.0 ** (-atten_db_m_mhz * fc_mhz * depths / 20.0)
    return phantom * atten[:, np.newaxis]


# ─────────────────────────────────────────────────────────────────────────────
# High-level carotid phantom factory
# ─────────────────────────────────────────────────────────────────────────────

def make_carotid_phantom(rng: np.random.Generator,
                          fc_hz: float,
                          depth_m: float,
                          pz: int = 256,
                          px: int = 384,
                          jitter_px: int = 0) -> np.ndarray:
    """
    Build a 2-D reflectivity map resembling a transverse carotid artery scan.

    Anatomy (top → bottom):
      0–3 %   : near-field / skin (bright band)
      3–18 %  : subcutaneous fat (hypoechoic, coarse)
      18–55 % : muscle / connective tissue (moderately echogenic, fibrous)
      55–100% : deep tissue / shadow zone (dim)

    Structures:
      - Carotid artery (anechoic round lumen + bright wall + posterior enhancement)
      - Jugular vein (oval, slightly larger, adjacent, softer walls)
      - Scattered bright reflectors (calcified plaque, fibrous strands)
    """
    phantom = _rayleigh_tissue(pz, px, rng, base=0.12, low_sigma=6.0)

    # ── Layered tissue ──────────────────────────────────────────────────────
    _add_layer(phantom, rng, 0.00, 0.03, base=0.25, sigma=2.0)  # skin / coupling
    _add_layer(phantom, rng, 0.03, 0.18, base=0.03, sigma=10.0) # subcutaneous fat (very dark)
    _add_layer(phantom, rng, 0.18, 0.55, base=0.09, sigma=4.0)  # muscle (moderate)
    _add_layer(phantom, rng, 0.55, 1.00, base=0.04, sigma=7.0)  # deep tissue (dim)

    # ── Interfaces ──────────────────────────────────────────────────────────
    _add_interface(phantom, z_frac=0.03,  amplitude=1.8, thick=2)  # skin bottom
    _add_interface(phantom, z_frac=0.18,  amplitude=1.2, thick=1)  # fat-muscle
    _add_interface(phantom, z_frac=0.55,  amplitude=0.9, thick=1)  # muscle-deep
    # Extra diagonal-ish bright streak in upper region (connective tissue band)
    streak_row = int(0.30 * pz)
    streak_amp = rng.uniform(0.8, 1.4)
    phantom[streak_row: streak_row + 2, px // 3: px] = np.maximum(
        phantom[streak_row: streak_row + 2, px // 3: px], streak_amp
    )

    # ── Carotid artery ──────────────────────────────────────────────────────
    # Positioned in the left-centre, mid-depth region (matches reference image)
    ca_cx  = 0.28 + rng.uniform(-0.03, 0.03) + jitter_px / px
    ca_cz  = 0.42 + rng.uniform(-0.03, 0.03)
    ca_rx  = 0.10 + rng.uniform(-0.01, 0.01)   # slightly variable radius
    ca_rz  = ca_rx * rng.uniform(0.85, 1.05)    # nearly circular

    _add_ellipse(phantom, ca_cx, ca_cz, ca_rx, ca_rz,
                 fill=0.0, wall=1.4, wall_t_frac=0.007, rng=rng)
    _add_posterior_enhancement(phantom, ca_cx, ca_cz, ca_rx, ca_rz, gain=2.2)

    # ── Jugular vein (adjacent, slightly larger oval, softer walls) ─────────
    jv_cx = ca_cx + ca_rx * 2.2 + rng.uniform(-0.01, 0.02)
    jv_cz = ca_cz + rng.uniform(-0.05, 0.05)
    jv_rx = ca_rx * rng.uniform(1.1, 1.5)   # slightly larger than carotid
    jv_rz = jv_rx * rng.uniform(0.55, 0.75) # more oval (flattened vertically)

    _add_ellipse(phantom, jv_cx, jv_cz, jv_rx, jv_rz,
                 fill=0.0, wall=1.1, wall_t_frac=0.005, rng=rng)
    _add_posterior_enhancement(phantom, jv_cx, jv_cz, jv_rx, jv_rz, gain=1.8)

    # ── Small hyperechoic reflectors (plaque fragments / fibrous strands) ───
    n_bright = rng.integers(2, 6)
    for _ in range(n_bright):
        bx = rng.uniform(0.05, 0.95)
        bz = rng.uniform(0.20, 0.50)
        br = rng.uniform(0.006, 0.015)
        _add_ellipse(phantom, bx, bz, br, br * rng.uniform(0.5, 1.5),
                     fill=rng.uniform(0.8, 1.8))

    # ── Depth attenuation (aggressive: bottom goes dark) ────────────────────
    phantom = _apply_depth_attenuation(phantom, fc_hz, depth_m,
                                        atten_db_m_mhz=65.0)

    # ── Final polish ────────────────────────────────────────────────────────
    phantom = gaussian_filter(phantom, sigma=0.7, mode="nearest")
    phantom = np.maximum(phantom, 0.0).astype(np.float32)
    return phantom


# ─────────────────────────────────────────────────────────────────────────────
# Post-processing
# ─────────────────────────────────────────────────────────────────────────────

def log_compress_normalize(env: np.ndarray,
                            dynamic_range_db: float = 65.0,
                            percentile: float = 99.5) -> np.ndarray:
    scale = np.percentile(env, percentile)
    if scale <= 0:
        scale = env.max() + 1e-12
    env  = env / (scale + 1e-12)
    env  = np.maximum(env, 1e-12)
    db   = 20.0 * np.log10(env)
    db   = np.clip(db, -dynamic_range_db, 0.0)
    return ((db + dynamic_range_db) / dynamic_range_db).astype(np.float32)


def lateral_flatten(image: np.ndarray, smooth_sigma: int = 30) -> np.ndarray:
    """Remove lateral vignette from plane-wave illumination."""
    col_mean = np.mean(image, axis=0)
    col_sm   = gaussian_filter1d(col_mean, sigma=smooth_sigma, mode="nearest")
    col_sm   = np.maximum(col_sm, 1e-8)
    scale    = col_sm / (np.median(col_sm) + 1e-8)
    return image / scale[np.newaxis, :]


def depth_psf_blur(image: np.ndarray,
                   min_sigma: float = 0.2,
                   max_sigma: float = 1.5) -> np.ndarray:
    """Lateral PSF broadening with depth."""
    nz, nx = image.shape
    out    = np.empty_like(image)
    for r in range(nz):
        t = r / (nz - 1)
        out[r] = gaussian_filter1d(image[r], sigma=min_sigma + t * (max_sigma - min_sigma),
                                    mode="nearest")
    return out


def apply_near_field_artifact(image: np.ndarray,
                               bright_rows: int = 6,
                               fade_rows: int = 12) -> np.ndarray:
    """
    Simulate the bright reverberation band at the very top of the image
    (transducer / coupling-gel interface).
    """
    out = image.copy()
    # Very top rows: saturate to white
    out[:bright_rows, :] = np.maximum(out[:bright_rows, :], 0.85)
    # Blend downward
    for i in range(fade_rows):
        alpha = 1.0 - i / fade_rows
        row   = bright_rows + i
        if row < out.shape[0]:
            out[row] = np.maximum(out[row], 0.85 * alpha * 0.5)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Core simulation
# ─────────────────────────────────────────────────────────────────────────────

def make_vessel_mask(phantom_img: np.ndarray,
                     out_shape: tuple,
                     dark_threshold: float = 0.002) -> np.ndarray:
    """
    Build a soft darkness mask from the phantom: pixels where phantom ≈ 0
    (vessel lumens) get a suppression weight near 0; tissue gets weight 1.
    Resize to the beamformed image grid shape.
    """
    from scipy.ndimage import zoom
    pz, px = phantom_img.shape
    tz, tx = out_shape
    # Binary vessel map: True where phantom is anechoic
    dark = (phantom_img < dark_threshold).astype(np.float32)
    # Dilate slightly so edges blend
    dark = gaussian_filter(dark, sigma=2.0)
    # Rescale to beamforming grid
    zoom_z = tz / pz
    zoom_x = tx / px
    mask = zoom(dark, (zoom_z, zoom_x), order=1)
    mask = np.clip(mask, 0, 1)
    # Invert: 1 = tissue (keep), 0 = vessel (suppress)
    return 1.0 - mask


def simulate_bmode_frame(param,
                          phantom_img: np.ndarray,
                          xi: np.ndarray, zi: np.ndarray,
                          txdel: np.ndarray,
                          depth_m: float,
                          dynamic_range_db: float = 55.0,
                          n_angles: int = 7,
                          angle_range_deg: float = 16.0) -> np.ndarray:
    """
    Multi-angle plane-wave compounding B-mode pipeline.

    Key improvements over single plane-wave approach, drawn from the DW
    echocardiography notebook:

      1. Cosine TX apodization  -> reduces side-lobes / grating artefacts
      2. N_ANGLES tilted plane waves -> more uniform k-space coverage
      3. Beamform each angle independently with DAS
      4. pymust.tgc() on each beamformed IQ  -> natural depth equalisation
      5. Coherent compounding (sum IQ before envelope) -> speckle reduction,
         sharper vessel walls, better contrast resolution
      6. pymust.bmode() for log-compression -> consistent with pymust defaults
    """
    # Cosine TX apodization (from notebook: reduces sidelobes)
    param.TXapodization = np.cos(
        np.linspace(-1, 1, param.Nelements) * np.pi / 2
    )

    # Scatter map shared across all angles this frame
    x_s, y_s, z_s, RC = pymust.genscat(
        [np.nan, depth_m],
        param.c / param.fc,
        phantom_img
    )
    RC = RC * np.random.rayleigh(scale=0.6, size=RC.shape)

    # Multi-angle transmit delays
    tilt_angles = np.deg2rad(
        np.linspace(-angle_range_deg / 2, angle_range_deg / 2, n_angles)
    )

    # Accumulate coherent compound IQ
    compound_IQ = np.zeros(xi.shape, dtype=np.complex64)

    for tilt in tilt_angles:
        td       = pymust.txdelay(param, float(tilt))
        RF, _    = pymust.simus(x_s, y_s, z_s, RC, td, param)
        IQ       = pymust.rf2iq(RF, param.fs, param.fc)
        M        = pymust.dasmtx(IQ, xi, zi, td, param)
        bIQ_ang  = pymust.utils.applyDasMTX(M, IQ, xi.shape)

        # TGC on beamformed IQ (from notebook: equalises depth brightness)
        bIQ_ang, _ = pymust.tgc(bIQ_ang)

        compound_IQ += bIQ_ang

    # Enforce anechoic vessel regions from the phantom reflectivity map
    vessel_mask = make_vessel_mask(phantom_img, compound_IQ.shape,
                                   dark_threshold=0.002)
    compound_IQ = compound_IQ * vessel_mask

    # Log-compress with pymust.bmode (from notebook: consistent API)
    norm = pymust.bmode(compound_IQ, dynamic_range_db)

    # Depth-dependent lateral PSF broadening (real scanner behaviour)
    norm = depth_psf_blur(norm, min_sigma=0.2, max_sigma=1.2)

    # Near-field reverberation band at probe face
    norm = apply_near_field_artifact(norm, bright_rows=4, fade_rows=8)

    return norm.astype(np.float32)

# ─────────────────────────────────────────────────────────────────────────────
# I/O
# ─────────────────────────────────────────────────────────────────────────────

def save_frame_png(norm: np.ndarray, path: str, frame_idx: int,
                   extent_cm: tuple, dynamic_range_db: float) -> None:
    x_min, x_max, z_min, z_max = extent_cm
    fig, ax = plt.subplots(figsize=(6, 4), facecolor="black")
    ax.imshow(norm, cmap="gray", vmin=0, vmax=1, origin="upper",
              extent=[x_min, x_max, z_max, z_min], aspect="equal")
    ax.set_xlabel("Lateral (cm)", color="white", fontsize=8)
    ax.set_ylabel("Depth (cm)",   color="white", fontsize=8)
    ax.set_title(f"Carotid B-mode  |  frame {frame_idx}  |  DR={dynamic_range_db:.0f} dB",
                 color="white", fontsize=7)
    ax.tick_params(colors="white", labelsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight", facecolor="black")
    plt.close(fig)


def frames_to_mp4(frames: list, output_path: str, fps: int,
                  extent_cm: tuple, dynamic_range_db: float) -> None:
    x_min, x_max, z_min, z_max = extent_cm
    fig, ax = plt.subplots(figsize=(7, 5), facecolor="black")
    ax.set_facecolor("black")
    im  = ax.imshow(frames[0], cmap="gray", vmin=0, vmax=1, origin="upper",
                    extent=[x_min, x_max, z_max, z_min], aspect="equal")
    ax.set_xlabel("Lateral (cm)", color="white")
    ax.set_ylabel("Depth (cm)",   color="white")
    ax.tick_params(colors="white")
    for sp in ax.spines.values():
        sp.set_edgecolor("white")
    ttl = ax.set_title(
        f"Carotid artery  |  DR={dynamic_range_db:.0f} dB  |  Frame 1/{len(frames)}",
        color="white", fontsize=9
    )
    fig.tight_layout()

    def update(i):
        im.set_data(frames[i])
        ttl.set_text(
            f"Carotid artery  |  DR={dynamic_range_db:.0f} dB  |  Frame {i+1}/{len(frames)}"
        )
        return im, ttl

    ani = animation.FuncAnimation(fig, update, frames=len(frames),
                                   interval=1000 / fps, blit=True)
    writer = (animation.PillowWriter(fps=fps) if str(output_path).endswith(".gif")
              else animation.FFMpegWriter(fps=fps, bitrate=2000))
    ani.save(str(output_path), writer=writer, dpi=130,
             savefig_kwargs={"facecolor": "black"})
    plt.close(fig)
    print(f"  -> Video: {Path(output_path).resolve()}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Synthetic carotid-artery B-mode ultrasound video (L11-5V).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--n_frames",      type=int,   default=10,
                   help="Number of frames to generate.")
    p.add_argument("--fps",           type=int,   default=5,
                   help="Frames per second in output video.")
    p.add_argument("--depth_cm",      type=float, default=4.5,
                   help="Max imaging depth (cm).")
    p.add_argument("--dynamic_range", type=float, default=55.0,
                   help="Log-compression dynamic range (dB).")
    p.add_argument("--nx",            type=int,   default=256,
                   help="Lateral image pixels (beamforming grid).")
    p.add_argument("--nz",            type=int,   default=192,
                   help="Axial image pixels (beamforming grid).")
    p.add_argument("--pz",            type=int,   default=256,
                   help="Phantom map axial resolution.")
    p.add_argument("--px",            type=int,   default=384,
                   help="Phantom map lateral resolution.")
    p.add_argument("--motion",        action="store_true",
                   help="Add frame-to-frame breathing/tremor motion.")
    p.add_argument("--output",        type=str,   default="carotid_bmode.mp4")
    p.add_argument("--seed",          type=int,   default=42)
    p.add_argument("--n_angles",      type=int,   default=7,
                   help="Number of plane-wave angles to compound.")
    p.add_argument("--angle_range",   type=float, default=16.0,
                   help="Total steering angle range in degrees for compounding.")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    rng  = np.random.default_rng(args.seed)
    np.random.seed(args.seed)

    # ── Transducer ──────────────────────────────────────────────────────────
    print("Loading L11-5V ...")
    param    = pymust.getparam("L11-5v")
    param.fs = 4 * param.fc
    param.c  = 1540.0
    print(f"  fc={param.fc/1e6:.2f} MHz  pitch={param.pitch*1e3:.3f} mm  "
          f"fs={param.fs/1e6:.2f} MHz  N={param.Nelements}")

    # txdel computed per-angle inside simulate_bmode_frame (compounding)

    # ── Image grid  (landscape: wider than tall) ────────────────────────────
    depth_m = args.depth_cm * 1e-2
    # Cover full transducer aperture laterally (128 elements × 0.3 mm pitch)
    x_range = np.linspace(-1.9e-2, 1.9e-2, args.nx)
    z_range = np.linspace(0.3e-2,  depth_m, args.nz)
    xi, zi  = np.meshgrid(x_range, z_range)
    extent_cm = (x_range.min()*100, x_range.max()*100,
                 z_range.min()*100, z_range.max()*100)

    # ── Output directory ────────────────────────────────────────────────────
    out_dir = Path(args.output).resolve().parent / "output_frames"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"  PNGs -> {out_dir}\n")

    # ── Pre-build base phantom (for motion mode) ────────────────────────────
    base_phantom = make_carotid_phantom(rng, param.fc, depth_m,
                                         pz=args.pz, px=args.px)

    frames  = []
    t_start = time.time()
    print(f"Simulating {args.n_frames} frame(s)  "
          f"[{args.nx}x{args.nz} grid, phantom {args.px}x{args.pz}] ...\n")

    for idx in range(args.n_frames):
        t0 = time.time()

        if args.motion:
            # Slight lateral jitter per frame (breathing / hand tremor)
            jitter = int(rng.integers(-3, 4))
            phantom_img = make_carotid_phantom(rng, param.fc, depth_m,
                                                pz=args.pz, px=args.px,
                                                jitter_px=jitter)
        else:
            # Re-randomise speckle each frame (new tissue realisation)
            phantom_img = make_carotid_phantom(rng, param.fc, depth_m,
                                                pz=args.pz, px=args.px)

        norm = simulate_bmode_frame(
            param, phantom_img, xi, zi, None,
            depth_m=depth_m,
            dynamic_range_db=args.dynamic_range,
            n_angles=args.n_angles,
            angle_range_deg=args.angle_range,
        )
        frames.append(norm)

        dt = time.time() - t0
        print(f"  Frame {idx+1:>3}/{args.n_frames} | "
              f"range=[{norm.min():.3f}, {norm.max():.3f}] | {dt:.1f}s")

        png_path = out_dir / f"frame_{idx:04d}.png"
        save_frame_png(norm, str(png_path), idx + 1,
                       extent_cm, args.dynamic_range)
        print(f"             -> {png_path}")

    total = time.time() - t_start
    print(f"\nDone in {total:.1f}s  ({total/args.n_frames:.1f}s/frame)\n")

    print(f"Assembling video -> {args.output} ...")
    frames_to_mp4(frames, args.output, args.fps, extent_cm, args.dynamic_range)

    for fi, label in [(0, "first"), (-1, "last")]:
        pp = out_dir / f"preview_{label}.png"
        save_frame_png(frames[fi], str(pp),
                       fi + 1 if fi >= 0 else args.n_frames,
                       extent_cm, args.dynamic_range)
        print(f"  -> Preview: {pp.resolve()}")

    print(f"\n  PNGs  : {out_dir.resolve()}")
    print(f"  Video : {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()