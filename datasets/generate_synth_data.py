"""
Generate synthetic ultrasound windows and videos with carotid-like anatomy.

This file produces:
- `input_windows`: temporally coherent bad frames (TGC/gain errors + artifacts)
- `label_windows`: center-frame good target with physically plausible brightness
- `input_videos`: degraded paired MP4 clips
- `label_videos`: clean paired MP4 clips

It keeps the filename contract used by `datasets/video_pairs.py` for window mode.
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

try:
    import pymust
    import pymust.utils
except ImportError:
    pymust = None

from scipy.ndimage import gaussian_filter, gaussian_filter1d, shift as ndshift, zoom
from tqdm import tqdm

# Historical misspelling kept for compatibility with existing code paths.
HEIGTH = 576
WIDTH = 768

# -----------------------------------------------------------------------------
# Generic helpers
# -----------------------------------------------------------------------------


def _require_pymust():
    if pymust is None:
        raise ImportError(
            "pymust is required for synthetic ultrasound generation. Install it with "
            "`pip install pymust`."
        )


def _to_uint8_image(image, target_shape=None):
    arr = np.clip(np.asarray(image, dtype=np.float32), 0.0, 1.0)
    if target_shape is not None and arr.shape != tuple(target_shape):
        arr = _resize_to_shape(arr, target_shape)
    return np.rint(arr * 255.0).astype(np.uint8)


def _save_png(norm, filepath, nx, nz):
    gray = _to_uint8_image(norm, target_shape=(int(nz), int(nx)))
    try:
        import imageio.v2 as imageio
        imageio.imwrite(filepath, gray)
    except ImportError:
        from matplotlib.image import imsave
        imsave(filepath, gray, cmap="gray", vmin=0, vmax=255)


def _save_debug_phantom(phantom, filepath):
    pz, px = phantom.shape
    p = np.maximum(phantom.astype(np.float32), 0.0)
    s = np.percentile(p, 99.5)
    if s <= 0:
        s = np.max(p) + 1e-12
    norm = np.clip(p / (s + 1e-12), 0.0, 1.0)
    _save_png(norm, filepath, px, pz)


def _log_compress_and_normalize(
    env,
    dynamic_range_db=60.0,
    global_gain=1.0,
    percentile_scale=99.5,
):
    scale_val = np.percentile(env, percentile_scale)
    if scale_val <= 0:
        scale_val = np.max(env) + 1e-12
    env = np.maximum(env * global_gain / (scale_val + 1e-12), 1e-12)
    img_db = 20.0 * np.log10(env)
    img_db = np.clip(img_db, -dynamic_range_db, 0.0)
    return (img_db + dynamic_range_db) / dynamic_range_db


def _lateral_flatten(image, eps=1e-8, smooth_sigma_cols=24):
    col_mean = np.mean(image, axis=0)
    col_mean_sm = gaussian_filter1d(col_mean, sigma=smooth_sigma_cols, mode="nearest")
    col_mean_sm = np.maximum(col_mean_sm, eps)
    scale = col_mean_sm / np.median(col_mean_sm)
    return image / scale[np.newaxis, :]


def _depth_dependent_lateral_blur(
    image,
    zi,
    min_sigma_px=0.0,
    max_sigma_px=0.8,
    smooth_sigma=18,
    no_blur_top_px=72,
):
    nz, _ = image.shape
    depth_row = zi[:, 0]
    zmin, zmax = depth_row.min(), depth_row.max()
    t = (depth_row - zmin) / max(1e-12, (zmax - zmin))
    sigma_row = min_sigma_px + t * (max_sigma_px - min_sigma_px)
    sigma_row = gaussian_filter1d(sigma_row, sigma=smooth_sigma, mode="nearest")

    out = image.copy()
    for r in range(no_blur_top_px, nz):
        s = max(0.01, float(sigma_row[r]))
        out[r, :] = gaussian_filter1d(image[r, :], sigma=s, mode="nearest", truncate=2.0)
    return out


def _apply_near_field_reverb(env, strength=0.18, bright_rows=6, fade_rows=12):
    out = env.copy()
    out[:bright_rows, :] *= (1.0 + 1.4 * strength)
    for i in range(fade_rows):
        row = bright_rows + i
        if row >= out.shape[0]:
            break
        alpha = 1.0 - i / max(fade_rows, 1)
        out[row, :] *= (1.0 + strength * alpha)
    return out


def _resize_to_shape(img, target_shape):
    """Resize 2-D array to target_shape using linear interpolation."""
    tz, tx = target_shape
    if img.shape == target_shape:
        return img.astype(np.float32)

    sz = tz / max(img.shape[0], 1)
    sx = tx / max(img.shape[1], 1)
    out = zoom(img, (sz, sx), order=1)

    # Guard against off-by-one shape differences from interpolation.
    if out.shape[0] < tz:
        pad = tz - out.shape[0]
        out = np.pad(out, ((0, pad), (0, 0)), mode="edge")
    if out.shape[1] < tx:
        pad = tx - out.shape[1]
        out = np.pad(out, ((0, 0), (0, pad)), mode="edge")
    return out[:tz, :tx].astype(np.float32)


def _structure_maps_from_phantom(phantom_img, out_shape):
    """
    Build soft dark/bright structure maps from phantom reflectivity so
    inclusions and vessel lumens remain visible after beamforming.
    """
    p = np.asarray(phantom_img, dtype=np.float32)
    q_dark = np.percentile(p, 8.0)
    q_bright = np.percentile(p, 97.5)

    dark = (p <= q_dark).astype(np.float32)
    bright = (p >= q_bright).astype(np.float32)

    dark = gaussian_filter(dark, sigma=2.0, mode="nearest")
    bright = gaussian_filter(bright, sigma=1.3, mode="nearest")

    dark = _resize_to_shape(dark, out_shape)
    bright = _resize_to_shape(bright, out_shape)

    dark = dark / (dark.max() + 1e-8)
    bright = bright / (bright.max() + 1e-8)
    return np.clip(dark, 0.0, 1.0), np.clip(bright, 0.0, 1.0)


def _sample_tgc_profile_db(
    nz,
    rng,
    num_knots=9,
    max_abs_db=14.0,
    smooth_sigma=8.0,
):
    knot_pos = np.linspace(0, nz - 1, num_knots)
    knot_db = rng.uniform(-max_abs_db, max_abs_db, size=num_knots)
    knot_db[0] *= 0.4
    knot_db[-1] *= 1.0
    profile = np.interp(np.arange(nz), knot_pos, knot_db)
    profile += rng.uniform(-7.0, 7.0) * np.linspace(0.0, 1.0, nz)
    return gaussian_filter1d(profile, sigma=smooth_sigma, mode="nearest").astype(np.float32)


def _resolve_num_workers(num_workers):
    if num_workers is None:
        cpu = os.cpu_count() or 1
        return max(1, cpu - 1)
    return max(1, int(num_workers))


def _make_seed(base_seed, *parts):
    if base_seed is None:
        return None
    s = int(base_seed) & 0x7FFFFFFF
    for p in parts:
        s = (s * 1103515245 + 12345 + int(p) * 2654435761) & 0x7FFFFFFF
    return s


# -----------------------------------------------------------------------------
# Phantom generation (carotid short-axis anatomy)
# -----------------------------------------------------------------------------

def _rayleigh_texture(shape, rng, base=0.12, low_sigma=6.0):
    lo = gaussian_filter(rng.standard_normal(shape), sigma=low_sigma, mode="nearest")
    lo = (lo - lo.min()) / (lo.max() - lo.min() + 1e-12)
    hi = rng.rayleigh(scale=1.0, size=shape)
    return base * (0.45 + 0.55 * lo) * hi


def _add_layer(phantom, rng, z0_frac, z1_frac, base=0.1, sigma=5.0):
    pz, px = phantom.shape
    r0 = int(np.clip(z0_frac * pz, 0, pz - 1))
    r1 = int(np.clip(z1_frac * pz, 1, pz))
    if r1 <= r0:
        return
    patch = _rayleigh_texture((r1 - r0, px), rng, base=base, low_sigma=sigma)
    phantom[r0:r1, :] = 0.35 * phantom[r0:r1, :] + 0.65 * patch


def _add_interface(phantom, z_frac, amplitude=1.6, thick=2):
    pz = phantom.shape[0]
    row = int(np.clip(z_frac * pz, 0, pz - 1))
    for t in range(-thick, thick + 1):
        r = np.clip(row + t, 0, pz - 1)
        w = np.exp(-0.5 * (t / max(thick * 0.5, 0.5)) ** 2)
        phantom[r, :] = np.maximum(phantom[r, :], amplitude * w)


def _draw_elliptic_vessel(
    phantom,
    cx,
    cz,
    rx,
    rz,
    lumen_floor=0.02,
    wall_gain=1.45,
    wall_t_px=3.0,
):
    pz, px = phantom.shape
    yy, xx = np.ogrid[:pz, :px]
    rx = max(float(rx), 1.0)
    rz = max(float(rz), 1.0)

    d2_inner = ((xx - cx) / rx) ** 2 + ((yy - cz) / rz) ** 2
    d2_outer = ((xx - cx) / (rx + wall_t_px)) ** 2 + ((yy - cz) / (rz + wall_t_px)) ** 2

    lumen = d2_inner <= 1.0
    wall = (d2_inner > 1.0) & (d2_outer <= 1.0)

    dark_val = lumen_floor * np.percentile(phantom, 30)
    wall_val = wall_gain * np.percentile(phantom, 90)
    phantom[lumen] = np.minimum(phantom[lumen], dark_val)
    phantom[wall] = np.maximum(phantom[wall], wall_val)


def _add_posterior_enhancement(phantom, cx, cz, rx, rz, gain=1.9):
    pz, px = phantom.shape
    bottom = int(cz + rz)
    for row in range(bottom, min(pz, bottom + int(2.5 * rz))):
        depth = row - bottom
        fade = np.exp(-depth / max(1.4 * rz, 1.0))
        half_w = int(rx * (1.0 - 0.20 * depth / max(2.5 * rz, 1.0)))
        c0 = max(0, int(cx - half_w))
        c1 = min(px, int(cx + half_w))
        if c1 > c0:
            phantom[row, c0:c1] *= (1.0 + (gain - 1.0) * fade)


def _add_hyperechoic_spot(phantom, cx, cz, rx, rz, value=1.5):
    pz, px = phantom.shape
    yy, xx = np.ogrid[:pz, :px]
    d2 = ((xx - cx) / max(rx, 1.0)) ** 2 + ((yy - cz) / max(rz, 1.0)) ** 2
    mask = d2 <= 1.0
    phantom[mask] = np.maximum(phantom[mask], value * np.percentile(phantom, 90))


def _add_hypoechoic_inclusion(
    phantom,
    cx,
    cz,
    rx,
    rz,
    dark_scale=0.35,
    rim_gain=1.12,
    rim_t_px=1.8,
):
    pz, px = phantom.shape
    yy, xx = np.ogrid[:pz, :px]
    rx = max(float(rx), 1.0)
    rz = max(float(rz), 1.0)
    d2_in = ((xx - cx) / rx) ** 2 + ((yy - cz) / rz) ** 2
    d2_out = ((xx - cx) / (rx + rim_t_px)) ** 2 + ((yy - cz) / (rz + rim_t_px)) ** 2

    inside = d2_in <= 1.0
    rim = (d2_in > 1.0) & (d2_out <= 1.0)

    dark_val = dark_scale * np.percentile(phantom, 45)
    phantom[inside] = np.minimum(phantom[inside], dark_val)
    phantom[rim] = np.maximum(phantom[rim], rim_gain * np.percentile(phantom, 80))


def _add_acoustic_shadow(
    phantom,
    cx,
    start_z,
    base_half_width,
    depth_px=90,
    shadow_strength=0.60,
):
    pz, px = phantom.shape
    z0 = int(np.clip(start_z, 0, pz - 1))
    for row in range(z0, min(pz, z0 + int(depth_px))):
        t = (row - z0) / max(depth_px - 1, 1)
        half_w = int(base_half_width * (1.0 + 0.45 * t))
        c0 = max(0, int(cx - half_w))
        c1 = min(px, int(cx + half_w))
        if c1 <= c0:
            continue
        factor = 1.0 - shadow_strength * (0.9 - 0.35 * t)
        phantom[row, c0:c1] *= max(factor, 0.12)


def _apply_depth_attenuation(phantom, fc_hz, depth_m, atten_db_m_mhz=62.0):
    pz = phantom.shape[0]
    fc_mhz = fc_hz / 1e6
    depths = np.linspace(0.0, depth_m, pz)
    atten = 10.0 ** (-atten_db_m_mhz * fc_mhz * depths / 20.0)
    return phantom * atten[:, np.newaxis]


def _make_scene_template(rng, psize=(288, 384)):
    pz, px = psize
    base = _rayleigh_texture((pz, px), rng, base=0.13, low_sigma=6.5)

    _add_layer(base, rng, 0.00, 0.04, base=0.28, sigma=2.2)  # skin / gel
    _add_layer(base, rng, 0.04, 0.18, base=0.04, sigma=10.0) # subcutaneous fat
    _add_layer(base, rng, 0.18, 0.58, base=0.10, sigma=4.0)  # muscle
    _add_layer(base, rng, 0.58, 1.00, base=0.05, sigma=7.0)  # deep tissue

    _add_interface(base, 0.04, amplitude=1.7, thick=2)
    _add_interface(base, 0.18, amplitude=1.2, thick=1)
    _add_interface(base, 0.58, amplitude=0.9, thick=1)

    # Random fibrous streaks.
    n_streaks = int(rng.integers(2, 5))
    for _ in range(n_streaks):
        r = int(rng.integers(int(0.22 * pz), int(0.55 * pz)))
        c0 = int(rng.integers(0, int(0.7 * px)))
        c1 = int(rng.integers(c0 + 12, min(px, c0 + int(0.4 * px))))
        v = float(rng.uniform(0.9, 1.4))
        base[r : min(r + 2, pz), c0:c1] = np.maximum(base[r : min(r + 2, pz), c0:c1], v)

    # Carotid geometry (short-axis circular lumen).
    carotid = {
        "cx_frac": float(0.48 + rng.uniform(-0.07, 0.07)),
        "cz_frac": float(0.43 + rng.uniform(-0.05, 0.05)),
        "r_frac": float(0.075 + rng.uniform(-0.012, 0.014)),
        "ecc": float(1.0 + rng.uniform(-0.06, 0.06)),
        "pulse_amp": float(rng.uniform(0.06, 0.11)),
        "wall_gain": float(rng.uniform(1.35, 1.65)),
        "wall_thickness": float(rng.uniform(2.5, 4.5)),
    }

    # Optional jugular vein near carotid.
    jugular = None
    if rng.random() < 0.85:
        j_rx = carotid["r_frac"] * rng.uniform(1.15, 1.55)
        jugular = {
            "cx_frac": float(carotid["cx_frac"] + carotid["r_frac"] * 2.2 + rng.uniform(-0.02, 0.03)),
            "cz_frac": float(carotid["cz_frac"] + rng.uniform(-0.05, 0.05)),
            "rx_frac": float(j_rx),
            "rz_frac": float(j_rx * rng.uniform(0.55, 0.75)),
            "wall_gain": float(rng.uniform(1.10, 1.35)),
            "wall_thickness": float(rng.uniform(2.0, 3.6)),
            "pulse_amp": float(rng.uniform(0.08, 0.15)),
        }

    # Bright spots around carotid wall (small plaque-like reflectors).
    plaques = []
    n_plaque = int(rng.integers(1, 4))
    for _ in range(n_plaque):
        angle = float(rng.uniform(0.0, 2.0 * np.pi))
        rr = float(rng.uniform(1.05, 1.25))
        plaques.append({
            "angle": angle,
            "rr": rr,
            "rx": float(rng.uniform(1.8, 4.5)),
            "rz": float(rng.uniform(1.5, 3.8)),
            "amp": float(rng.uniform(1.2, 1.8)),
        })

    # Additional soft-tissue structures (cysts, nodules, calcified foci).
    structures = []
    n_struct = int(rng.integers(2, 6))
    for _ in range(n_struct):
        kind = str(rng.choice(["hypo", "hyper", "hypo", "hyper", "mixed"]))
        cx_frac = float(rng.uniform(0.12, 0.88))
        cz_frac = float(rng.uniform(0.22, 0.82))
        rx_frac = float(rng.uniform(0.015, 0.045))
        rz_frac = float(rng.uniform(0.013, 0.050))

        # Keep most added structures away from the carotid lumen.
        d_car = np.hypot(
            cx_frac - carotid["cx_frac"],
            (cz_frac - carotid["cz_frac"]) * 1.25,
        )
        if d_car < (carotid["r_frac"] * 1.6):
            continue

        structures.append({
            "kind": kind,
            "cx_frac": cx_frac,
            "cz_frac": cz_frac,
            "rx_frac": rx_frac,
            "rz_frac": rz_frac,
            "dark_scale": float(rng.uniform(0.20, 0.50)),
            "rim_gain": float(rng.uniform(1.05, 1.22)),
            "amp": float(rng.uniform(1.15, 1.85)),
            "shadow": bool(rng.random() < 0.45),
            "enhance": bool(rng.random() < 0.35),
        })

    return {
        "base_tissue": np.maximum(base, 0.0).astype(np.float32),
        "carotid": carotid,
        "jugular": jugular,
        "plaques": plaques,
        "structures": structures,
    }


def _render_frame_phantom(
    template,
    rng,
    frame_phase,
    lateral_shift_px,
    axial_shift_px,
    depth_m,
    fc_hz,
):
    phantom = ndshift(
        template["base_tissue"],
        shift=(axial_shift_px, lateral_shift_px),
        order=1,
        mode="nearest",
        prefilter=False,
    )

    # Small coherent decorrelation for frame-to-frame speckle variation.
    decor = 1.0 + 0.04 * gaussian_filter(
        rng.standard_normal(phantom.shape), sigma=1.0, mode="nearest"
    )
    phantom = np.maximum(phantom * decor, 0.0)

    pz, px = phantom.shape
    car = template["carotid"]
    ca_cx = car["cx_frac"] * px + 0.8 * lateral_shift_px
    ca_cz = car["cz_frac"] * pz + 0.4 * axial_shift_px
    ca_r = car["r_frac"] * px * (1.0 + car["pulse_amp"] * np.sin(frame_phase))
    ca_rz = ca_r * car["ecc"]

    _draw_elliptic_vessel(
        phantom,
        cx=ca_cx,
        cz=ca_cz,
        rx=ca_r,
        rz=ca_rz,
        lumen_floor=0.02,
        wall_gain=car["wall_gain"],
        wall_t_px=car["wall_thickness"],
    )
    _add_posterior_enhancement(phantom, ca_cx, ca_cz, ca_r, ca_rz, gain=2.1)

    for p in template["plaques"]:
        px_spot = ca_cx + p["rr"] * ca_r * np.cos(p["angle"])
        pz_spot = ca_cz + p["rr"] * ca_rz * np.sin(p["angle"])
        _add_hyperechoic_spot(phantom, px_spot, pz_spot, p["rx"], p["rz"], value=p["amp"])

    # Additional soft-tissue structures.
    for s in template.get("structures", []):
        sx = s["cx_frac"] * px + 0.7 * lateral_shift_px
        sz = s["cz_frac"] * pz + 0.45 * axial_shift_px
        rx = s["rx_frac"] * px
        rz = s["rz_frac"] * pz

        if s["kind"] in ("hypo", "mixed"):
            _add_hypoechoic_inclusion(
                phantom,
                sx,
                sz,
                rx,
                rz,
                dark_scale=s["dark_scale"],
                rim_gain=s["rim_gain"],
                rim_t_px=1.6,
            )
            if s["enhance"]:
                _add_posterior_enhancement(phantom, sx, sz, rx, rz, gain=1.45)

        if s["kind"] in ("hyper", "mixed"):
            _add_hyperechoic_spot(phantom, sx, sz, rx * 0.7, rz * 0.7, value=s["amp"])
            if s["shadow"]:
                _add_acoustic_shadow(
                    phantom,
                    sx,
                    start_z=sz + rz,
                    base_half_width=max(2.0, 0.9 * rx),
                    depth_px=max(28, int(3.0 * rz)),
                    shadow_strength=0.62,
                )

    jug = template["jugular"]
    if jug is not None:
        j_cx = jug["cx_frac"] * px + 0.8 * lateral_shift_px
        j_cz = jug["cz_frac"] * pz + 0.4 * axial_shift_px
        j_rx = jug["rx_frac"] * px * (1.0 + jug["pulse_amp"] * np.sin(frame_phase + np.pi / 3.0))
        j_rz = jug["rz_frac"] * pz * (1.0 + 0.5 * jug["pulse_amp"] * np.sin(frame_phase + np.pi / 3.0))
        _draw_elliptic_vessel(
            phantom,
            cx=j_cx,
            cz=j_cz,
            rx=j_rx,
            rz=j_rz,
            lumen_floor=0.03,
            wall_gain=jug["wall_gain"],
            wall_t_px=jug["wall_thickness"],
        )
        _add_posterior_enhancement(phantom, j_cx, j_cz, j_rx, j_rz, gain=1.65)

    phantom = _apply_depth_attenuation(phantom, fc_hz, depth_m, atten_db_m_mhz=62.0)
    phantom = gaussian_filter(phantom, sigma=0.75, mode="nearest")
    return np.maximum(phantom, 0.0).astype(np.float32)


# -----------------------------------------------------------------------------
# RF simulation / post processing
# -----------------------------------------------------------------------------

def _validate_compounding_args(use_compounding, n_angles, angle_range_deg):
    if not use_compounding:
        return
    if int(n_angles) < 2:
        raise ValueError("n_angles must be >= 2 when use_compounding is enabled.")
    if float(angle_range_deg) <= 0.0:
        raise ValueError("angle_range_deg must be > 0 when use_compounding is enabled.")


def _build_probe_context():
    _require_pymust()
    param = pymust.getparam("L11-5v")
    param.fs = 4 * param.fc
    param.c = 1540.0
    txdel = pymust.txdelay(param, 0)

    nx, nz = WIDTH, HEIGTH
    x_range = np.linspace(-1.9e-2, 1.9e-2, nx)
    z_range = np.linspace(0.5e-2, 4.5e-2, nz)
    xi, zi = np.meshgrid(x_range, z_range)
    depth_m = float(z_range.max())
    atten_db_per_m = 50.0 * (param.fc / 1e6)

    return {
        "param": param,
        "txdel": txdel,
        "xi": xi,
        "zi": zi,
        "depth_m": depth_m,
        "atten_db_per_m": atten_db_per_m,
        "nx": nx,
        "nz": nz,
    }


def _beamform_iq(iq, xi, zi, txdel, param, cache_key, das_matrices):
    das_matrix = None if das_matrices is None else das_matrices.get(cache_key)
    if das_matrix is None:
        das_matrix = pymust.dasmtx(iq, xi, zi, txdel, param)
    try:
        b_iq = pymust.utils.applyDasMTX(das_matrix, iq, xi.shape)
    except Exception:
        das_matrix = pymust.dasmtx(iq, xi, zi, txdel, param)
        b_iq = pymust.utils.applyDasMTX(das_matrix, iq, xi.shape)

    if das_matrices is not None:
        das_matrices[cache_key] = das_matrix
    return b_iq


def _simulate_env_pair(
    param,
    txdel,
    xi,
    zi,
    phantom_img,
    depth_m,
    atten_db_per_m,
    rng,
    das_matrices=None,
    use_compounding=False,
    n_angles=5,
    angle_range_deg=12.0,
):
    _require_pymust()
    _validate_compounding_args(use_compounding, n_angles, angle_range_deg)

    # genscat relies on global np.random internally.
    np.random.seed(int(rng.integers(0, 2**31 - 1)))
    x_s, y_s, z_s, rc = pymust.genscat([np.nan, depth_m], param.c / param.fc, phantom_img)
    rc = rc * rng.rayleigh(scale=0.55, size=rc.shape)

    if use_compounding:
        param.TXapodization = np.cos(
            np.linspace(-1.0, 1.0, param.Nelements) * np.pi / 2.0
        )
        tilt_angles = np.deg2rad(
            np.linspace(-float(angle_range_deg) / 2.0, float(angle_range_deg) / 2.0, int(n_angles))
        )
        compound_iq_raw = np.zeros(xi.shape, dtype=np.complex64)
        compound_iq_tgc = np.zeros(xi.shape, dtype=np.complex64)

        for ang_idx, tilt in enumerate(tilt_angles):
            td = pymust.txdelay(param, float(tilt))
            rf, _ = pymust.simus(x_s, y_s, z_s, rc, td, param)
            iq = pymust.rf2iq(rf, param.fs, param.fc)
            b_iq = _beamform_iq(iq, xi, zi, td, param, ang_idx, das_matrices)
            b_iq_tgc, _ = pymust.tgc(b_iq)
            compound_iq_raw += b_iq.astype(np.complex64)
            compound_iq_tgc += b_iq_tgc.astype(np.complex64)

        env_raw = np.abs(compound_iq_raw)
        env_tgc = np.abs(compound_iq_tgc)
    else:
        if txdel is None:
            txdel = pymust.txdelay(param, 0)
        rf, _ = pymust.simus(x_s, y_s, z_s, rc, txdel, param)
        iq = pymust.rf2iq(rf, param.fs, param.fc)
        b_iq = _beamform_iq(iq, xi, zi, txdel, param, 0, das_matrices)
        b_iq_tgc, _ = pymust.tgc(b_iq)
        env_raw = np.abs(b_iq)
        env_tgc = np.abs(b_iq_tgc)

    # Preserve visible anatomy from phantom map (anechoic lumens / bright lesions).
    dark_map, bright_map = _structure_maps_from_phantom(phantom_img, env_raw.shape)
    env_raw *= (1.0 - 0.62 * dark_map)
    env_tgc *= (1.0 - 0.52 * dark_map)
    env_raw *= (1.0 + 0.20 * bright_map)
    env_tgc *= (1.0 + 0.16 * bright_map)

    # Extra depth attenuation for the "bad"/uncorrected stream.
    env_raw *= 10.0 ** (-(atten_db_per_m * zi) / 20.0)
    return env_raw.astype(np.float32), env_tgc.astype(np.float32)


def _process_envelope(env, zi):
    env = _depth_dependent_lateral_blur(
        env,
        zi,
        min_sigma_px=0.0,
        max_sigma_px=0.8,
        smooth_sigma=18,
        no_blur_top_px=72,
    )
    # Blended flattening keeps probe/apodization compensation while preserving anatomy.
    env_flat = _lateral_flatten(env, eps=1e-8, smooth_sigma_cols=24)
    env = 0.55 * env + 0.45 * env_flat
    env = gaussian_filter(env, sigma=0.25, mode="nearest")
    env = _apply_near_field_reverb(env, strength=0.18, bright_rows=6, fade_rows=12)
    return np.maximum(env, 1e-12).astype(np.float32)


def _render_good_label(env_tgc_proc):
    norm = _log_compress_and_normalize(
        env_tgc_proc,
        dynamic_range_db=60.0,
        global_gain=0.95,
        percentile_scale=99.5,
    )
    return gaussian_filter(norm, sigma=0.18, mode="nearest").astype(np.float32)


def _render_bad_frame(env_raw_proc, tgc_profile_db_base, rng):
    nz, nx = env_raw_proc.shape
    depth = np.linspace(0.0, 1.0, nz, dtype=np.float32)

    frame_profile_db = tgc_profile_db_base.copy()
    frame_profile_db += float(rng.normal(0.0, 1.0))
    frame_profile_db += float(rng.normal(0.0, 1.6)) * depth
    frame_profile_db += gaussian_filter1d(
        rng.normal(0.0, 0.45, size=nz), sigma=5, mode="nearest"
    )
    # Strong depth-only TGC oscillations (dominant vertical brightness changes).
    frame_profile_db += rng.uniform(1.0, 2.8) * np.sin(
        2.0 * np.pi * (rng.uniform(0.8, 2.0) * depth + rng.uniform(0.0, 1.0))
    )
    frame_profile_db += rng.uniform(0.6, 1.8) * np.sin(
        2.0 * np.pi * (rng.uniform(2.2, 5.0) * depth + rng.uniform(0.0, 1.0))
    )

    gain_map = 10.0 ** (frame_profile_db[:, np.newaxis] / 20.0)
    env = env_raw_proc * gain_map

    # Keep lateral variation weaker than vertical TGC errors.
    if rng.random() < 0.14:
        lateral_db = gaussian_filter1d(
            rng.standard_normal(nx), sigma=rng.uniform(28.0, 72.0), mode="nearest"
        )
        lateral_db = lateral_db / (np.std(lateral_db) + 1e-8)
        lateral_db *= rng.uniform(0.4, 1.3)
        env *= 10.0 ** (lateral_db[np.newaxis, :] / 20.0)

    floor_scale = max(np.percentile(env, 20) * rng.uniform(0.01, 0.03), 1e-9)
    env += rng.rayleigh(scale=floor_scale, size=env.shape)
    env *= (1.0 + 0.015 * rng.standard_normal(env.shape))
    env = np.maximum(env, 1e-12)

    dynamic_range = float(rng.choice([48.0, 52.0, 56.0, 60.0]))
    norm = _log_compress_and_normalize(
        env,
        dynamic_range_db=dynamic_range,
        global_gain=1.0,
        percentile_scale=99.2,
    )
    return gaussian_filter(norm, sigma=0.20, mode="nearest").astype(np.float32)


# -----------------------------------------------------------------------------
# Public generators
# -----------------------------------------------------------------------------

def _save_mp4(frames, filepath, fps):
    if not frames:
        raise ValueError("frames must contain at least one image.")

    import imageio.v2 as imageio

    with imageio.get_writer(filepath, fps=int(fps)) as writer:
        for frame in frames:
            gray = _to_uint8_image(frame)
            rgb = np.repeat(gray[:, :, np.newaxis], 3, axis=2)
            writer.append_data(rgb)


def _generate_sequence_frames(
    template,
    rng,
    num_frames,
    context,
    use_compounding=False,
    n_angles=5,
    angle_range_deg=12.0,
    debug_save_phantom=False,
    debug_target=None,
    das_matrices=None,
):
    _validate_compounding_args(use_compounding, n_angles, angle_range_deg)
    if int(num_frames) < 1:
        raise ValueError("num_frames must be >= 1.")

    param = context["param"]
    txdel = context["txdel"]
    xi = context["xi"]
    zi = context["zi"]
    nz = context["nz"]
    depth_m = context["depth_m"]
    atten_db_per_m = context["atten_db_per_m"]

    # Stronger vertical TGC profile per sequence.
    tgc_profile_db = _sample_tgc_profile_db(
        nz,
        rng,
        num_knots=int(rng.integers(8, 13)),
        max_abs_db=float(rng.uniform(11.0, 19.0)),
        smooth_sigma=float(rng.uniform(4.5, 9.5)),
    )
    sequence_gain = float(rng.choice([0.9, 1.0, 1.1]))

    phase0 = float(rng.uniform(0.0, 2.0 * np.pi))
    pulse_phase0 = float(rng.uniform(0.0, 2.0 * np.pi))
    lat_amp = float(rng.uniform(0.6, 2.2))
    ax_amp = float(rng.uniform(0.3, 1.0))
    drift_lat = float(rng.uniform(-0.8, 0.8))
    drift_ax = float(rng.uniform(-0.4, 0.4))

    center_idx = int(num_frames) // 2
    bad_frames = []
    good_frames = []

    for f in range(int(num_frames)):
        tau = 2.0 * f / max(int(num_frames) - 1, 1) - 1.0
        lat_shift = (
            drift_lat * tau
            + lat_amp * np.sin(phase0 + tau * np.pi * 0.9)
            + rng.normal(0.0, 0.15)
        )
        ax_shift = (
            drift_ax * tau
            + ax_amp * np.sin(phase0 * 0.7 + tau * np.pi * 0.5)
            + rng.normal(0.0, 0.10)
        )
        frame_phase = pulse_phase0 + 2.0 * np.pi * f / max(int(num_frames), 1)

        phantom = _render_frame_phantom(
            template=template,
            rng=rng,
            frame_phase=frame_phase,
            lateral_shift_px=lat_shift,
            axial_shift_px=ax_shift,
            depth_m=depth_m,
            fc_hz=param.fc,
        )
        if debug_save_phantom and debug_target and f == center_idx:
            _save_debug_phantom(phantom, debug_target)

        env_raw, env_tgc = _simulate_env_pair(
            param=param,
            txdel=txdel,
            xi=xi,
            zi=zi,
            phantom_img=phantom,
            depth_m=depth_m,
            atten_db_per_m=atten_db_per_m,
            rng=rng,
            das_matrices=das_matrices,
            use_compounding=use_compounding,
            n_angles=n_angles,
            angle_range_deg=angle_range_deg,
        )

        env_raw_proc = _process_envelope(env_raw, zi)
        env_tgc_proc = _process_envelope(env_tgc, zi)

        bad_frames.append(_render_bad_frame(env_raw_proc * sequence_gain, tgc_profile_db, rng))
        good_frames.append(_render_good_label(env_tgc_proc))

    return bad_frames, good_frames


def _generate_linear_windows_scene(
    scene_idx,
    windows_per_scene,
    output_dir,
    frames_per_window,
    seed,
    debug_save_phantom,
    use_compounding=False,
    n_angles=5,
    angle_range_deg=12.0,
    context=None,
    das_matrices=None,
):
    scene_seed = _make_seed(seed, scene_idx, 17)
    rng = np.random.default_rng(scene_seed)
    if scene_seed is not None:
        np.random.seed(scene_seed)

    input_path = os.path.join(output_dir, "input_windows")
    label_path = os.path.join(output_dir, "label_windows")
    debug_path = os.path.join(output_dir, "debug")

    if context is None:
        context = _build_probe_context()
    center_idx = frames_per_window // 2

    template = _make_scene_template(rng, psize=(288, 384))
    if das_matrices is None:
        das_matrices = {}

    for w in range(windows_per_scene):
        debug_target = None
        if debug_save_phantom and scene_idx == 0 and w == 0:
            debug_target = os.path.join(debug_path, "phantom_center.png")

        bad_frames, good_frames = _generate_sequence_frames(
            template=template,
            rng=rng,
            num_frames=frames_per_window,
            context=context,
            use_compounding=use_compounding,
            n_angles=n_angles,
            angle_range_deg=angle_range_deg,
            debug_save_phantom=debug_save_phantom,
            debug_target=debug_target,
            das_matrices=das_matrices,
        )

        # Label is center "good" frame from the same temporal window.
        label_img = good_frames[center_idx]
        label_file = os.path.join(label_path, f"img_{scene_idx:04d}_w{w:03d}_label.png")
        _save_png(label_img, label_file, context["nx"], context["nz"])

        for f_idx, bad_img in enumerate(bad_frames):
            in_file = os.path.join(
                input_path, f"img_{scene_idx:04d}_w{w:03d}_in_f{f_idx}.png"
            )
            _save_png(bad_img, in_file, context["nx"], context["nz"])

    return scene_idx


def _run_linear_windows(
    num_scenes=100,
    windows_per_scene=1,
    output_dir="linear_us_windows",
    frames_per_window=5,
    seed=None,
    debug_save_phantom=False,
    num_workers=None,
    use_compounding=False,
    n_angles=5,
    angle_range_deg=12.0,
):
    _validate_compounding_args(use_compounding, n_angles, angle_range_deg)
    if frames_per_window < 3:
        raise ValueError("frames_per_window must be >= 3 for temporal windows.")

    input_path = os.path.join(output_dir, "input_windows")
    label_path = os.path.join(output_dir, "label_windows")
    os.makedirs(input_path, exist_ok=True)
    os.makedirs(label_path, exist_ok=True)
    debug_path = os.path.join(output_dir, "debug")
    if debug_save_phantom:
        os.makedirs(debug_path, exist_ok=True)

    workers = _resolve_num_workers(num_workers)
    if workers <= 1 or num_scenes <= 1:
        context = None
        das_matrices = None
        if num_scenes > 0:
            context = _build_probe_context()
            das_matrices = {}
        for scene_idx in tqdm(range(num_scenes), desc="scenes"):
            _generate_linear_windows_scene(
                scene_idx=scene_idx,
                windows_per_scene=windows_per_scene,
                output_dir=output_dir,
                frames_per_window=frames_per_window,
                seed=seed,
                debug_save_phantom=debug_save_phantom,
                use_compounding=use_compounding,
                n_angles=n_angles,
                angle_range_deg=angle_range_deg,
                context=context,
                das_matrices=das_matrices,
            )
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futures = {
                ex.submit(
                    _generate_linear_windows_scene,
                    scene_idx,
                    windows_per_scene,
                    output_dir,
                    frames_per_window,
                    seed,
                    debug_save_phantom,
                    use_compounding,
                    n_angles,
                    angle_range_deg,
                ): scene_idx
                for scene_idx in range(num_scenes)
            }
            for fut in tqdm(as_completed(futures), total=num_scenes, desc="scenes"):
                scene_idx = futures[fut]
                try:
                    fut.result()
                except Exception as exc:
                    raise RuntimeError(f"Scene generation failed for scene {scene_idx}") from exc

    print("Done.")


def generate_linear_windows(
    num_scenes=100,
    windows_per_scene=1,
    output_dir="linear_us_windows",
    frames_per_window=5,
    seed=None,
    debug_save_phantom=False,
    num_workers=None,
):
    """
    For each scene/window saves:
      label:  img_{scene:04d}_w{w:03d}_label.png
      inputs: img_{scene:04d}_w{w:03d}_in_f{f}.png
    """
    _run_linear_windows(
        num_scenes=num_scenes,
        windows_per_scene=windows_per_scene,
        output_dir=output_dir,
        frames_per_window=frames_per_window,
        seed=seed,
        debug_save_phantom=debug_save_phantom,
        num_workers=num_workers,
        use_compounding=False,
        n_angles=5,
        angle_range_deg=12.0,
    )


def _generate_linear_videos_scene(
    scene_idx,
    videos_per_scene,
    output_dir,
    frames_per_video,
    fps,
    seed,
    debug_save_phantom,
    use_compounding,
    n_angles,
    angle_range_deg,
    context=None,
    das_matrices=None,
):
    scene_seed = _make_seed(seed, scene_idx, 29)
    rng = np.random.default_rng(scene_seed)
    if scene_seed is not None:
        np.random.seed(scene_seed)

    input_path = os.path.join(output_dir, "input_videos")
    label_path = os.path.join(output_dir, "label_videos")
    debug_path = os.path.join(output_dir, "debug")

    if context is None:
        context = _build_probe_context()
    template = _make_scene_template(rng, psize=(288, 384))
    if das_matrices is None:
        das_matrices = {}

    for v in range(videos_per_scene):
        debug_target = None
        if debug_save_phantom and scene_idx == 0 and v == 0:
            debug_target = os.path.join(debug_path, "phantom_center.png")

        bad_frames, good_frames = _generate_sequence_frames(
            template=template,
            rng=rng,
            num_frames=frames_per_video,
            context=context,
            use_compounding=use_compounding,
            n_angles=n_angles,
            angle_range_deg=angle_range_deg,
            debug_save_phantom=debug_save_phantom,
            debug_target=debug_target,
            das_matrices=das_matrices,
        )

        bad_file = os.path.join(input_path, f"img_{scene_idx:04d}_v{v:03d}_bad.mp4")
        good_file = os.path.join(label_path, f"img_{scene_idx:04d}_v{v:03d}_good.mp4")
        _save_mp4(bad_frames, bad_file, fps)
        _save_mp4(good_frames, good_file, fps)

    return scene_idx


def generate_linear_videos(
    num_scenes=100,
    videos_per_scene=1,
    output_dir="linear_us_videos",
    video_seconds=2.0,
    fps=10,
    seed=None,
    debug_save_phantom=False,
    num_workers=None,
    use_compounding=False,
    n_angles=5,
    angle_range_deg=12.0,
):
    _validate_compounding_args(use_compounding, n_angles, angle_range_deg)
    if float(video_seconds) <= 0.0:
        raise ValueError("video_seconds must be > 0.")
    if float(fps) <= 0.0:
        raise ValueError("fps must be > 0.")

    frames_per_video = max(2, int(round(float(video_seconds) * float(fps))))
    if frames_per_video < 2:
        raise ValueError("video_seconds and fps must yield at least 2 frames per video.")

    input_path = os.path.join(output_dir, "input_videos")
    label_path = os.path.join(output_dir, "label_videos")
    os.makedirs(input_path, exist_ok=True)
    os.makedirs(label_path, exist_ok=True)
    debug_path = os.path.join(output_dir, "debug")
    if debug_save_phantom:
        os.makedirs(debug_path, exist_ok=True)

    workers = _resolve_num_workers(num_workers)
    if workers <= 1 or num_scenes <= 1:
        context = None
        das_matrices = None
        if num_scenes > 0:
            context = _build_probe_context()
            das_matrices = {}
        for scene_idx in tqdm(range(num_scenes), desc="scenes"):
            _generate_linear_videos_scene(
                scene_idx=scene_idx,
                videos_per_scene=videos_per_scene,
                output_dir=output_dir,
                frames_per_video=frames_per_video,
                fps=fps,
                seed=seed,
                debug_save_phantom=debug_save_phantom,
                use_compounding=use_compounding,
                n_angles=n_angles,
                angle_range_deg=angle_range_deg,
                context=context,
                das_matrices=das_matrices,
            )
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futures = {
                ex.submit(
                    _generate_linear_videos_scene,
                    scene_idx,
                    videos_per_scene,
                    output_dir,
                    frames_per_video,
                    fps,
                    seed,
                    debug_save_phantom,
                    use_compounding,
                    n_angles,
                    angle_range_deg,
                ): scene_idx
                for scene_idx in range(num_scenes)
            }
            for fut in tqdm(as_completed(futures), total=num_scenes, desc="scenes"):
                scene_idx = futures[fut]
                try:
                    fut.result()
                except Exception as exc:
                    raise RuntimeError(f"Video generation failed for scene {scene_idx}") from exc

    print("Done.")


def _generate_linear_dataset_item(i, output_dir, seed, context=None, das_matrices=None):
    item_seed = _make_seed(seed, i, 101)
    rng = np.random.default_rng(item_seed)
    if item_seed is not None:
        np.random.seed(item_seed)

    input_path = os.path.join(output_dir, "input_raw")
    label_path = os.path.join(output_dir, "label_tgc")

    if context is None:
        context = _build_probe_context()
    if das_matrices is None:
        das_matrices = {}

    param = context["param"]
    txdel = context["txdel"]
    xi = context["xi"]
    zi = context["zi"]
    depth_m = context["depth_m"]
    atten_db_per_m = context["atten_db_per_m"]
    nx = context["nx"]
    nz = context["nz"]

    bad_gains = [0.90, 1.00, 1.10, 1.20, 0.80]

    template = _make_scene_template(rng, psize=(288, 384))
    phantom = _render_frame_phantom(
        template=template,
        rng=rng,
        frame_phase=float(rng.uniform(0.0, 2.0 * np.pi)),
        lateral_shift_px=0.0,
        axial_shift_px=0.0,
        depth_m=depth_m,
        fc_hz=param.fc,
    )

    env_raw, env_tgc = _simulate_env_pair(
        param=param,
        txdel=txdel,
        xi=xi,
        zi=zi,
        phantom_img=phantom,
        depth_m=depth_m,
        atten_db_per_m=atten_db_per_m,
        rng=rng,
        das_matrices=das_matrices,
    )
    env_raw_proc = _process_envelope(env_raw, zi)
    env_tgc_proc = _process_envelope(env_tgc, zi)

    label = _render_good_label(env_tgc_proc)
    _save_png(label, os.path.join(label_path, f"img_{i:04d}_label.png"), nx, nz)

    tgc_profile_db = _sample_tgc_profile_db(
        nz,
        rng,
        num_knots=int(rng.integers(8, 13)),
        max_abs_db=float(rng.uniform(11.0, 19.0)),
        smooth_sigma=float(rng.uniform(4.5, 9.5)),
    )

    for k, gain in enumerate(bad_gains):
        bad = _render_bad_frame(env_raw_proc * gain, tgc_profile_db, rng)
        _save_png(bad, os.path.join(input_path, f"img_{i:04d}_in_bad{k}.png"), nx, nz)


def generate_linear_dataset(
    num_images=1000,
    output_dir="linear_us_dataset",
    seed=None,
    num_workers=None,
):
    """
    Single-frame variant kept for backward compatibility.
    Saves:
      labels: output_dir/label_tgc/img_XXXX_label.png
      inputs: output_dir/input_raw/img_XXXX_in_bad{k}.png, k in [0..4]
    """
    input_path = os.path.join(output_dir, "input_raw")
    label_path = os.path.join(output_dir, "label_tgc")
    os.makedirs(input_path, exist_ok=True)
    os.makedirs(label_path, exist_ok=True)

    workers = _resolve_num_workers(num_workers)
    if workers <= 1 or num_images <= 1:
        context = None
        das_matrices = None
        if num_images > 0:
            context = _build_probe_context()
            das_matrices = {}
        for i in tqdm(range(num_images), desc="pairs"):
            _generate_linear_dataset_item(
                i,
                output_dir,
                seed,
                context=context,
                das_matrices=das_matrices,
            )
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futures = {
                ex.submit(_generate_linear_dataset_item, i, output_dir, seed): i
                for i in range(num_images)
            }
            for fut in tqdm(as_completed(futures), total=num_images, desc="pairs"):
                idx = futures[fut]
                try:
                    fut.result()
                except Exception as exc:
                    raise RuntimeError(f"Pair generation failed for index {idx}") from exc


def parse_args():
    parser = argparse.ArgumentParser(
        description="Synthetic carotid ultrasound window/video generator.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        choices=("windows", "videos"),
        default="windows",
        help="Generate temporal training windows or full paired MP4 videos.",
    )
    parser.add_argument("--num-scenes", type=int, default=3)
    parser.add_argument("--windows-per-scene", type=int, default=1)
    parser.add_argument("--videos-per-scene", type=int, default=1)
    parser.add_argument("--frames-per-window", type=int, default=5)
    parser.add_argument("--video-seconds", type=float, default=2.0)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--height", type=int, default=576)
    parser.add_argument("--debug-save-phantom", action="store_true")
    parser.add_argument("--use-compounding", action="store_true")
    parser.add_argument("--n-angles", type=int, default=5)
    parser.add_argument("--angle-range-deg", type=float, default=12.0)
    return parser.parse_args()


def _resolve_cli_output_dir(args):
    if args.output_dir:
        return args.output_dir
    if args.mode == "videos":
        return "linear_us_videos"
    return "linear_us_windows"


def _dispatch_from_args(args):
    global WIDTH, HEIGTH

    _validate_compounding_args(args.use_compounding, args.n_angles, args.angle_range_deg)
    if args.width <= 0 or args.height <= 0:
        raise ValueError("width and height must be > 0.")
    WIDTH = int(args.width)
    HEIGTH = int(args.height)
    output_dir = _resolve_cli_output_dir(args)

    if args.mode == "windows":
        if args.videos_per_scene != 1:
            raise ValueError("videos_per_scene is only valid in videos mode.")
        if args.video_seconds != 2.0:
            raise ValueError("video_seconds is only valid in videos mode.")
        if args.fps != 10:
            raise ValueError("fps is only valid in videos mode.")

        _run_linear_windows(
            num_scenes=args.num_scenes,
            windows_per_scene=args.windows_per_scene,
            output_dir=output_dir,
            frames_per_window=args.frames_per_window,
            seed=args.seed,
            debug_save_phantom=args.debug_save_phantom,
            num_workers=args.num_workers,
            use_compounding=args.use_compounding,
            n_angles=args.n_angles,
            angle_range_deg=args.angle_range_deg,
        )
        return

    if args.windows_per_scene != 1:
        raise ValueError("windows_per_scene is only valid in windows mode.")
    if args.frames_per_window != 5:
        raise ValueError("frames_per_window is only valid in windows mode.")

    generate_linear_videos(
        num_scenes=args.num_scenes,
        videos_per_scene=args.videos_per_scene,
        output_dir=output_dir,
        video_seconds=args.video_seconds,
        fps=args.fps,
        seed=args.seed,
        debug_save_phantom=args.debug_save_phantom,
        num_workers=args.num_workers,
        use_compounding=args.use_compounding,
        n_angles=args.n_angles,
        angle_range_deg=args.angle_range_deg,
    )


if __name__ == "__main__":
    _dispatch_from_args(parse_args())
