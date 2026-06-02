"""
Fixed SIMUS dataset generation (PyMUST) — fixes NumberOfElements error and other issues.
"""

import os

import h5py
import numpy as np
from tqdm import trange

import pymust
from pymust import utils as must_utils

# ---------------- Simulation parameters ----------------
param = must_utils.Param()          # MUST Param object
param.fc = 5e6                      # center frequency (Hz)
param.fs = 4 * param.fc             # sampling frequency (Hz)
param.c = 1540.0                    # speed of sound (m/s)
param.TXfocus = 0.03                # transmit focus (m) -> 3 cm

# transducer geometry
num_elements = 128
pitch = 0.25e-3
x_positions = (np.arange(num_elements) - (num_elements - 1) / 2) * pitch
y_positions = np.zeros_like(x_positions)
param.elements = np.stack([x_positions, y_positions], axis=1).astype(np.float32)

# REQUIRED: explicitly set NumberOfElements (and an alternate name for compatibility)
param.NumberOfElements = int(param.elements.shape[0])
# Some versions may expect other names — set a couple of common aliases defensively:
try:
    param.NbElements = int(param.elements.shape[0])
except Exception:
    pass

# Optional defaults
if not hasattr(param, "RXdelay"):
    param.RXdelay = None
if not hasattr(param, "TXaperture"):
    param.TXaperture = None

# fixed simulation parameters
num_datasets = 1000
phantom_width = 0.04   # meters (4 cm)
phantom_depth = 0.06   # meters (6 cm)
N_scatterers = 100000  # scatterer count

out_dir = "US_Dataset"
os.makedirs(out_dir, exist_ok=True)

# ---------------- Helper functions ----------------


def generate_complex_phantom(N, width, depth, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    x = (rng.random(N) - 0.5) * width
    z = rng.random(N) * depth + 0.005
    amp = rng.standard_normal(N)
    num_objs = rng.integers(3, 8)
    for _ in range(num_objs):
        shape_type = rng.integers(1, 4)
        center = np.array(
            [
                (rng.random() - 0.5) * width * 0.8,
                rng.random() * depth * 0.8 + 0.01,
            ]
        )
        k_options = [0.0, 0.2, 5.0]
        k = k_options[int(rng.integers(0, 3))]
        if shape_type == 1:
            radius = rng.random() * 0.005 + 0.002
            idx = ((x - center[0]) ** 2 + (z - center[1]) ** 2) < radius**2
        elif shape_type == 2:
            a = rng.random() * 0.008 + 0.002
            b = rng.random() * 0.008 + 0.002
            theta = rng.random() * np.pi
            xr = (x - center[0]) * np.cos(theta) + (z - center[1]) * np.sin(theta)
            zr = -(x - center[0]) * np.sin(theta) + (z - center[1]) * np.cos(theta)
            idx = (xr**2 / a**2 + zr**2 / b**2) <= 1.0
        else:
            w = rng.random() * 0.01 + 0.002
            h = rng.random() * 0.01 + 0.002
            theta = rng.random() * np.pi
            xr = (x - center[0]) * np.cos(theta) + (z - center[1]) * np.sin(theta)
            zr = -(x - center[0]) * np.sin(theta) + (z - center[1]) * np.cos(theta)
            idx = (np.abs(xr) <= w / 2) & (np.abs(zr) <= h / 2)
        amp[idx] = amp[idx] * k
    P = np.column_stack((x, np.zeros_like(x), z, amp))
    return P


def apply_attenuation(rf, fs, c, fc, alpha_db):
    num_samples = rf.shape[0]
    t = np.arange(num_samples) / fs
    z_cm = (c * t / 2.0) * 100.0
    f_mhz = fc / 1e6
    att_vector = 10.0 ** (-(alpha_db * f_mhz * z_cm) / 20.0)
    rf_out = rf * att_vector[:, None]
    snr_factor = 0.005
    maxval = np.max(np.abs(rf_out)) if rf_out.size else 0.0
    rf_out = rf_out + snr_factor * maxval * np.random.randn(*rf_out.shape)
    return rf_out

# ensure pitch/height available
element_height = 5e-3  # meters (5 mm), same as original MATLAB design
pitch = float(pitch)   # already defined above; ensure float

# Defensively set curvature/element geometry as numeric values
param.RadiusOfCurvature = np.inf             # linear array -> infinite radius
# set common aliases some versions may check
param.radiusOfCurvature = np.inf
param.Radius_of_Curvature = np.inf

# element geometric parameters (common names)
param.ElementWidth = float(pitch)
param.ElementHeight = float(element_height)
param.ElementPitch = float(pitch)

# defensive aliases (some versions use different names)
param.Width = float(pitch)
param.Height = float(element_height)

# ---------------- Main generation loop ----------------
rng_global = np.random.default_rng()

for i in trange(1, num_datasets + 1, desc="Generating datasets"):
    P = generate_complex_phantom(
        N_scatterers, phantom_width, phantom_depth, rng=rng_global
    )

    # MATLAB-style inputs to simus:
    x = P[:, 0]
    y = P[:, 1]
    z = P[:, 2]
    amp = P[:, 3]

    # Defensive check: ensure NumberOfElements is still set and valid
    if not hasattr(param, "NumberOfElements") or param.NumberOfElements is None:
        param.NumberOfElements = int(param.elements.shape[0])

    # Call simus once and unpack safely (PyMUST returns max number of outputs)
    # --- Defensive param fix (place immediately before calling pymust.simus) ---
    # determine element count from any available source
    _el_count = None
    # try common attribute names
    for name in ("NumberOfElements", "NbElements", "NElements", "Nelements", "nElements"):
        if hasattr(param, name) and getattr(param, name) is not None:
            _el_count = int(getattr(param, name))
            break

    # fallback to param.elements if present
    if _el_count is None and hasattr(param, "elements"):
        elems = np.asarray(param.elements)
        # if orientation is (2, N) transpose to (N,2)
        if elems.ndim == 2 and elems.shape[0] == 2 and elems.shape[1] != 2:
            elems = elems.T
        param.elements = elems.astype(np.float32)
        _el_count = int(param.elements.shape[0])

    # final fallback to script-level num_elements
    if _el_count is None:
        _el_count = int(num_elements)

    # set many plausible attribute names to be safe
    param.NumberOfElements = int(_el_count)
    param.NbElements = int(_el_count)
    param.NElements = int(_el_count)
    param.Nelements = int(_el_count)

    # ensure elements array shape/dtype is what PyMUST expects (N x 2 float32)
    if hasattr(param, "elements"):
        elems = np.asarray(param.elements)
        if elems.ndim != 2 or elems.shape[1] != 2:
            # try transpose if that fixes
            if elems.ndim == 2 and elems.shape[0] == 2:
                elems = elems.T
            else:
                raise ValueError(
                    f"param.elements has unexpected shape {elems.shape}; expected (N,2)."
                )
        param.elements = elems.astype(np.float32)
    else:
        # create a simple centered linear array if missing
        x_positions = (np.arange(_el_count) - (_el_count - 1) / 2) * pitch
        param.elements = np.stack(
            [x_positions, np.zeros_like(x_positions)], axis=1
        ).astype(np.float32)

    print(
        "DEBUG param attrs:",
        {k: getattr(param, k) for k in ("NumberOfElements", "NbElements")},
    )
    print("DEBUG elements shape:", np.asarray(param.elements).shape)

    out = pymust.simus(x, y, z, amp, param)   # one call only
    if isinstance(out, (tuple, list)):
        rf_raw = np.asarray(out[0])
        t = out[1] if len(out) > 1 else None
        param_out = out[2] if len(out) > 2 else param
    else:
        rf_raw = np.asarray(out)
        t = None
        param_out = param


    # Apply attenuation — use attribute access
    current_alpha = 0.4 + rng_global.random() * 0.4
    rf_attenuated = apply_attenuation(
        rf_raw, param.fs, param.c, param.fc, current_alpha
    )

    # Save RF data and ground truth phantom in HDF5
    filename = os.path.join(out_dir, f"ds_{i:04d}.h5")
    with h5py.File(filename, "w") as f:
        f.create_dataset("rf_attenuated", data=rf_attenuated, compression="gzip")
        f.create_dataset("P", data=P, compression="gzip")
        f.attrs["current_alpha_dB_per_MHz_cm"] = current_alpha

        # Save a small param snapshot (explicit fields)
        grp_param = f.create_group("param")
        grp_param.attrs["fc"] = param.fc
        grp_param.attrs["fs"] = param.fs
        grp_param.attrs["c"] = param.c
        grp_param.attrs["TXfocus"] = param.TXfocus
        grp_param.attrs["NumberOfElements"] = int(param.NumberOfElements)
        grp_param.create_dataset(
            "elements", data=np.asarray(param.elements), compression="gzip"
        )
