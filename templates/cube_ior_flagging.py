#!/usr/bin/env python3
"""
ior_flag_cube.py

Iterative Outlier Rejection and channel flagging for a FITS data cube.
Usage:
    python cube_ior_flag_cube.py /path/to/cube.fits --outdir ./out --create-plots

What it does:
 - Loads a FITS cube (detects whether it contains a Stokes axis).
 - Computes per-channel RMS using Stokes V if available, otherwise uses cube intensity.
 - Prefilters extreme outliers using MAD (PRE_IOR_LIMIT_SIGMA).
 - Fits a cubic polynomial to RMS vs channel and iteratively flags channels
   that deviate more than IOR_LIMIT_SIGMA * sigma (sigma from MAD of residuals).
 - Writes an updated FITS (flagged channels set to NaN) and an HDF5 copy.
 - Optionally saves diagnostic plots.

Author: Adapted for you (no external dependencies beyond numpy/scipy/astropy/h5py/matplotlib).
"""
from __future__ import annotations
import argparse
import os
import copy
import numpy as np
from astropy.io import fits
from scipy import optimize
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
import logging
import shutil, glob

# --- default parameters (tweakable via CLI)
PRE_IOR_LIMIT_SIGMA = 10.0   # prefilter threshold (MAD units)
IOR_LIMIT_SIGMA = 5.0        # iterative IOR threshold (MAD units)
POLY_DEGREE = 3              # cubic fit
VERBOSE = True


# -----------------------
# Utilities
# -----------------------
def setup_logging(verbose: bool):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(format="%(asctime)s [%(levelname)s] %(message)s", level=level)


def mad_std(x: np.ndarray) -> float:
    """Robust estimator of std based on Median Absolute Deviation (MAD).
       Converts MAD to approximate sigma via factor 1.4826 for Gaussian data."""
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return 0.0
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    return 1.4826 * mad


def detect_stokes_axis_and_extract_stokesV(data: np.ndarray, header) -> tuple:
    """
    Detect whether the FITS cube has a Stokes axis (4D typically: [stokes, chan, y, x]).
    If Stokes V exists, return a 3D cube of Stokes V (chan, y, x).
    Otherwise return a 3D cube (chan, y, x) and a note of absence.
    """
    # Typical shapes:
    # 3D: (chan, y, x) or (y, x, chan) depending on data ordering.
    # 4D: (stokes, chan, y, x) or (stokes, chan, x, y) etc.
    # We'll assume axis order in FITS data is as stored in the file: fits.open()[0].data
    shape = data.shape
    ndim = data.ndim
    logging.debug(f"Data shape: {shape}, ndim: {ndim}")

    # Simple heuristics:
    if ndim == 4:
        # assume axis 0 is Stokes, axis 1 is channel
        stokes_axis_len = shape[0]
        chan_axis_len = shape[1]
        logging.debug(f"4D detected: stokes={stokes_axis_len}, chans={chan_axis_len}")
        # common convention: stokes indices: 1=I,2=Q,3=U,4=V (or 0-based 0..3)
        # We'll try to select index for V:
        # If stokes length is 4 -> indices 0..3; V usually index 3 (0-based)
        idx_v = None
        if stokes_axis_len >= 4:
            idx_v = 3
        elif stokes_axis_len == 2:
            # sometimes XX/YY; no V
            idx_v = None
        else:
            idx_v = None

        if idx_v is not None and idx_v < stokes_axis_len:
            stokesV_cube = data[idx_v, :, :, :]  # shape: (chan, y, x)
            return stokesV_cube, True
        else:
            # fallback: if no separate Stokes, perhaps data[0] is the cube
            # We'll try to treat axis 1 as channel:
            return data[0, :, :, :], False

    elif ndim == 3:
        # shape might be (chan, y, x) or (y, x, chan). We'll inspect header to find CRPIX3/NAXIS3 mapping.
        # Heuristic: If header has NAXIS3 and it's equal to shape[0], then assume (chan, y, x)
        naxis3 = header.get("NAXIS3")
        if naxis3 is not None and naxis3 == shape[0]:
            return data, False
        # otherwise assume channels are axis 0
        return data, False

    else:
        raise ValueError(f"Unsupported data dimensionality: {ndim}")

def channel_frequencies_from_header(header, nchans: int) -> np.ndarray:
    """Return frequencies in MHz for channel indices using CRVAL3/CD3/CDELT3 or RESTFRQ/CRPIX3."""
    # Try common keywords used in FITS cubes
    # Prefer CTYPE3 to see if axis is FREQ or VELO - but we'll attempt basic linear mapping
    crval3 = header.get("CRVAL3")
    cdelt3 = header.get("CDELT3") or header.get("CDELT3") or header.get("CDELT")
    crpix3 = header.get("CRPIX3", 1.0)
    cunit3 = header.get("CUNIT3", "")
    if crval3 is None or cdelt3 is None:
        # not enough info -> return channel indices as proxy and NaNs for frequency
        chans = np.arange(1, nchans + 1)
        return chans.astype(float)  # in "channel units"

    # compute pixel coordinates (1-based FITS)
    pix = np.arange(1, nchans + 1)
    vals = crval3 + (pix - crpix3) * cdelt3

    # If values are in Hz, convert to MHz if large
    if np.nanmax(np.abs(vals)) > 1e9:
        vals_mhz = vals / 1e6
    elif np.nanmax(np.abs(vals)) > 1e6:
        vals_mhz = vals / 1e6
    else:
        vals_mhz = vals
    return vals_mhz


# polynomial model (cubic):
#def poly3(x, a, b, c, d):
#    x = np.asarray(x)
#    return a * x**3 + b * x**2 + c * x + d
def poly(x, *coeffs):
    """
    Evaluate a polynomial of arbitrary degree.
    poly(x, a_n, ..., a_1, a_0) = a_n*x^n + ... + a_1*x + a_0
    """
    x = np.asarray(x)
    n = len(coeffs)
    powers = np.arange(n - 1, -1, -1)
    return sum(c * x**p for c, p in zip(coeffs, powers))


# -----------------------
# Core IOR functions
# -----------------------
def compute_channel_rms(cube_3d: np.ndarray) -> np.ndarray:
    """Compute robust (MAD-derived) rms per channel. cube_3d shape: (chan, y, x)."""
    nchans = cube_3d.shape[0]
    rms_list = []
    for i in range(nchans):
        plane = cube_3d[i, :, :].astype(np.float64)
        flat = plane[np.isfinite(plane)].ravel()
        if flat.size == 0:
            rms_list.append(np.nan)
        else:
            # use MAD-derived sigma
            sigma = mad_std(flat)
            rms_list.append(sigma)
    return np.array(rms_list)


def prefilter_strong_outliers(x, y, pre_sigma=PRE_IOR_LIMIT_SIGMA):
    """Return indices of channels that are > pre_sigma*MAD away from median."""
    median = np.nanmedian(y)
    sigma = mad_std(y)
    if sigma == 0:
        return []
    upper = median + pre_sigma * sigma
    lower = median - pre_sigma * sigma
    flagged = [i for i, yi in enumerate(y) if (np.isfinite(yi) and (yi > upper or yi < lower))]
    return flagged

def iterative_ior(x_all, y_all, degree=POLY_DEGREE, ior_sigma=IOR_LIMIT_SIGMA,
                  create_iteration_plots=False, out_prefix=None):
    """
    x_all: array-like of x positions (channel numbers or frequencies)
    y_all: array-like of measured rms values
    Returns: set of flagged indices, fit coefficients (a,b,c,d), final sigma (MAD of residuals)
    """
    x_all = np.asarray(x_all, dtype=float)
    x_interp = np.linspace(min(x_all), max(x_all), 20000)
    y_all = np.asarray(y_all, dtype=float)
    # initial flagged: NaNs or zeros
    initial_flagged = set(np.where(~np.isfinite(y_all))[0].tolist())
    # also treat exact zeros as flagged
    zero_idxs = set(np.where(np.isclose(y_all, 0.0, atol=1e-12))[0].tolist())
    flagged_set = initial_flagged.union(zero_idxs)

    # prefilter strong outliers
    strong = set(prefilter_strong_outliers(x_all, y_all))
    flagged_set = flagged_set.union(strong)

    iteration = 0
    last_len = -1
    fit_coeffs = None
    sigma = None

    while True:
        iteration += 1
        # prepare arrays without flagged indices
        mask = np.array([i not in flagged_set for i in range(len(x_all))])
        x_fit = x_all[mask]
        y_fit = y_all[mask]
        # Remove NaNs and zeros
        valid_mask = np.isfinite(y_fit) & ~np.isclose(y_fit, 0.0, atol=1e-12)
        x_fit = x_fit[valid_mask]
        y_fit = y_fit[valid_mask]

        if x_fit.size < degree + 1:
            logging.warning("Not enough points to fit polynomial (need > degree). Stopping iteration.")
            break

        # Fit polynomial using scipy.optimize.curve_fit to match earlier style
        # initial guess from np.polyfit
        p_init = np.polyfit(x_fit, y_fit, degree)
        # polyfit returns highest-first: e.g. [a,b,c,d] for degree=3
        # convert to curve_fit order (a,b,c,d) as used in poly3 (x^3..)
        try:
            # create initial params for curve_fit in correct order
            p0 = p_init.tolist()
            # ensure length degree+1
            if len(p0) != degree + 1:
                p0 = (p0 + [0] * (degree + 1 - len(p0)))
            # for degree 3 we map p_init[0..3] => a,b,c,d
            params, cov = optimize.curve_fit(lambda x, *p: poly(x, *p), x_fit, y_fit, p0=p_init, maxfev=20000)
            fit_coeffs = params.tolist()
            y_model_all = poly(x_all, *params)
            y_model_interp = poly(x_interp, *params)
            residuals = y_all - y_model_all
            sigma = mad_std(residuals[np.isfinite(residuals)])
        except Exception as e:
            logging.exception("Fitting failed: %s", e)
            break

        # identify new outliers relative to this fit
        new_flagged = set()
        for i in range(len(x_all)):
            yi = y_all[i]
            if not np.isfinite(yi):
                continue
            model_val = y_model_all[i]
            if sigma == 0 or not np.isfinite(sigma):
                continue
            if yi > model_val + ior_sigma * sigma or yi < model_val - ior_sigma * sigma:
                new_flagged.add(i)

        # union with previous flagged set
        flagged_before = set(flagged_set)
        flagged_set = flagged_set.union(new_flagged)

        logging.debug(f"Iteration {iteration}: flagged before={len(flagged_before)}, after={len(flagged_set)}")

        # optionally save iteration plot
        if create_iteration_plots and out_prefix is not None:
            try:
                _plot_iteration(x_all, y_all, x_interp, y_model_interp, sigma, flagged_set, iteration, out_prefix)
            except Exception:
                logging.exception("Failed to create iteration plot")

        # termination: if no change in flagged count (stabilized)
        if len(flagged_set) == last_len:
            logging.debug("No change in flagged set length: converged.")
            break
        last_len = len(flagged_set)
        # safety: stop if iteration grows too large
        if iteration > 50:
            logging.warning("Max iterations reached (50). Stopping.")
            break

    return flagged_set, fit_coeffs, sigma


def _plot_iteration(x, y, x_interp, y_fit, sigma, flagged_set, iteration, out_prefix):
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.set_title(f"IOR iteration {iteration}")
    ax.set_xlabel("Arbitrary channel Number")
    ax.set_ylabel("RMS [Jy/beam]")
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.plot(x, y, '.', label="RMS")
    ax.plot(x_interp, y_fit, '-', label="fit")
    ax.plot(x_interp, y_fit + IOR_LIMIT_SIGMA * sigma, '--', label=f"+{IOR_LIMIT_SIGMA} sigma")
    ax.plot(x_interp, y_fit - IOR_LIMIT_SIGMA * sigma, '--', label=f"-{IOR_LIMIT_SIGMA} sigma")
    flagged = sorted(flagged_set)
    if flagged:
        ax.plot(np.array(x)[flagged], np.array(y)[flagged], 'ro', label="Flagged")
    ax.legend()
    outfn = f"{out_prefix}.ior-iter-{iteration}.png"
    os.makedirs(os.path.dirname(outfn), exist_ok=True)
    fig.savefig(outfn, bbox_inches='tight')
    plt.close(fig)
    logging.info("Saved iteration plot: %s", outfn)


# -----------------------
# IO: write flagged FITS and HDF5
# -----------------------

# -----------------------
# IO: write flagged FITS
# -----------------------
def write_flagged_fits(original_fits: str,
                       flagged_data: np.ndarray,
                       outdir: str,
                       suffix: str = "_flagged",
                       header_override=None):
    """
    If `header_override` is provided (an astropy Header), use that header
    instead of reading header from disk.
    """

    """Write flagged_data to a new FITS file in outdir and return the path."""
    if not os.path.exists(outdir):
        os.makedirs(outdir, exist_ok=True)
        
    if header_override is not None:
        hdr = header_override.copy()
    else:
        with fits.open(original_fits, memmap=True) as hdul:
            hdr = hdul[0].header.copy()

    # Update NAXIS3 to reflect new number of channels (if header uses NAXIS3)
    try:
        if flagged_data is not None:
            # If we produced a 3D (chan,y,x) cube, chan axis is axis 0 in memory
            if flagged_data.ndim == 3:
                new_nchan = int(flagged_data.shape[0])
            # If 4D (stokes, chan, y, x)
            elif flagged_data.ndim == 4:
                new_nchan = int(flagged_data.shape[1])
            else:
                new_nchan = None

            if new_nchan is not None:
                hdr['NAXIS3'] = new_nchan
                # adjust CRPIX3 if present: reduce by number of removed channels before original CRPIX3
                if 'CRPIX3' in hdr:
                    try:
                        orig_crpix3 = float(hdr.get('CRPIX3', 1.0))
                        # compute how many original channels before the new first kept channel
                        # NOTE: we need the list of kept indices to compute this — if not available we skip
                        # (we will pass kept indices via header_override or compute outside)
                        # if header_override does not contain 'KEPT_CHAN_IDX' attribute, skip CRPIX update
                        pass
                    except Exception:
                        pass
    except Exception:
        # don't block writing if we cannot update header perfectly
        logging.debug("Could not update header NAXIS3/CRPIX3 cleanly.")

    base = os.path.basename(original_fits)
    name_root, ext = os.path.splitext(base)
    out_fits = os.path.join(outdir, name_root + suffix + ".fits")
    hdu = fits.PrimaryHDU(data=flagged_data, header=hdr)
    hdu.writeto(out_fits, overwrite=True)
    logging.info("Wrote flagged FITS: %s", out_fits)
    return out_fits

# -----------------------
# Main CLI flow
# -----------------------
def main_cli(PRE_IOR_LIMIT_SIGMA, IOR_LIMIT_SIGMA):

    parser = argparse.ArgumentParser(description="Iterative Outlier Rejection + flagging for FITS cube")
    parser.add_argument("cube", help="Input FITS cube file")
    parser.add_argument("--outdir", "-o", default="ior_out", help="Output directory")
    parser.add_argument("--pre-sigma", type=float, default=PRE_IOR_LIMIT_SIGMA, help="Prefilter sigma (MAD units)")
    parser.add_argument("--ior-sigma", type=float, default=IOR_LIMIT_SIGMA, help="IOR sigma (MAD units)")
    parser.add_argument("--no-plots", dest="plots", action="store_false", help="Disable diagnostic plots")
    parser.add_argument("--verbose", action="store_true", help="Verbose logging")
    args = parser.parse_args()

    PRE_IOR_LIMIT_SIGMA = args.pre_sigma
    IOR_LIMIT_SIGMA = args.ior_sigma

    setup_logging(args.verbose)

    cube_fn = args.cube
    outdir = args.outdir
    create_plots = args.plots

    if not os.path.exists(cube_fn):
        logging.error("Cube file does not exist: %s", cube_fn)
        return 1

    # open cube
    with fits.open(cube_fn, memmap=True) as hdul:
        data = hdul[0].data
        header = hdul[0].header

    # extract stokes V or intensity cube
    cube3d, has_stokesV = detect_stokes_axis_and_extract_stokesV(data, header)
    logging.info("Using Stokes V: %s", has_stokesV)

    # ensure cube3d shape is (chan, y, x)
    if cube3d.ndim != 3:
        raise ValueError("After extraction expected 3D cube (chan, y, x). Got shape: %s" % (cube3d.shape,))

    nchans = cube3d.shape[0]
    logging.info("Number of channels: %d", nchans)

    # compute per-channel RMS
    rms = compute_channel_rms(cube3d)
    chan_idx = np.arange(1, nchans + 1)  # 1-based channel numbers
    freqs_mhz = channel_frequencies_from_header(header, nchans)

    logging.info("Computed per-channel RMS (first 10): %s", str(np.round(rms[:10], 6)))

    # Run iterative outlier rejection
    flagged_set, fit_coeffs, final_sigma = iterative_ior(
        x_all=chan_idx,
        y_all=rms,
        degree=POLY_DEGREE,
        ior_sigma=IOR_LIMIT_SIGMA,
        create_iteration_plots=create_plots,
        out_prefix=os.path.join(outdir, os.path.splitext(os.path.basename(cube_fn))[0])
    )
    logging.info("Flagged channels (indices, 0-based): %s", sorted(flagged_set))
    logging.info("Fit coeffs: %s", fit_coeffs)
    logging.info("Final sigma (MAD of residuals): %s", final_sigma)

    # mark flagged channels as NaN in a copy of the cube
    flagged_cube = cube3d.copy().astype(np.float64)
    for idx in flagged_set:
        if 0 <= idx < flagged_cube.shape[0]:
            flagged_cube[idx, :, :] = np.nan

    # --- Build unflagged cube (remove flagged channels)
    unflagged_idxs = [i for i in range(nchans) if i not in flagged_set]
    if len(unflagged_idxs) == 0:
        logging.error("All channels flagged, nothing to write.")
        return 1

    unflagged_cube = cube3d[unflagged_idxs, :, :].astype(np.float64)

    # Build output_data: if original was 4D, slice channel axis across all stokes;
    # otherwise write 3D unflagged cube.
    with fits.open(cube_fn, memmap=True) as hdul:
        orig_ndim = hdul[0].data.ndim
        if orig_ndim == 4:
            new_data = hdul[0].data.copy()
            try:
                output_data = new_data[:, unflagged_idxs, :, :]
            except Exception:
                logging.warning("Could not slice 4D original; falling back to 3D unflagged cube.")
                output_data = unflagged_cube
        else:
            output_data = unflagged_cube

    # Update header to reflect new number of channels (NAXIS3) and adjust CRPIX3
    with fits.open(cube_fn, memmap=True) as hdul:
        new_hdr = hdul[0].header.copy()

    if output_data.ndim == 3:
        new_nchan = int(output_data.shape[0])
    elif output_data.ndim == 4:
        new_nchan = int(output_data.shape[1])
    else:
        new_nchan = None

    if new_nchan is not None:
        new_hdr['NAXIS3'] = new_nchan
        if 'CRPIX3' in new_hdr:
            try:
                orig_crpix3 = float(hdul[0].header.get('CRPIX3', 1.0))
                n_removed_before = sum(1 for idx in flagged_set if (idx + 1) < orig_crpix3)
                new_hdr['CRPIX3'] = orig_crpix3 - n_removed_before
            except Exception:
                logging.debug("Failed to adjust CRPIX3; leaving as-is.")

    # Write final FITS with updated header
    out_fits = write_flagged_fits(cube_fn, output_data, outdir, header_override=new_hdr)


    # Optionally write a small stats file with channel, freq, rms, flagged boolean
    stats_fn = os.path.join(outdir, os.path.splitext(os.path.basename(cube_fn))[0] + ".stats.txt")
    with open(stats_fn, "w") as fh:
        fh.write("#chan\tfreq_mhz\trms\tflagged\n")
        for i in range(nchans):
            fh.write(f"{i+1}\t{freqs_mhz[i] if freqs_mhz is not None else 'nan'}\t{rms[i]}\t{(i in flagged_set)}\n")
    logging.info("Wrote stats file: %s", stats_fn)

    # Done
    logging.info("IOR + flagging complete. FITS: %s", out_fits)
    return 0


if __name__ == "__main__": raise SystemExit(main_cli(PRE_IOR_LIMIT_SIGMA, IOR_LIMIT_SIGMA))

#Moving all records to appropriate folder as seen in original lennart pipeline.
os.makedirs("report", exist_ok=True)
[shutil.move(f, "report") for ext in ("txt","png") for f in glob.glob(f"ior_out/*.{ext}")]
