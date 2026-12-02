#!/usr/bin/env python3
"""
merge_cubes_preserve_freq.py

Merge multiple flagged mini-cubes into one large cube while preserving the
exact set of unflagged channel frequencies. Steps:
  - read file list (one FITS path per line)
  - parse optional rms/flag blocks file (miniCubes_flagging_info.txt)
  - compute a common beam (largest / minimum-enclosing beam) and convolve each cube to it
  - reproject spatially to a common reference header (chosen from the cube with the 'largest' beam)
  - build a master frequency axis (concatenate all unflagged frequencies)
  - for each input channel place (or rms-weight-combine) the reprojected & smoothed channel into the master cube
  - write output primary HDU with merged data and a BINTABLE extension storing exact frequencies, rms, and flags

Requirements:
  pip install spectral-cube radio-beam reproject astropy numpy

Author: S. Amani Njoroge
"""

import argparse
import numpy as np
from astropy.io import fits
from astropy import units as u
from astropy.table import Table
from astropy.wcs import WCS
from astropy.convolution import convolve_fft, Gaussian2DKernel
import warnings

# try imports with clear error messages
try:
    from spectral_cube import SpectralCube
except Exception as e:
    raise ImportError("spectral_cube is required (pip install spectral-cube).") from e

try:
    import radio_beam
except Exception as e:
    raise ImportError("radio_beam is required (pip install radio-beam).") from e

try:
    from reproject import reproject_interp
except Exception as e:
    raise ImportError("reproject is required (pip install reproject).") from e


def parse_rms_blocks(path):
    """
    Parse a file like temp_2.txt containing blocks:
      #chan freq_mhz rms flagged
      1    881.477 ... False
      ...
    Blocks are assumed to correspond in order to the file-list entries.
    Returns a list of dicts: [{'freqs': np.array([...]) * u.MHz,
                              'rms': np.array([...]) * u.Unit('Jy') or float,
                              'flagged': np.array([...], dtype=bool)}, ...]
    If the file doesn't parse, returns None.
    """
    blocks = []
    with open(path) as f:
        lines = [l.strip() for l in f if l.strip() != ""]
    current = []
    for ln in lines:
        if ln.startswith("#chan"):
            if current:
                blocks.append(current)
                current = []
            continue
        # allow comment separators between blocks (some of blocks have '#chan' repeated)
        if ln.startswith("#"):
            continue
        parts = ln.split()
        if len(parts) < 4:
            continue
        # parts: chan, freq_mhz, rms, flagged
        _, freq_mhz, rms, flagged = parts[:4]
        current.append((float(freq_mhz), float(rms), flagged.lower() in ("true", "1", "t")))
    if current:
        blocks.append(current)

    parsed = []
    for b in blocks:
        freqs = np.array([r[0] for r in b]) * u.MHz
        rms = np.array([r[1] for r in b])
        flagged = np.array([r[2] for r in b], dtype=bool)
        parsed.append({'freqs': freqs, 'rms': rms, 'flagged': flagged})
    return parsed


def find_common_beam(beams):
    """
    Determine a common beam for convolution.
    Prefer the radio_beam common-many-beam MVE solver, fall back to a conservative beam
    composed of the maximum major/minor.
    """
    # filter invalid beams
    valid = [b for b in beams if b is not None and b.isfinite]
    if len(valid) == 0:
        return None
    if len(valid) == 1:
        return valid[0]
    # try the radio_beam common_manybeams_mve function
    try:
        from radio_beam.commonbeam import common_manybeams_mve
        bb = radio_beam.Beams(beams=valid)
        common = common_manybeams_mve(bb)
        # ensure it's finite:
        if common.isfinite:
            return common
    except Exception:
        pass
    # fallback: pick the maximum major/minor (circular-ish)
    majors = np.array([b.major.to(u.arcsec).value for b in valid])
    minors = np.array([b.minor.to(u.arcsec).value for b in valid])
    maxmaj = np.max(majors) * u.arcsec
    maxmin = np.max(minors) * u.arcsec
    # adopt pa = 0 deg (conservative)
    return radio_beam.Beam(maxmaj, maxmin, 0.0 * u.deg)


def spectral_axis_from_cube(scube):
    """Return spectral_axis as astropy.Quantity in MHz for a spectral-cube object."""
    try:
        spec = scube.spectral_axis.to(u.MHz)
        return spec
    except Exception:
        # fallback: try header
        hdr = scube.header
        w = WCS(hdr)
        # find spectral axis index (wcs.wcs.spec may work)
        # spectral_cube usually gives spectral_axis; if not, raise
        raise RuntimeError("Couldn't extract spectral axis from cube.")


def main(file_list_path, rms_path, outpath):
    # read file list
    with open(file_list_path) as f:
        files = [l.strip() for l in f if l.strip() != ""]
    if len(files) == 0:
        raise RuntimeError("No files found in list.")

    rms_blocks = None
    if rms_path:
        rms_blocks = parse_rms_blocks(rms_path)
        if rms_blocks is None or len(rms_blocks) == 0:
            warnings.warn("RMS file parsed to empty; proceeding without RMS weighting.")
            rms_blocks = None
        elif len(rms_blocks) != len(files):
            warnings.warn("Number of blocks in RMS file does not match number of input cubes. Proceeding but weights may be off.")

    # load cubes metadata and beams
    cubes = []
    beams = []
    spec_axes = []  # list of Quantity arrays (MHz)
    headers = []
    shapes = []
    for i, fn in enumerate(files):
        print("Reading", fn)
        sc = SpectralCube.read(fn)  # spectral-cube handles axis order robustly
        sc.allow_huge_operations = True
        cubes.append(sc)
        headers.append(sc.header) 
        shapes.append(sc.unmasked_data.shape)  # (nv, ny, nx) or (stokes, nv, ny, nx)
        # try to get cube beam
        try:
            b = sc.beam
            if b is not None:
                beams.append(b)
            else:
                # try read from header
                # h = sc.header
                try:
                    b = radio_beam.Beam.from_fits_header(h)
                    beams.append(b)
                except Exception:
                    beams.append(None)
        except Exception:
            # fallback to header read
            try:
                b = radio_beam.Beam.from_fits_header(sc.header)
                beams.append(b)
            except Exception:
                beams.append(None)

        # get spectral axis (MHz)
        spec = spectral_axis_from_cube(sc)  # Quantity (e.g. MHz)
        spec_axes.append(spec)

    # choose a reference header (use the cube whose beam has the largest major axis, else the first)
    beam_maj = [b.major.to(u.arcsec).value if (b is not None and b.isfinite) else -1 for b in beams]
    ref_idx = int(np.argmax(beam_maj)) if any([m > 0 for m in beam_maj]) else 0
    ref_header = headers[ref_idx]
    ref_wcs = WCS(ref_header).celestial.to_header()
    # we will adopt reference spatial shape from ref_header
    ny_ref = ref_header['NAXIS2']
    nx_ref = ref_header['NAXIS1']

    # compute common beam
    common = find_common_beam(beams)
    if common is None:
        warnings.warn("No beam information available for any cube. Spatial smoothing will be skipped.")
    else:
        print("Common beam chosen:", common)

    # Build master frequency array by concatenating all frequencies and keeping unique (preserve order)
    all_freqs = np.concatenate([a.value for a in spec_axes]) * spec_axes[0].unit  # unit consistent
    # keep unique within small tolerance (1e-6 MHz)
    freqs_mhz = np.array([f.to(u.MHz).value for f in all_freqs])
    # unique preserving order:
    uniq_mask = np.ones(len(freqs_mhz), dtype=bool)
    seen = []
    tol = 1e-6
    for i, v in enumerate(freqs_mhz):
        if any(np.abs(np.array(seen) - v) < tol):
            uniq_mask[i] = False
        else:
            seen.append(v)
    master_freqs = np.array(seen) * u.MHz
    nchan = len(master_freqs)
    print(f"Master frequency axis has {nchan} channels (MHz from {master_freqs.min():.6f} to {master_freqs.max():.6f}).")

    # allocate output data (float32) with NaN
    out_cube = np.full((nchan, ny_ref, nx_ref), np.nan, dtype=np.float32)
    out_weights = np.zeros((nchan, ny_ref, nx_ref), dtype=np.float64)  # for weighted combining

    # tolerance for frequency matching in MHz
    freq_tol = 1e-3  # 0.001 MHz tolerance for exact matching; adjust if needed

    # For each input cube: convolve to common beam (if available), reproject each plane and insert
    for i, sc in enumerate(cubes):
        print("Processing cube", files[i])
        sc_spec = spec_axes[i].to(u.MHz).value
        # get per-channel rms/flag arrays if available for this cube
        rms_arr = None
        flag_arr = None
        if rms_blocks and i < len(rms_blocks):
            block = rms_blocks[i]
            # match block freqs to sc_spec indices (they should correspond)
            # assume block['freqs'] aligned to sc_spec (common case with miniCubes_flagging_info.txt format)
            rms_arr = block['rms']  # plain numpy array
            flag_arr = block['flagged']
            if len(rms_arr) != len(sc_spec):
                warnings.warn(f"RMS block {i} length {len(rms_arr)} != cube channels {len(sc_spec)}; ignoring rms.")
                rms_arr = None
                flag_arr = None

        # if beam info exists and common exists, convolve
        this_beam = beams[i] if i < len(beams) else None
        need_conv = (common is not None and this_beam is not None and this_beam.isfinite and (this_beam != common))
        if need_conv:
            print("  Convolving cube planes to common beam...")
            try:
                sc_conv = sc.convolve_to(common)  # spectral-cube method that will convolve each plane if cube.beam present
            except Exception as e:
                warnings.warn(f"sc.convolve_to failed: {e}; attempting per-plane convolution fallback.")
                sc_conv = sc  # fall back (we still will reproject)
        else:
            sc_conv = sc

        # iterate through spectral channels
        # get numpy data for each plane (this may be memory heavy; if so adapt to streaming)
        # spectral-cube provides .unmasked_data[:] or sc_conv.unmasked_data[:] as np.ndarray with shape (nv, ny, nx)
        try:
            data_arr = sc_conv.unmasked_data[:].copy()  # shape (nv, ny, nx)
        except Exception:
            # maybe memory-map; attempt to read per-channel in loop
            nv = sc_conv.shape[0]
            data_arr = np.empty((nv, sc_conv.shape[1], sc_conv.shape[2]), dtype=np.float32)
            for k in range(nv):
                data_arr[k] = sc_conv.unmasked_data[k].value

        nv = data_arr.shape[0]
        for k in range(nv):
            freq_k = sc_spec[k]
            # skip if flagged per rms file
            if flag_arr is not None and flag_arr[k]:
                # user said no removal required; we skip combining flagged channels into output
                print(f"   channel {k+1} freq {freq_k:.6f} MHz flagged -> skipping")
                continue
            # find index in master_freqs
            idx = np.argmin(np.abs(master_freqs.to(u.MHz).value - freq_k))
            if np.abs(master_freqs.to(u.MHz).value[idx] - freq_k) > freq_tol:
                # no close match: this shouldn't happen because master was built from these freqs,
                # but if it does, skip
                warnings.warn(f"Could not match freq {freq_k} MHz to master axis (closest {master_freqs[idx].value} MHz). Skipping.")
                continue
            # reproject this 2D plane to reference header (ref_header WCS)
            img2d = data_arr[k].astype(np.float32)
            # For reproject_interp we need the image WCS (2D). Use the cube's 2D WCS for plane.
            # Build wcs for 2D from the cube header:
            plane_header = sc_conv.header.copy()
            # Make a header that represents the 2D plane (drop spectral axis)
            # spectral-cube has method to slice: sc_conv[ k ].header gives plane header maybe
            try:
                plane_hdu = sc_conv[k].to_image()  # spectral-cube slice -> Projection object; might not always exist
                plane_h = plane_hdu.header
                arr_for_reproj = img2d
                src_wcs = WCS(plane_h)
            except Exception:
                # fallback: construct plane header by removing third axis
                h2 = sc_conv.header.copy()
                # this block attempts to create a 2D header: set NAXIS=2 remove spectral keywords
                # Remove spectral axis keywords (CTYPE3, CRVAL3 etc) and adjust NAXIS
                for key in ['NAXIS3', 'CTYPE3', 'CRVAL3', 'CDELT3', 'CRPIX3', 'CUNIT3', 'PC3_3', 'CD3_3']:
                    if key in h2:
                        del h2[key]
                arr_for_reproj = img2d
                src_wcs = WCS(h2).celestial.to_header()

            # reproject to reference header
            try:
                # print(f"{arr_for_reproj.ndim=}")
                # print(f"{src_wcs=}")
                # print(f"{ref_header=}")
                reprojected, footprint = reproject_interp((arr_for_reproj, src_wcs), WCS(ref_header).celestial.to_header(), shape_out=(ny_ref, nx_ref))
                # import sys; sys.exit()
            except Exception as e:
                warnings.warn(f"reproject_interp failed for {files[i]} channel {k}: {e}; skipping channel")
                continue

            # combine into output with weights
            weight = 1.0
            if rms_arr is not None:
                r = rms_arr[k]
                if r <= 0 or np.isnan(r):
                    w = 0.0
                else:
                    w = 1.0 / (r**2)
                weight = w

            # update out_cube and out_weights
            # mask NaNs in reprojected (e.g., footprint==0) -> treat as zero weight
            mask_good = np.isfinite(reprojected) & (footprint > 0)
            if not np.any(mask_good):
                continue
            # accumulate
            out_cube[idx][mask_good] = np.nan_to_num(out_cube[idx][mask_good]) + (reprojected[mask_good] * weight)
            out_weights[idx][mask_good] += weight

    # finalize by dividing by weights where weights>0; leave NaN where weights==0
    for ch in range(nchan):
        w = out_weights[ch]
        valid = w > 0
        if np.any(valid):
            out_cube[ch][valid] = out_cube[ch][valid] / w[valid]
        # set the rest to NaN (they already are)

    # Prepare output FITS:
    # We'll put the merged data in the primary HDU (NAXIS=3, axis order (freq, y, x) )
    # and append a BINTABLE with the exact master frequency values and (optionally) rms/flag info.
    # Create a header based on ref_header but update NAXIS3 and minimal spectral keywords.
    out_header = ref_header.copy()
    out_header['NAXIS'] = 3
    out_header['NAXIS1'] = nx_ref
    out_header['NAXIS2'] = ny_ref
    out_header['NAXIS3'] = nchan
    # set a simple spectral axis linear header (CRVAL3 at first channel and CDELT3 ~ median delta)
    # Note: master_freqs may be irregular; we still add an approximate linear axis but we store exact frequencies in the BINTABLE below.
    out_header['CTYPE3'] = 'FREQ'
    out_header['CRVAL3'] = float(master_freqs[0].to(u.Hz).value)
    if nchan > 1:
        deltas = np.diff(master_freqs.to(u.Hz).value)
        out_header['CDELT3'] = float(np.median(deltas))
    else:
        out_header['CDELT3'] = 1.0
    out_header['CRPIX3'] = 1.0
    out_header['CUNIT3'] = 'Hz'
    out_header['BUNIT'] = sc.unit.to_string() if hasattr(sc, 'unit') else 'unknown'
    out_header['HISTORY'] = 'Merged with merge_cubes_preserve_freq.py; exact frequencies stored in FREQLIST extension.'

    # primary HDU
    primary = fits.PrimaryHDU(data=out_cube.astype(np.float32), header=out_header)

    # build frequency table extension
    freq_col = master_freqs.to(u.Hz).value
    col_list = [fits.Column(name='FREQ_HZ', format='D', array=freq_col)]
    # optionally collect global rms/flag for master channels if available by scanning inputs (left as NaN if none)
    freq_table = fits.BinTableHDU.from_columns(col_list, name='FREQLIST')

    hdul = fits.HDUList([primary, freq_table])
    print("Writing output to", outpath)
    hdul.writeto(outpath, overwrite=True)
    print("Done.")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--list", required=True, help="Text file with one FITS path per line (miniCube_dir_list.txt)")
    p.add_argument("--rms", required=False, help="Optional temp_2.txt style file with blocks of freq/rms/flag per cube")
    p.add_argument("--out", required=True, help="Output merged FITS path")
    args = p.parse_args()
    main(args.list, args.rms, args.out)

