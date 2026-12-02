#!/usr/bin/env python3
import numpy as np
from astropy.io import fits
import glob
import os
import argparse

def main():
    parser = argparse.ArgumentParser(
        description="Combine individual FITS files into a 4D cube with WCS frequency table."
    )
    parser.add_argument(
        "fits_dir",
        type=str,
        help="Path to directory containing individual FITS files (e.g. 'FITS_files_common_beam')."
    )
    parser.add_argument(
        "-o", "--output",
        default="combined_cube.fits",
        help="Output filename for the combined 4D cube (default: combined_cube.fits)"
    )
    parser.add_argument(
        "-cw", "--chanwidth",
        type=float,
        help="Channel width used by FROCC when averaging over bandwidths."
    )
    args = parser.parse_args()

    fits_files = sorted(glob.glob(os.path.join(args.fits_dir, "*.fits")))
    if not fits_files:
        raise FileNotFoundError(f"No FITS files found in directory: {args.fits_dir}")

    data_list, freqs, restfreqs = [], [], []

    for fname in fits_files:
        with fits.open(fname) as hdul:
            hdr = hdul[0].header
            data_list.append(hdul[0].data)
            freqs.append(hdr.get("CRVAL3"))
            restfreqs.append(hdr.get("RESTFRQ", np.nan))

    freqs = np.array(freqs)
    restfreqs = np.array(restfreqs)
    sort_idx = np.argsort(freqs)
    freqs = freqs[sort_idx]
    data_list = [data_list[i] for i in sort_idx]
    restfreqs = restfreqs[sort_idx]

    cube_data = np.concatenate(data_list, axis=1)  # (stokes, n_freqs, dec, ra)

    with fits.open(fits_files[0]) as hdul:
        header = hdul[0].header.copy()

    header["NAXIS"]  = 4
    header["NAXIS1"] = cube_data.shape[3]
    header["NAXIS2"] = cube_data.shape[2]
    header["NAXIS3"] = cube_data.shape[1]
    header["NAXIS4"] = cube_data.shape[0]
    header["CTYPE1"] = "RA---TAN"
    header["CTYPE2"] = "DEC--TAN"
    header["CTYPE3"] = "FREQ-LSR"
    header["CUNIT3"] = "Hz"
    header["WCSAXES"] = 4
    header["CRPIX3"] = 1.0
    header["CRVAL3"] = freqs[0]
    header["CDELT3"] = args.chanwidth or (freqs[1] - freqs[0])
    header["PV3_1"]  = 1.0

    if np.allclose(restfreqs, restfreqs[0], equal_nan=True):
        header["RESTFRQ"] = float(restfreqs[0])

    col = fits.Column(name="FREQ", array=freqs, format="D", unit="Hz")
    freq_table = fits.BinTableHDU.from_columns([col], name="FREQS")

    primary_hdu = fits.PrimaryHDU(data=cube_data, header=header)
    hdul_out = fits.HDUList([primary_hdu, freq_table])
    hdul_out.writeto(args.output, overwrite=True)

    print(f"✅ 4D cube created and saved as: {args.output}")
    print(f"   Contains {len(freqs)} frequency slices")
    print(f"   Frequency range: {freqs[0]/1e9:.3f}–{freqs[-1]/1e9:.3f} GHz")

if __name__ == "__main__":
    main()

