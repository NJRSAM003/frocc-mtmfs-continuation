#!/usr/bin/env python3
import numpy as np
from astropy.io import fits
import os
import argparse

def main():
    parser = argparse.ArgumentParser(
        description="Split a 4D FITS cube into individual Stokes cubes."
    )
    parser.add_argument(
        "cube_file",
        type=str,
        help="Path to the 4D FITS cube to split (e.g. combined_cube.fits)."
    )
    args = parser.parse_args()

    with fits.open(args.cube_file) as hdul:
        cube_data = hdul[0].data
        header = hdul[0].header.copy()

    stokes_labels = ["I", "Q", "U", "V"]
    n_stokes = cube_data.shape[0]

    for i in range(n_stokes):
        stoke_label = stokes_labels[i] if i < len(stokes_labels) else f"Stokes{i+1}"
        stoke_data = cube_data[i, :, :, :]  # (freq, dec, ra)
        stoke_header = header.copy()
        stoke_header["NAXIS"] = 3

        for key in ["NAXIS4", "CTYPE4", "CRPIX4", "CRVAL4", "CDELT4"]:
            if key in stoke_header:
                del stoke_header[key]

        stoke_filename = os.path.splitext(args.cube_file)[0] + f"_Stokes{stoke_label}.fits"
        fits.PrimaryHDU(data=stoke_data, header=stoke_header).writeto(stoke_filename, overwrite=True)
        print(f"💾 Saved individual Stokes cube: {stoke_filename}")

if __name__ == "__main__":
    main()
