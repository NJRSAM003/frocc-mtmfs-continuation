#!/usr/bin/env python3
"""
Smooth every FROCC channel image (*.image.tt0) of one spectral window to the
largest beam among them and export the results to FITS.

This is the single-script form of the original Process_Images.sh chain
(checking_beam_info.py -> get_largest_beam.py -> smooth_image.py ->
force_beam_into_header.py), with the same behaviour:
  * the target is the beam with the largest area (pi*bmaj*bmin / 4ln2),
  * each image is smoothed with imsmooth(kernel='gauss', targetres=True),
  * if CASA refuses because an image already has (nearly) the target beam
    ("Unable to reach target resolution" / "axialRatio"), the image is copied
    unchanged and the target beam is written into its header instead,
  * the result is exported to FITS in --outdir.

    smooth_to_common_beam.py --input images --outdir FITS_files_common_beam
"""
import argparse
import glob
import math
import os
import shutil
import sys

from casatools import image, quanta
from casatasks import imsmooth, exportfits

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--input", required=True, help="Folder with the CASA *.image.tt0 images")
p.add_argument("--outdir", default="FITS_files_common_beam", help="Output folder for the smoothed FITS images")
p.add_argument("--beam-report", default="beam_check_output.txt", help="Where to write the per-image beams")
a = p.parse_args()

ia, qa = image(), quanta()
imgs = sorted(glob.glob(os.path.join(a.input, "*.image.tt0")))
if not imgs:
    sys.exit(f"ERROR: no *.image.tt0 images in {a.input}")


def beam_of(path):
    ia.open(path)
    rb = ia.restoringbeam()
    ia.close()
    if "beams" in rb:                       # per-plane beams: take channel 0, Stokes I
        rb = rb["beams"].get("*0", {}).get("*0", {})
    if not all(k in rb for k in ("major", "minor", "positionangle")):
        return None
    return (qa.convert(rb["major"], "arcsec")["value"],
            qa.convert(rb["minor"], "arcsec")["value"],
            qa.convert(rb["positionangle"], "deg")["value"])


beams = {}
with open(a.beam_report, "w") as rep:
    for im in imgs:
        b = beam_of(im)
        beams[im] = b
        rep.write(f"{os.path.basename(im)}\t" + ("NO BEAM" if b is None else
                  f"major: {b[0]} arcsec\tminor: {b[1]} arcsec\tpositionangle: {b[2]} deg") + "\n")
missing = [os.path.basename(k) for k, v in beams.items() if v is None]
if missing:
    sys.exit(f"ERROR: {len(missing)} image(s) have no restoring beam (e.g. {missing[0]}); "
             f"see {a.beam_report}")

maj, mnr, pa = max(beams.values(), key=lambda b: math.pi * b[0] * b[1] / (4 * math.log(2)))
target = (f"{maj}arcsec", f"{mnr}arcsec", f"{pa}deg")
print(f"Largest beam of {len(imgs)} images: {target}")

os.makedirs(a.outdir, exist_ok=True)
tmpdir = a.outdir.rstrip("/") + "_tmp_im"
os.makedirs(tmpdir, exist_ok=True)

for im in imgs:
    stem = os.path.basename(im).replace(".image", "").replace(".tt0", "").replace("~", "_")
    casa_out = os.path.join(tmpdir, stem + "_smoothed.im")
    fits_out = os.path.join(a.outdir, f"{stem}_{target[0]}_{target[1]}_{target[2]}.fits")
    try:
        imsmooth(imagename=im, kernel="gauss", major=target[0], minor=target[1], pa=target[2],
                 targetres=True, outfile=casa_out, overwrite=True)
    except RuntimeError as e:
        msg = str(e)
        if "Unable to reach target resolution" not in msg and "axialRatio" not in msg:
            raise
        print(f"  {stem}: already at (or beyond) the target beam; copying and setting the beam instead")
        if os.path.exists(casa_out):
            shutil.rmtree(casa_out)
        shutil.copytree(im, casa_out)
        ia.open(casa_out)
        ia.setrestoringbeam(major=target[0], minor=target[1], pa=target[2])
        ia.done()
    exportfits(imagename=casa_out, fitsimage=fits_out, overwrite=True)
    shutil.rmtree(casa_out, ignore_errors=True)
    print(f"  {stem} -> {fits_out}")

shutil.rmtree(tmpdir, ignore_errors=True)
print(f"Done: {len(imgs)} FITS images in {a.outdir}")
