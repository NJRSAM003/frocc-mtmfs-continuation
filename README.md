# frocc-mtmfs-continuation (`processFROCC`)

> **Stokes cube building made simple**: FROCC + an `mtmfs` continuation, driven by one config file.

> **Credit.** The cube-generation pipeline itself is **FROCC** (Fast RadiO Cube Creation) by **Lennart Heino** (IDIA, Cape Town): <https://github.com/idia-astro/frocc>. This repository is **not** a new pipeline and does not replace FROCC. It wraps FROCC (the `meerkat-pol` command on ilifu) and adds the follow-on steps needed when imaging with the CASA `mtmfs` deconvolver. **Please cite FROCC** for the cube generation.

## Why this exists

FROCC submits a fixed chain of SLURM jobs (split, `tclean`, cube building, flagging, averaging, reporting, clean-up). That chain assumes a single-term deconvolver such as Clark, which writes one `.image` per channel. With `mtmfs`, `tclean` writes per-Taylor-term images (`.image.tt0`, `.tt1`, ...), so only FROCC's first two jobs still work. `processFROCC` runs exactly those two FROCC jobs per spectral window and then does the rest itself.

## What it does

Per spectral window (each in its own `processing/spwNN_<lo>-<hi>/` folder):

| Stage | What happens |
|---|---|
| `frocc`  | FROCC `cube_split` + `cube_tclean` with `mtmfs` (one image per output channel) |
| `smooth` | Smooth every channel to the window's largest beam and export to FITS |
| `cube`   | Stack the channels into a 4D cube (RA, Dec, frequency, Stokes) |
| `flag`   | Iterative outlier rejection (IOR): cubic fit to the Stokes V RMS per channel, flag channels > 5 MAD away (after a 10 MAD prefilter) |
| `stokes` | Split the flagged cube into Stokes I/Q/U/V cubes |

Then, once every window is done:

| Stage | What happens |
|---|---|
| `collect` | Gather the per-window cubes and IOR statistics; write `frequency.dat` (unflagged channels, Hz) |
| `merge`   | Convolve every window to one common beam and merge into full-band Stokes I/Q/U cubes |

All jobs are chained with SLURM dependencies; a failure stops everything downstream of it. If any window cannot be set up, `collect`/`merge` are not submitted, so a partial band is never merged.

## Quick start (on ilifu)

**1. Clone and install**

```bash
git clone https://github.com/NJRSAM003/frocc-mtmfs-continuation.git ~/frocc-mtmfs-continuation
cd ~/frocc-mtmfs-continuation && ./setup.sh && source ~/.bashrc
processFROCC --help
```

The continuation jobs need a Python venv with the packages in [`requirements.txt`](requirements.txt) (`casatools`, `casatasks`, `astropy`, `spectral-cube`, `radio-beam`, `reproject`, ...). FROCC itself runs from Lennart Heino's installation on ilifu (`/users/lennart/software/sourcePipeline.sh`).

**2. BUILD a config** from the folder holding your calibrated MSs (processMeerKAT output with a `SUBMSS/` subfolder):

```bash
cd /idia/projects/<project>/<workdir>
processFROCC -B -M /path/to/<ms_folder> --python-env ~/myvenvs/<venv>/bin/activate
```

This only writes `myconfig.txt`. The spectral windows, field name and SLURM account are detected for you. Open it and review the values (imaging settings, resources, which windows to run).

**3. RUN**

```bash
processFROCC -R myconfig.txt -s     # set up the workdir and submit
```

(Without `-s`, submit later with `./submit_pipeline.sh`.)

**4. Monitor / cancel**

```bash
./fullSummary            # per-window progress and job states (--watch to refresh)
./killJobs               # cancel every job this run submitted
```

## Outputs

```
<workdir>/
├── myconfig.txt
├── processing/spw01_880-933/ ...       FROCC images, FITS_files_common_beam/, <cube>_4D_cube.fits, ior_out/
├── miniCube_Stokes{I,Q,U}_dir_list.txt
├── miniCubes_flagging_info.txt          per-channel frequency, RMS and flag for every window
├── frequency.dat                        unflagged channel frequencies (Hz), e.g. for RM-Tools
└── <cube>_Stokes{I,Q,U}_merged.fits     full-band cubes at one common beam
```

## Config sections

| Section | Purpose |
|---|---|
| `[data]` | MS folder, field, spectral windows to run, output name |
| `[frocc]` | Imaging settings written into each window's FROCC config (`bandwidth`, `niter`, `threshold`, `imsize`, `robust`, ...; `extra` for any other key) |
| `[postprocess]` | IOR thresholds, which Stokes to merge, whether to delete FROCC's split MSs |
| `[env]` | The venv for the continuation scripts |
| `[slurm]` | Account, partition and per-stage time/memory/CPUs |
| `[run]` | Which stages to run (drop finished stages to redo only part of the chain) |

See [`default_config.txt`](default_config.txt) for every option. Re-run `processFROCC -R` after editing the config.

## Status

Tested here with stand-ins for SLURM and FROCC (job chain, FROCC config edits) and on synthetic data (smoothing, cube building, flagging, Stokes split, collect, merge). It has **not yet had a full run on ilifu**; expect rough edges.

## Credits

- **[FROCC](https://github.com/idia-astro/frocc) by Lennart Heino (IDIA)**: all of the measurement-set splitting and per-channel imaging. This repository only wraps it.
- IDIA's **[processMeerKAT](https://github.com/idia-astro/pipelines)**: the config-file and job-orchestration design this follows.
