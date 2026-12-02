#!/usr/bin/env python3
"""
Gather the per-spectral-window results for the final merge. Replaces the
hand-made miniCube_Stokes*_dir_list.txt / miniCubes_flagging_info.txt and the
convert_miniCubes_flagging_info_to_freq_file_for_CIRADA.sh step.

    collect_chunks.py --cube-name TARGET --stokes I Q U --chunks processing/spw01_880-933 processing/spw02_960-1010 ...

Writes, in the current folder:
  miniCube_Stokes<S>_dir_list.txt   one flagged per-window Stokes cube per line (window order)
  miniCubes_flagging_info.txt       the windows' IOR .stats.txt blocks, concatenated in the same order
  frequency.dat                     unflagged channel frequencies in Hz (input for RM-Tools)
"""
import argparse
import os
import sys

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--chunks", nargs="+", required=True, help="Per-window processing folders, in frequency order")
p.add_argument("--cube-name", required=True)
p.add_argument("--stokes", nargs="+", default=["I", "Q", "U"])
a = p.parse_args()

base = f"{a.cube_name}_4D_cube"
problems, stats_blocks = [], []
lists = {s: [] for s in a.stokes}
for ch in a.chunks:
    stats = os.path.join(ch, "ior_out", base + ".stats.txt")
    if not os.path.exists(stats):
        problems.append(f"missing {stats}")
    else:
        with open(stats) as f:
            stats_blocks.append(f.read().strip() + "\n")
    for s in a.stokes:
        cube = os.path.join(ch, "ior_out", f"{base}_flagged_Stokes{s}.fits")
        if not os.path.exists(cube):
            problems.append(f"missing {cube}")
        lists[s].append(os.path.abspath(cube))
if problems:
    sys.exit("ERROR: not every spectral window finished:\n  " + "\n  ".join(problems))

for s, files in lists.items():
    with open(f"miniCube_Stokes{s}_dir_list.txt", "w") as f:
        f.write("\n".join(files) + "\n")
with open("miniCubes_flagging_info.txt", "w") as f:
    f.write("".join(stats_blocks))

n_kept = n_all = 0
with open("frequency.dat", "w") as out:
    for block in stats_blocks:
        for line in block.splitlines():
            parts = line.split()
            if not parts or parts[0].startswith("#") or len(parts) < 4:
                continue
            n_all += 1
            if parts[3].lower() in ("false", "0", "f"):
                n_kept += 1
                out.write(f"{float(parts[1]) * 1e6:.6e}\n")
print(f"{len(a.chunks)} windows: {n_kept} of {n_all} channels kept after flagging; "
      f"wrote frequency.dat, miniCubes_flagging_info.txt and {len(lists)} Stokes lists")
