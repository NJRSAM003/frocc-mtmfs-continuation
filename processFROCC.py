#!/usr/bin/env python3
"""
processFROCC - Stokes cube building made simple (FROCC + mtmfs continuation)

A config-driven wrapper, modelled on IDIA's processMeerKAT, that runs
FROCC (Fast RadiO Cube Creation, L. Heino, https://github.com/idia-astro/frocc)
with the mtmfs deconvolver on every spectral window, then the continuation
steps FROCC's own chain cannot do for mtmfs (common-beam smoothing, cube
building, IOR channel flagging, Stokes splitting) and finally merges all
windows into full-band Stokes I/Q/U cubes plus a frequency file.

  processFROCC -B -M /path/to/<ms_folder>       # BUILD: write myconfig.txt (review it)
  processFROCC -R myconfig.txt                  # RUN: set up the workdir and submit_pipeline.sh
  processFROCC -R myconfig.txt -s               # RUN and submit straight away
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
import config_parser  # noqa: E402

__version__ = "0.1.0"
TEMPLATES = ["set_frocc_config.py", "smooth_to_common_beam.py", "make_cube.py",
             "cube_ior_flagging.py", "split_stokes.py", "collect_chunks.py", "merge_cubes.py"]
FROCC_KEYS = {  # [frocc] key -> meerkat-pol config key, and how to write its value
    "bandwidth": ("outputChanBandwidth", "raw"), "deconvolver": ("deconvolver", "raw"),
    "datacolumn": ("datacolumn", "squote"), "niter": ("niter", "raw"), "threshold": ("threshold", "raw"),
    "imsize": ("imsize", "raw"), "cell": ("cell", "raw"), "wprojplanes": ("wprojplanes", "raw"),
    "robust": ("robust", "raw"), "stokes": ("stokes", "dquote"), "restoringbeam": ("restoringbeam", "squote"),
}

BANNER = r"""
==================================================================
                                      _____ ____   ___   ____ ____
  _ __  _ __ ___   ___ ___  ___ ___  |  ___|  _ \ / _ \ / ___/ ___|
 | '_ \| '__/ _ \ / __/ _ \/ __/ __| | |_  | |_) | | | | |  | |
 | |_) | | | (_) | (_|  __/\__ \__ \ |  _| |  _ <| |_| | |__| |___
 | .__/|_|  \___/ \___\___||___/___/ |_|   |_| \_\\___/ \____\____|
 |_|
  processFROCC - Stokes cube building made simple
  (FROCC by L. Heino + mtmfs continuation)
==================================================================
"""


def info(msg):
    print(f"[processFROCC] {msg}", flush=True)


def fail(msg):
    print(f"[processFROCC] ERROR: {msg}", file=sys.stderr, flush=True)
    sys.exit(1)


# ---------------------------------------------------------------- BUILD helpers
def find_ms(ms_dir):
    """All MS directories in <ms_dir>/SUBMSS (processMeerKAT layout) or <ms_dir> itself."""
    out = []
    for d in (os.path.join(ms_dir, "SUBMSS"), ms_dir):
        if os.path.isdir(d):
            out += [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.endswith(".ms")]
        if out:
            break
    return out


def detect_spws(ms_list):
    """Unique 'lo-hi' MHz ranges from names like ...l0.880~933MHz.TARGET.mms.0002.ms."""
    found = set()
    for m in ms_list:
        r = re.search(r"(?:^|[._])(\d+(?:\.\d+)?)~(\d+(?:\.\d+)?)MHz", os.path.basename(m))
        if r:
            found.add((float(r.group(1)), r.group(1), r.group(2)))
    return [f"{lo}-{hi}" for _, lo, hi in sorted(found)]


def detect_field(ms_list):
    for m in ms_list:
        r = re.search(r"MHz\.([^.]+)\.m?ms", os.path.basename(m))
        if r:
            return r.group(1)
    return ""


def default_account():
    """First SLURM account associated with this user (empty if sacctmgr is unavailable)."""
    try:
        out = subprocess.run(["sacctmgr", "-nP", "show", "assoc", f"user={os.environ.get('USER', '')}",
                              "format=account"], capture_output=True, text=True, timeout=30).stdout
        accts = [a.strip() for a in out.splitlines() if a.strip()]
        return accts[0] if accts else ""
    except Exception:
        return ""


def build(args, workdir):
    ms_dir = os.path.abspath(args.ms_dir)
    if not os.path.isdir(ms_dir):
        fail(f"-M {args.ms_dir}: folder not found")
    ms = find_ms(ms_dir)
    if not ms:
        fail(f"no *.ms found in {ms_dir}/SUBMSS or {ms_dir}")
    spws = [s.strip() for s in args.spw.split(",")] if args.spw else detect_spws(ms)
    if not spws:
        fail("could not detect spectral windows from the MS names; pass them with --spw '880-933,960-1010'")
    field = args.field or detect_field(ms)
    cfg = os.path.join(workdir, args.config)
    if os.path.exists(cfg) and not args.overwrite:
        fail(f"{cfg} already exists (use --overwrite to replace it)")
    shutil.copy(os.path.join(HERE, "default_config.txt"), cfg)
    upd = {"data": {"ms_dir": ms_dir, "field": field, "spw_ranges": spws, "cube_name": field or "cube"},
           "slurm": {"account": args.account or default_account()},
           "env": {"python_env": args.python_env or ""}}
    if args.bandwidth:
        upd["frocc"] = {"bandwidth": float(args.bandwidth)}
    config_parser.update_config(cfg, upd)
    info(f"Found {len(ms)} MS in {ms_dir}")
    info(f"Field: {field or '(not detected)'};  {len(spws)} spectral windows: {', '.join(spws)}")
    if not upd["slurm"]["account"]:
        info("WARNING: no SLURM account detected; set [slurm] account in the config")
    if not upd["env"]["python_env"]:
        info("WARNING: set [env] python_env to your venv's activate script before running")
    return cfg


# ---------------------------------------------------------------- RUN helpers
def frocc_settings(t):
    """meerkat-pol config key -> value text, as source_code.sh used to sed them in."""
    f, out = t["frocc"], {}
    for key, (fkey, style) in FROCC_KEYS.items():
        v = f.get(key, "")
        if v == "" or v is None:
            continue
        if isinstance(v, float) and v.is_integer():
            v = int(v)                      # 3e6 -> 3000000, not 3000000.0
        out[fkey] = {"raw": str(v), "squote": f"'{v}'", "dquote": f'"{v}"'}[style]
    out["runScripts"] = '["cube_split.py", "cube_tclean.py"]'   # the rest are mtmfs-incompatible
    for k, v in (f.get("extra") or {}).items():
        out[k] = str(v)
    out["__account__"] = t["slurm"]["account"]
    return out


def sbatch_header(name, t, kind, extra=""):
    s = t["slurm"]
    return (f"#!/bin/bash\n#SBATCH --job-name={name}\n#SBATCH --nodes=1\n#SBATCH --ntasks-per-node=1\n"
            f"#SBATCH --cpus-per-task={s.get(kind + '_cpus') or 4}\n#SBATCH --mem={s.get(kind + '_mem') or 64}GB\n"
            f"#SBATCH --time={s.get(kind + '_time') or '05:00:00'}\n#SBATCH --partition={s.get('partition') or 'Main'}\n"
            f"#SBATCH --account={s['account']}\n#SBATCH --output=logs/%x-%j.out\n#SBATCH --error=logs/%x-%j.err\n{extra}")


ORCHESTRATOR = r"""#!/bin/bash
#SBATCH --job-name=pF_orchestrate
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16GB
#SBATCH --time=06:00:00
#SBATCH --partition=__PARTITION__
#SBATCH --account=__ACCOUNT__
#SBATCH --output=logs/orchestrate-%j.out
#SBATCH --error=logs/orchestrate-%j.err
#
# processFROCC orchestrator (generated __DATE__ from __CONFIG__).
# Runs on a compute node: sets up FROCC in every spectral-window folder and
# submits the whole dependency chain. Re-generate with `processFROCC -R` after
# editing the config rather than editing this file.

set -uo pipefail
WORKDIR="__WORKDIR__"
SCRIPTS="$WORKDIR/scripts"
MS_DIR="__MS_DIR__"
CUBE="__CUBE__"
BANDWIDTH="__BANDWIDTH__"
FROCC_ENV="__FROCC_ENV__"
PY_ENV="__PY_ENV__"
STAGES=" __STAGES__ "
SPW_RANGES=(__SPWS__)
MERGE_STOKES=(__MERGE_STOKES__)
JOBS="$WORKDIR/jobids.txt"
cd "$WORKDIR"

stage_on () { case "$STAGES" in *" $1 "*) return 0 ;; *) return 1 ;; esac; }
py ()       { ( set +u; source "$PY_ENV" && python3 "$@" ); }
frocc ()    { ( set +u; source "$FROCC_ENV" && export SINGULARITYENV_PYTHONPATH="${PYTHONPATH:-}:\$PYTHONPATH" && meerkat-pol "$@" ); }
submit ()   {   # submit <afterok-ids or ''> <file.sbatch>  -> prints the job id
    local out
    if [ -n "$1" ]; then out=$(sbatch --parsable --kill-on-invalid-dep=yes --dependency=afterok:"$1" "$2")
    else out=$(sbatch --parsable "$2"); fi || return 1
    echo "${out%%;*} $(basename "$2" .sbatch) $(pwd)" >> "$JOBS"
    echo "${out%%;*}"
}
job ()      {   # job <name> <kind> <commands>  -> writes <name>.sbatch in the current folder
    { __HEADER_FN__
      echo "set -eo pipefail"
      echo "cd \"$(pwd)\""
      echo "source \"$PY_ENV\""
      echo "$3"; } > "$1.sbatch"
}

echo "processFROCC orchestrator on $(hostname) at $(date)"
echo "Stages: $STAGES"
CHUNK_DIRS=(); CHUNK_IDS=(); FAILED=()
i=0
for RANGE in "${SPW_RANGES[@]}"; do
    i=$((i + 1)); lo=${RANGE%-*}; hi=${RANGE#*-}
    D="$WORKDIR/processing/$(printf 'spw%02d_%s' "$i" "$RANGE")"
    mkdir -p "$D/logs"; cd "$D"
    echo ""; echo "=== Spectral window $i: $RANGE MHz -> $D"
    prev=""

    if stage_on frocc; then
        shopt -s nullglob
        MS=( "$MS_DIR"/SUBMSS/*"${lo}~${hi}MHz"*.ms )
        [ ${#MS[@]} -eq 0 ] && MS=( "$MS_DIR"/*"${lo}~${hi}MHz"*.ms )
        shopt -u nullglob
        if [ ${#MS[@]} -eq 0 ]; then echo "  ERROR: no MS matching ${lo}~${hi}MHz"; FAILED+=("$RANGE"); continue; fi
        echo "  ${#MS[@]} MS files"
        frocc --createConfig --inputMS "${MS[0]}" > frocc_createConfig.log 2>&1 \
            || { echo "  ERROR: meerkat-pol --createConfig failed (frocc_createConfig.log)"; FAILED+=("$RANGE"); continue; }
        py "$SCRIPTS/set_frocc_config.py" config meerkat-pol_default_config.txt \
            --settings "$WORKDIR/frocc_settings.json" --ms "${MS[@]}" --freq-range "$RANGE" \
            || { echo "  ERROR: could not edit meerkat-pol_default_config.txt"; FAILED+=("$RANGE"); continue; }
        frocc --createScripts > frocc_createScripts.log 2>&1 \
            || { echo "  ERROR: meerkat-pol --createScripts failed (frocc_createScripts.log)"; FAILED+=("$RANGE"); continue; }
        py "$SCRIPTS/set_frocc_config.py" sbatch cube_split.sbatch  __SPLIT_RES__
        py "$SCRIPTS/set_frocc_config.py" sbatch cube_tclean.sbatch __TCLEAN_RES__
        START=$(frocc --start 2>&1); echo "$START" > meerkat_pol_start.out
        ids=( $(echo "$START" | sed -n 's/.*SLURMID: *\([0-9 ]*\).*/\1/p') )
        if [ ${#ids[@]} -lt 2 ]; then echo "  ERROR: FROCC did not submit split+tclean (meerkat_pol_start.out)"; FAILED+=("$RANGE"); continue; fi
        for id in "${ids[@]}"; do echo "$id frocc $D" >> "$JOBS"; done
        prev=${ids[$((${#ids[@]} - 1))]}
        echo "  FROCC cube_split/cube_tclean: ${ids[*]}"
    fi
    if stage_on smooth; then
        job "pF_smooth_$i" post "__CLEANUP_VIS__python3 \"$SCRIPTS\"/smooth_to_common_beam.py --input images --outdir FITS_files_common_beam"
        prev=$(submit "$prev" "pF_smooth_$i.sbatch") || { FAILED+=("$RANGE"); continue; }
    fi
    if stage_on cube; then
        job "pF_cube_$i" post "python3 \"$SCRIPTS\"/make_cube.py FITS_files_common_beam -o ${CUBE}_4D_cube.fits --chanwidth $BANDWIDTH"
        prev=$(submit "$prev" "pF_cube_$i.sbatch") || { FAILED+=("$RANGE"); continue; }
    fi
    if stage_on flag; then
        job "pF_flag_$i" post "python3 \"$SCRIPTS\"/cube_ior_flagging.py ${CUBE}_4D_cube.fits --outdir ior_out --pre-sigma __PRE_SIGMA__ --ior-sigma __IOR_SIGMA__"
        prev=$(submit "$prev" "pF_flag_$i.sbatch") || { FAILED+=("$RANGE"); continue; }
    fi
    if stage_on stokes; then
        job "pF_stokes_$i" post "python3 \"$SCRIPTS\"/split_stokes.py ior_out/${CUBE}_4D_cube_flagged.fits"
        prev=$(submit "$prev" "pF_stokes_$i.sbatch") || { FAILED+=("$RANGE"); continue; }
    fi
    CHUNK_DIRS+=("$D"); [ -n "$prev" ] && CHUNK_IDS+=("$prev")
    echo "  chain submitted (last job $prev)"
done
cd "$WORKDIR"

if [ ${#FAILED[@]} -gt 0 ]; then
    echo ""; echo "WARNING: spectral windows not submitted: ${FAILED[*]}"
    echo "The collect/merge stages are NOT submitted so that a partial band is never merged."
    echo "Fix the problem, drop finished stages from [run] stages if you like, and re-run."
    exit 1
fi

DEP=$(IFS=:; echo "${CHUNK_IDS[*]:-}")
if stage_on collect; then
    job pF_collect post "python3 \"$SCRIPTS\"/collect_chunks.py --cube-name $CUBE --stokes ${MERGE_STOKES[*]} --chunks ${CHUNK_DIRS[*]}"
    DEP=$(submit "$DEP" pF_collect.sbatch) || exit 1
fi
if stage_on merge; then
    N=$((${#MERGE_STOKES[@]} - 1))
    { __MERGE_HEADER_FN__
      echo "#SBATCH --array=0-$N"
      echo "set -eo pipefail"
      echo "cd \"$WORKDIR\""
      echo "source \"$PY_ENV\""
      echo "STOKES=(${MERGE_STOKES[*]}); S=\${STOKES[\$SLURM_ARRAY_TASK_ID]}"
      echo "python3 \"$SCRIPTS\"/merge_cubes.py --list miniCube_Stokes\${S}_dir_list.txt --rms miniCubes_flagging_info.txt --out ${CUBE}_Stokes\${S}_merged.fits"
    } > pF_merge.sbatch
    submit "$DEP" pF_merge.sbatch > /dev/null || exit 1
fi
echo ""; echo "All jobs submitted at $(date). Monitor with ./fullSummary"
"""

SUBMIT = r"""#!/bin/bash
# processFROCC master submission script (generated __DATE__ from __CONFIG__).
# Only calls sbatch; all real work happens in SLURM jobs on compute nodes.
set -e
cd "__WORKDIR__"
mkdir -p logs processing
: > jobids.txt
JOBID=$(sbatch --parsable processFROCC_orchestrate.sbatch)
echo "${JOBID%%;*} pF_orchestrate __WORKDIR__" >> jobids.txt
echo "=================================================="
echo "  processFROCC submitted: orchestrator job ${JOBID%%;*}"
echo "=================================================="
echo "Per spectral window: FROCC split + tclean (mtmfs) -> smooth -> cube -> flag -> stokes"
echo "Then: collect -> merge (full-band Stokes cubes + frequency.dat)"
echo ""
echo "  ./fullSummary            progress of every window and job"
echo "  tail -f logs/orchestrate-${JOBID%%;*}.out"
echo "  ./killJobs               cancel every processFROCC job"
"""

KILLJOBS = r"""#!/bin/bash
# Cancel every job processFROCC submitted from this folder (listed in jobids.txt).
cd "__WORKDIR__"
[ -s jobids.txt ] || { echo "No jobids.txt - nothing to cancel."; exit 0; }
ids=$(awk '{print $1}' jobids.txt | sort -u | tr '\n' ' ')
echo "Cancelling: $ids"
scancel $ids
"""

FULLSUMMARY = r"""#!/bin/bash
# processFROCC status: what each spectral window has produced, and job states.
#   ./fullSummary          once
#   ./fullSummary --watch  refresh every 30 s
cd "__WORKDIR__"
CUBE="__CUBE__"
show () {
  printf "%-26s %7s %6s %5s %5s %7s\n" "window" "images" "FITS" "cube" "flag" "stokes"
  for d in processing/spw*; do
    [ -d "$d" ] || continue
    n_img=$(ls -d "$d"/images/*.image.tt0 2>/dev/null | wc -l)
    n_fits=$(ls "$d"/FITS_files_common_beam/*.fits 2>/dev/null | wc -l)
    c=$([ -f "$d/${CUBE}_4D_cube.fits" ] && echo yes || echo -)
    f=$([ -f "$d/ior_out/${CUBE}_4D_cube_flagged.fits" ] && echo yes || echo -)
    s=$(ls "$d"/ior_out/*_flagged_Stokes*.fits 2>/dev/null | wc -l)
    printf "%-26s %7s %6s %5s %5s %7s\n" "$(basename "$d")" "$n_img" "$n_fits" "$c" "$f" "$s"
  done
  echo ""
  echo "Merged cubes: $(ls ${CUBE}_Stokes*_merged.fits 2>/dev/null | tr '\n' ' ')"
  [ -f frequency.dat ] && echo "frequency.dat: $(wc -l < frequency.dat) channels"
  if [ -s jobids.txt ] && command -v sacct >/dev/null; then
    echo ""
    ids=$(awk '{print $1}' jobids.txt | sort -u | paste -sd,)
    sacct -X -j "$ids" --format=JobID%-16,JobName%-22,State%-12,Elapsed -n 2>/dev/null | sort -k3 | awk '{print}' | tail -n 60
    echo ""; echo "Failed jobs:"; grep -l -i -E "error|traceback" logs/*.err processing/*/logs/*.err 2>/dev/null | head
  fi
}
if [ "${1:-}" = "--watch" ]; then while true; do clear; date; show; sleep 30; done; else show; fi
"""


def run(cfg_path, workdir, submit):
    try:
        t = config_parser.validate_config(cfg_path)
    except (ValueError, FileNotFoundError) as e:
        fail(f"config check failed: {e}")
    d, f, pp, s = t["data"], t["frocc"], t["postprocess"], t["slurm"]
    scripts = os.path.join(workdir, "scripts")
    for sub in ("scripts", "logs", "processing"):
        os.makedirs(os.path.join(workdir, sub), exist_ok=True)
    for name in TEMPLATES:
        shutil.copy(os.path.join(HERE, "templates", name), scripts)
        os.chmod(os.path.join(scripts, name), 0o755)
    shutil.copy(os.path.join(HERE, "config_parser.py"), scripts)
    with open(os.path.join(workdir, "frocc_settings.json"), "w") as fh:
        json.dump(frocc_settings(t), fh, indent=2)

    def res(kind):
        return " ".join(f"--{k} {s.get(kind + '_' + k)}" for k in ("time", "mem", "cpus")
                        if str(s.get(kind + "_" + k, "")).strip()) + f" --partition {s.get('partition') or 'Main'} --account {s['account']}"

    post_hdr = sbatch_header("$1", t, "post").rstrip("\n")
    merge_hdr = sbatch_header("pF_merge", t, "merge").rstrip("\n")
    as_echo = lambda hdr: "; ".join("echo " + json.dumps(line) for line in hdr.split("\n"))
    cube = d.get("cube_name") or d.get("field") or "cube"
    rep = {
        "__DATE__": datetime.now().strftime("%Y-%m-%d %H:%M"), "__CONFIG__": os.path.basename(cfg_path),
        "__WORKDIR__": workdir, "__MS_DIR__": d["ms_dir"], "__CUBE__": cube,
        "__BANDWIDTH__": str(int(f["bandwidth"]) if float(f["bandwidth"]).is_integer() else f["bandwidth"]), "__FROCC_ENV__": f.get("frocc_env", ""),
        "__PY_ENV__": t["env"]["python_env"], "__STAGES__": " ".join(t["run"]["stages"]),
        "__SPWS__": " ".join(f'"{x}"' for x in d["spw_ranges"]),
        "__MERGE_STOKES__": " ".join(pp.get("merge_stokes", ["I", "Q", "U"])),
        "__PARTITION__": s.get("partition") or "Main", "__ACCOUNT__": s["account"],
        "__SPLIT_RES__": res("split"), "__TCLEAN_RES__": res("tclean"),
        "__CLEANUP_VIS__": "rm -rf vis; " if pp.get("cleanup_vis", True) else "",
        "__PRE_SIGMA__": str(pp.get("ior_pre_sigma", 10.0)), "__IOR_SIGMA__": str(pp.get("ior_sigma", 5.0)),
        # header lines are echoed so that $1 (job name) is filled in when the job is written
        "__HEADER_FN__": as_echo(post_hdr),
        "__MERGE_HEADER_FN__": as_echo(merge_hdr),
    }
    files = {"processFROCC_orchestrate.sbatch": ORCHESTRATOR, "submit_pipeline.sh": SUBMIT,
             "killJobs": KILLJOBS, "fullSummary": FULLSUMMARY}
    for name, text in files.items():
        for k, v in rep.items():
            text = text.replace(k, v)
        path = os.path.join(workdir, name)
        with open(path, "w") as fh:
            fh.write(text)
        os.chmod(path, 0o755)
        info(f"Generated {name}")
    info(f"{len(d['spw_ranges'])} spectral windows; stages: {', '.join(t['run']['stages'])}")
    if submit:
        if not shutil.which("sbatch"):
            fail("sbatch not found - run this on ilifu, or submit later with ./submit_pipeline.sh")
        subprocess.run(["./submit_pipeline.sh"], cwd=workdir, check=False)
    else:
        print("\n  Submit with:   ./submit_pipeline.sh\n  Monitor with:  ./fullSummary\n")


def main():
    print(BANNER, flush=True)
    p = argparse.ArgumentParser(prog="processFROCC", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-B", "--build", action="store_true", help="BUILD: write a config from your MS folder")
    p.add_argument("-M", "--ms-dir", help="Folder with the calibrated MSs (processMeerKAT output, contains SUBMSS/)")
    p.add_argument("--field", help="Target field name (default: detected from MS names)")
    p.add_argument("--spw", help="Comma-separated MHz ranges, e.g. '880-933,960-1010' (default: detected)")
    p.add_argument("--bandwidth", help="Output channel width in Hz (default 3e6)")
    p.add_argument("--python-env", help="Activate script of the venv for the continuation scripts")
    p.add_argument("--account", help="SLURM account (default: detected)")
    p.add_argument("-C", "--config", default="myconfig.txt", help="Config file name for -B (default myconfig.txt)")
    p.add_argument("--overwrite", action="store_true", help="Let -B replace an existing config")
    p.add_argument("-R", "--run", dest="run_config", help="RUN: set up the workdir from this config")
    p.add_argument("-s", "--submit", action="store_true", help="With -R: submit immediately")
    p.add_argument("--workdir", help="Working folder (default: current folder)")
    p.add_argument("--version", action="version", version=f"processFROCC {__version__}")
    a = p.parse_args()

    workdir = os.path.abspath(a.workdir or os.getcwd())
    os.makedirs(workdir, exist_ok=True)
    if a.build and a.run_config:
        fail("use -B or -R, not both")
    if a.build:
        if not a.ms_dir:
            fail("-B needs -M <folder with the calibrated MSs>")
        cfg = build(a, workdir)
        try:
            config_parser.validate_config(cfg, check_paths=False)
            info("Config written and checked.")
        except ValueError as e:
            info(f"Config written; still to fill in: {e}")
        print(f"\n  Review {cfg}, then run:\n     processFROCC -R {os.path.basename(cfg)} -s\n")
    elif a.run_config:
        run(os.path.abspath(a.run_config), workdir, a.submit)
    else:
        fail("give -B (build a config) or -R <config> (run). See processFROCC --help")


if __name__ == "__main__":
    main()
