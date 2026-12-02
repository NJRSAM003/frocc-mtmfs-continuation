#!/usr/bin/env python3
"""
Edit FROCC's per-window files in place (replaces the chain of `sed -i` lines
that source_code.sh used).

  set_frocc_config.py config meerkat-pol_default_config.txt --settings frocc_settings.json \
        --ms a.ms b.ms --freq-range 880-933
      Set every key in the JSON file (key -> value written verbatim), the input
      MS list, the frequency range, and the SLURM account in slurmDefaultHeader.

  set_frocc_config.py sbatch cube_tclean.sbatch --time 48:00:00 --mem 232 --cpus 32 --partition Main
      Rewrite the matching #SBATCH header lines (empty values leave a line as it is).
"""
import argparse
import json
import re
import sys


def set_key(text, key, value):
    """Replace `key = ...` (first occurrence); append to the [input] section if absent."""
    pat = re.compile(rf"^([ \t]*){re.escape(key)}[ \t]*=.*$", re.M)
    line = f"{key} = {value}"
    if pat.search(text):
        return pat.sub(lambda m: m.group(1) + line, text, count=1)
    m = re.search(r"^\[input\][^\n]*\n", text, re.M)
    if not m:
        sys.exit(f"ERROR: no [input] section found to add '{key}' to")
    nxt = re.search(r"^\[", text[m.end():], re.M)
    pos = m.end() + nxt.start() if nxt else len(text)
    return text[:pos].rstrip("\n") + "\n" + line + "\n\n" + text[pos:]


def cmd_config(a):
    with open(a.file) as f:
        text = f.read()
    with open(a.settings) as f:
        settings = json.load(f)
    account = settings.pop("__account__", "")
    for key, value in settings.items():
        text = set_key(text, key, value)
    if a.ms:
        text = set_key(text, "inputMS", "[" + ", ".join(f"'{m}'" for m in a.ms) + "]")
    if a.freq_range:
        text = set_key(text, "freqRanges", f'["{a.freq_range}"]')
    if account:
        text = re.sub(r"('account'\s*:\s*)[\"'][^\"']*[\"']", rf'\g<1>"{account}"', text)
    with open(a.file, "w") as f:
        f.write(text)
    print(f"Updated {a.file}: {len(settings)} imaging keys, {len(a.ms or [])} MS, range {a.freq_range}")


def cmd_sbatch(a):
    with open(a.file) as f:
        text = f.read()
    for flag, val in (("time", a.time), ("mem", f"{a.mem}GB" if a.mem else ""),
                      ("cpus-per-task", a.cpus), ("partition", a.partition), ("account", a.account)):
        if str(val).strip():
            text = re.sub(rf"^#SBATCH --{flag}=.*$", f"#SBATCH --{flag}={val}", text, flags=re.M)
    with open(a.file, "w") as f:
        f.write(text)
    print(f"Updated SLURM header of {a.file}")


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
sub = p.add_subparsers(dest="mode", required=True)
c = sub.add_parser("config")
c.add_argument("file")
c.add_argument("--settings", required=True)
c.add_argument("--ms", nargs="+")
c.add_argument("--freq-range")
s = sub.add_parser("sbatch")
s.add_argument("file")
s.add_argument("--time", default="")
s.add_argument("--mem", default="")
s.add_argument("--cpus", default="")
s.add_argument("--partition", default="")
s.add_argument("--account", default="")
a = p.parse_args()
cmd_config(a) if a.mode == "config" else cmd_sbatch(a)
