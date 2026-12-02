#!/usr/bin/env python3
"""
Config parser for processFROCC.
Modelled on IDIA processMeerKAT's config_parser.py: an INI file
whose values are Python literals, read with ast.literal_eval.
"""

import argparse
import ast
import configparser
import os

REQUIRED_SECTIONS = ['data', 'frocc', 'postprocess', 'env', 'slurm', 'run']
ALL_STAGES = ['frocc', 'smooth', 'cube', 'flag', 'stokes', 'collect', 'merge']


def parse_config(filename):
    """Parse an INI config file into a nested dict {section: {key: value}}."""
    if not os.path.exists(filename):
        raise FileNotFoundError(f"Config file not found: {filename}")

    config = configparser.ConfigParser(allow_no_value=True, inline_comment_prefixes=('#',))
    config.optionxform = str          # keep key case (FROCC keys are camelCase)
    config.read(filename)

    taskvals = {}
    for section in config.sections():
        taskvals[section] = {}
        for option in config.options(section):
            raw = config.get(section, option)
            if raw is None or raw.strip() == '':
                taskvals[section][option] = ''
                continue
            try:
                taskvals[section][option] = ast.literal_eval(raw)
            except (ValueError, SyntaxError):
                raise ValueError(f"Cannot read '[{section}] {option}' in '{filename}' "
                                 f"(currently: {raw}). Strings must be in 'quotes'.")
    return taskvals, config


def update_config(filename, updates):
    """Set {section: {key: value}} in an existing config, keeping comments and layout."""
    with open(filename) as f:
        lines = f.read().split('\n')
    section = None
    pending = {s: dict(v) for s, v in updates.items()}
    for i, line in enumerate(lines):
        s = line.strip()
        if s.startswith('[') and s.endswith(']'):
            section = s[1:-1]
            continue
        if section in pending and '=' in line and not s.startswith('#'):
            key = line.split('=', 1)[0].strip()
            if key in pending[section]:
                value = repr(pending[section].pop(key))
                comment = ''
                if '#' in line.split('=', 1)[1]:
                    comment = '  #' + line.split('=', 1)[1].split('#', 1)[1]
                new = f"{key} = {value}"
                lines[i] = (new.ljust(33) + '  ' + comment.strip()) if comment else new
    with open(filename, 'w') as f:
        f.write('\n'.join(lines))


def validate_config(filename, check_paths=True):
    """Check structure and values. Returns the parsed dict; raises ValueError on problems."""
    t, _ = parse_config(filename)
    for sec in REQUIRED_SECTIONS:
        if sec not in t:
            raise ValueError(f"Config is missing section [{sec}]")

    d = t['data']
    if not d.get('ms_dir'):
        raise ValueError("[data] ms_dir is required (folder with the calibrated MSs / SUBMSS)")
    if check_paths and not os.path.isdir(d['ms_dir']):
        raise ValueError(f"[data] ms_dir does not exist: {d['ms_dir']}")
    spws = d.get('spw_ranges') or []
    if not isinstance(spws, list) or not spws:
        raise ValueError("[data] spw_ranges must be a non-empty list like ['880-933', '960-1010']")
    for s in spws:
        parts = str(s).split('-')
        if len(parts) != 2:
            raise ValueError(f"[data] spw_ranges entry '{s}' must look like 'lo-hi' in MHz")
        try:
            lo, hi = float(parts[0]), float(parts[1])
        except ValueError:
            raise ValueError(f"[data] spw_ranges entry '{s}' must be numbers, e.g. '880-933'")
        if lo >= hi:
            raise ValueError(f"[data] spw_ranges entry '{s}': low edge must be below high edge")

    f = t['frocc']
    if str(f.get('deconvolver', '')).lower() != 'mtmfs':
        raise ValueError("[frocc] deconvolver must be 'mtmfs'. For other deconvolvers run FROCC directly; "
                         "its own chain already builds the cube.")
    try:
        if float(f.get('bandwidth', 0)) <= 0:
            raise ValueError
    except (TypeError, ValueError):
        raise ValueError("[frocc] bandwidth must be a positive number of Hz, e.g. 3e6")
    if not isinstance(f.get('extra', {}), dict):
        raise ValueError("[frocc] extra must be a dict, e.g. {} or {'gridder': '\"wproject\"'}")
    if check_paths and f.get('frocc_env') and not os.path.exists(f['frocc_env']):
        raise ValueError(f"[frocc] frocc_env not found: {f['frocc_env']}")

    env = t['env'].get('python_env', '')
    if not env:
        raise ValueError("[env] python_env is required: the activate script of a venv with "
                         "casatools/casatasks/astropy/spectral-cube/radio-beam/reproject")
    if check_paths and not os.path.exists(env):
        raise ValueError(f"[env] python_env not found: {env}")

    if not t['slurm'].get('account'):
        raise ValueError("[slurm] account is required (your SLURM account, e.g. 'b03-idia-ag')")

    stages = t['run'].get('stages', ALL_STAGES)
    if not isinstance(stages, list) or not stages:
        raise ValueError("[run] stages must be a non-empty list")
    bad = [s for s in stages if s not in ALL_STAGES]
    if bad:
        raise ValueError(f"[run] stages: unknown stage(s) {bad}; valid: {ALL_STAGES}")

    ms = t['postprocess'].get('merge_stokes', ['I', 'Q', 'U'])
    if not isinstance(ms, list) or any(s not in ('I', 'Q', 'U', 'V') for s in ms):
        raise ValueError("[postprocess] merge_stokes must be a list drawn from ['I', 'Q', 'U', 'V']")
    return t


if __name__ == '__main__':
    p = argparse.ArgumentParser(description="Validate a processFROCC config file.")
    p.add_argument('-C', '--config', required=True)
    a = p.parse_args()
    validate_config(a.config)
    print("Config validated successfully.")
