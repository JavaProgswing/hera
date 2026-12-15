"""YAML configs. A run file may name `base:` and override only the keys it changes."""
import copy
from pathlib import Path

import yaml


def _merge(base, override):
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path):
    path = Path(path)
    cfg = yaml.safe_load(path.read_text()) or {}
    parent = cfg.pop('base', None)
    if parent:
        cfg = _merge(load_config(path.parent / parent), cfg)
    return cfg
