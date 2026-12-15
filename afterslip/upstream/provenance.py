"""Hyperparameter provenance of the fine-tuning config (milestone 1.9, FR-RL-01).

`configs/finetune/can_ppo_reflow_mlp_state.provenance.yaml` says, for every leaf key of the
fine-tuning config, which upstream file it comes from, or which value it must hold locally
and why. `check` compares the config with that record and with the upstream files in the
pinned submodule; `markdown` renders the table for the M1 report (1.11).

Configs are compared unresolved: `${...}` interpolations are compared as written, so paths
built from environment variables and timestamps are stable placeholders. Values are equal
only when their types are equal too (`1`, `1.0` and `True` all differ).

    python -m afterslip.upstream.provenance [--record PATH] [--config PATH]
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

from omegaconf import OmegaConf

from afterslip.upstream import REINFLOW_DIR, REPO_ROOT

CONFIG = REPO_ROOT / "configs" / "finetune" / "can_ppo_reflow_mlp_state.yaml"
RECORD = CONFIG.with_suffix(".provenance.yaml")

Flat = Dict[str, Any]  # a runtime alias: Python 3.8 has no dict[...]


@dataclass(frozen=True)
class Source:
    """An upstream config file at a pinned commit of the ReinFlow submodule."""

    path: str  # relative to the submodule root
    commit: str  # full 40-character commit ID
    role: str


@dataclass(frozen=True)
class Local:
    """A local value: the config must hold `value`; `deviates_from` names a source or is None."""

    value: Any
    deviates_from: str | None
    reason: str


@dataclass(frozen=True)
class Record:
    sources: dict[str, Source]
    primary: str  # the source whose keys must all be in the config or under `dropped`
    keys: dict[str, str | Local]  # a source name (taken unchanged) or a local value
    dropped: dict[str, str]  # primary-source key -> reason


def flatten(tree: Mapping[str, Any], prefix: str = "") -> Flat:
    """Dotted leaf keys of a nested mapping: {"a": {"b": 1}} -> {"a.b": 1}.

    Lists and empty mappings are leaves (a list is one value, compared as a whole).
    """
    out: Flat = {}
    for key, value in tree.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping) and value:
            out.update(flatten(value, name + "."))
        else:
            out[name] = value
    return out


def load_flat(path: Path) -> Flat:
    """A YAML config, unresolved and flattened."""
    container = OmegaConf.to_container(OmegaConf.load(path), resolve=False)
    assert isinstance(container, dict)
    return flatten({str(key): value for key, value in container.items()})


def same(a: Any, b: Any) -> bool:
    """Equal values of the same type, element by element for lists."""
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def load_record(path: Path = RECORD) -> Record:
    """Read the provenance record; refuse a malformed one (ValueError)."""
    raw = OmegaConf.to_container(OmegaConf.load(path), resolve=False)
    if not isinstance(raw, dict) or set(raw) != {"sources", "primary", "keys", "dropped"}:
        raise ValueError(f"{path}: needs exactly sources, primary, keys and dropped")
    sources = {name: Source(**fields) for name, fields in raw["sources"].items()}
    keys: dict[str, str | Local] = {}
    for key, entry in raw["keys"].items():
        if isinstance(entry, str):
            keys[key] = entry
        elif isinstance(entry, dict) and set(entry) == {"value", "from", "reason"}:
            keys[key] = Local(entry["value"], entry["from"], entry["reason"])
        else:
            raise ValueError(f"{path}: {key}: a source name or {{value, from, reason}}")
    if raw["primary"] not in sources:
        raise ValueError(f"{path}: primary {raw['primary']!r} is not a source")
    return Record(sources, raw["primary"], keys, dict(raw["dropped"]))


def load_sources(record: Record, root: Path = REINFLOW_DIR) -> dict[str, Flat]:
    """Each source of the record, flattened, from the submodule checkout."""
    return {name: load_flat(root / source.path) for name, source in record.sources.items()}


def submodule_commit(root: Path = REINFLOW_DIR) -> str:
    """The commit the submodule is checked out at."""
    out = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    )
    return out.stdout.strip()


def check(config: Flat, sources: Mapping[str, Flat], record: Record) -> list[str]:
    """Every way the config and the record disagree, one line each; empty when they agree.

    Each config key needs an entry and each entry a config key. A source entry must name a
    source that has the key, with the same value. A local entry must hold exactly its recorded
    value, give a reason, and really deviate: from a source that has the key with another
    value, or, without a source, from none that has it. Every key of the primary source the
    config lacks must be dropped with a reason, and only such keys can be dropped.
    """
    problems: list[str] = []
    for key in config:
        if key not in record.keys:
            problems.append(f"{key}: in the config, not in the record")
    for key, entry in record.keys.items():
        if key not in config:
            problems.append(f"{key}: in the record, no longer in the config (stale)")
            continue
        value = config[key]
        if isinstance(entry, str):
            if entry not in sources:
                problems.append(f"{key}: unknown source {entry!r}")
            elif key not in sources[entry]:
                problems.append(f"{key}: {entry} has no such key")
            elif not same(value, sources[entry][key]):
                problems.append(f"{key}: {value!r} differs from {entry}'s {sources[entry][key]!r}")
            continue
        if not entry.reason.strip():
            problems.append(f"{key}: a local value needs a reason")
        if not same(value, entry.value):
            problems.append(
                f"{key}: {value!r} is not the recorded {entry.value!r}; review its reason"
            )
        if entry.deviates_from is None:
            holders = [n for n, s in sources.items() if key in s]
            if holders:
                problems.append(f"{key}: no source recorded, but {holders} have it")
        elif entry.deviates_from not in sources:
            problems.append(f"{key}: unknown source {entry.deviates_from!r}")
        elif key not in sources[entry.deviates_from]:
            problems.append(f"{key}: {entry.deviates_from} has no such key")
        elif same(entry.value, sources[entry.deviates_from][key]):
            problems.append(f"{key}: equals {entry.deviates_from}'s value; not a deviation")
    primary = sources[record.primary]
    for key in primary:
        if key not in config and key not in record.dropped:
            problems.append(f"{key}: in {record.primary}, neither in the config nor dropped")
    for key, reason in record.dropped.items():
        if key in config:
            problems.append(f"{key}: dropped, but in the config")
        elif key not in primary:
            problems.append(f"{key}: dropped, but {record.primary} has no such key")
        elif not reason.strip():
            problems.append(f"{key}: dropped without a reason")
    return problems


def _cell(value: Any) -> str:
    """A value as inline code, in JSON (None -> null, strings quoted), pipes escaped."""
    return "`" + json.dumps(value).replace("|", "\\|") + "`"


def markdown(config: Flat, sources: Mapping[str, Flat], record: Record) -> str:
    """The provenance table for the M1 report: sources, one row per config key, dropped keys."""
    lines = ["Upstream sources (ReinFlow):", ""]
    for name, source in record.sources.items():
        lines.append(f"- **{name}**: `{source.path}` at `{source.commit}` ({source.role})")
    lines += ["", "| key | value | upstream | source | reason |", "|---|---|---|---|---|"]
    for key, value in config.items():
        entry = record.keys[key]
        if isinstance(entry, str):
            upstream, label, reason = "", entry, ""
        else:
            origin = entry.deviates_from
            upstream = _cell(sources[origin][key]) if origin else "—"
            label, reason = origin or "project", entry.reason
        lines.append(f"| `{key}` | {_cell(value)} | {upstream} | {label} | {reason} |")
    lines += ["", f"Dropped from {record.primary}:", ""]
    lines += [f"- `{key}`: {reason}" for key, reason in record.dropped.items()]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--record", type=Path, default=RECORD)
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args(argv)
    record = load_record(args.record)
    config, sources = load_flat(args.config), load_sources(record)
    commit = submodule_commit()
    stale = [n for n, s in record.sources.items() if s.commit != commit]
    problems = check(config, sources, record)
    if stale:
        problems.append(f"submodule is at {commit}, the record pins another commit for {stale}")
    if problems:
        raise SystemExit("provenance check failed:\n  " + "\n  ".join(problems))
    print(markdown(config, sources, record))


if __name__ == "__main__":
    main()
