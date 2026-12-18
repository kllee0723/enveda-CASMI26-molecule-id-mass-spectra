#!/usr/bin/env python3
"""Rewrite the hard-coded local paths of this repository to the values in SETTINGS.json.

The training / data-building scripts were run on one machine and contain its absolute paths (README "Setup" ->
"Hard-coded paths"). SETTINGS.json lists those paths under "roots". Edit the values there, then run once from anywhere:

    python env/apply_settings.py            # rewrite
    python env/apply_settings.py --dry-run  # only list the files that would change

The paths currently written in the files are recorded in env/applied_paths.json (absent = the original paths below).
Each run replaces those current paths by the SETTINGS.json values in one pass (a value that contains an old path, such
as <old repo>/submission, is not replaced again) and then updates the record, so running it twice changes nothing and
editing SETTINGS.json later and running it again moves the paths on.
Skipped: .git/, logs/ (records of the original runs, kept verbatim), the frozen notebooks under
ms2smiles/repro/final/ own2_e2e/ and ownnmr9_fusion/ (pinned by SHA256SUMS; they contain no local paths), README.md
(it documents the originals), SETTINGS.json, env/applied_paths.json, this script, virtual environments (.venv*)
and binary files.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Original path on our machine -> key in SETTINGS.json "roots". Longest first, so no original is a prefix of a later one.
ORIGINALS = {
    "/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi": "DATA_DIR",
    "/home/ri/.cache/huggingface": "HF_CACHE",
    "/home/ri/Dev/arc26/.venv": "TRAIN_VENV",
    "/home/ri/Dev/CASMI": "REPO_DIR",
}
SKIP_DIRS = {ROOT / ".git", ROOT / "logs",
             ROOT / "ms2smiles/repro/final/own2_e2e", ROOT / "ms2smiles/repro/final/ownnmr9_fusion"}
STATE = ROOT / "env/applied_paths.json"
SKIP_FILES = {ROOT / "README.md", ROOT / "SETTINGS.json", STATE, Path(__file__).resolve()}


def is_text(p: Path) -> bool:
    with p.open("rb") as f:
        return b"\0" not in f.read(8192)


def main() -> int:
    dry = "--dry-run" in sys.argv[1:]
    roots = {k: v.rstrip("/") for k, v in json.loads((ROOT / "SETTINGS.json").read_text())["roots"].items()}
    current = json.loads(STATE.read_text()) if STATE.exists() else {key: old for old, key in ORIGINALS.items()}
    if all(current[key] == roots[key] for key in ORIGINALS.values()):
        print("the files already use the SETTINGS.json paths: nothing to do")
        return 0
    # Every current path is matched, the unchanged ones mapped to themselves, in one regex pass, longest first: a
    # replacement is never scanned again, and an unchanged longer path (e.g. TRAIN_VENV = <repo>/.venv-train) is
    # consumed whole, so a change of a shorter one (REPO_DIR) cannot alter it.
    mapping = {current[key]: roots[key] for key in ORIGINALS.values()}
    pattern = re.compile("|".join(re.escape(k) for k in sorted(mapping, key=len, reverse=True)))
    changed = 0
    for p in sorted(ROOT.rglob("*")):
        if any(part.startswith(".venv") for part in p.relative_to(ROOT).parts):   # virtual environments made by env/setup.sh
            continue
        if not p.is_file() or p.is_symlink() or p in SKIP_FILES or any(d in p.parents for d in SKIP_DIRS):
            continue
        if not is_text(p):
            continue
        try:
            s = p.read_text()
        except UnicodeDecodeError:
            continue
        t = pattern.sub(lambda m: mapping[m.group(0)], s)
        if t != s:
            changed += 1
            print(("would change " if dry else "changed ") + str(p.relative_to(ROOT)))
            if not dry:
                p.write_text(t)
    if not dry:
        STATE.write_text(json.dumps({key: roots[key] for key in ORIGINALS.values()}, indent=2) + "\n")
    print(f"{changed} files {'would change' if dry else 'changed'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
