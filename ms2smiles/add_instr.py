"""Instrument line in the prompt (default for all training from 2026-11-08): 'Instrument: <class>.' right before 'Spectra:'.
Real rows get the most common instrument class of their (struct_idx, lib) spectra in meta.parquet; rows without a match
(simulated rows, struct_idx -1) get --fixed (GLACIER for GLACIER sims from 2026-11-09, so that simulated and real timsTOF stay apart; inference writes timsTOF).
Classes: timsTOF, Orbitrap (incl. other FT), QTOF (any TOF), ion trap, triple quadrupole, other, unknown.
  .venv python: python ms2smiles/add_instr.py --src rows.jsonl --out rows_instr.jsonl [--fixed timsTOF]
"""
import argparse, collections, json, re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]


def instr_class(s):
    s = str(s or '').strip().lower()
    if s in ('', 'nan', 'n/a', 'none'):
        return 'unknown'
    if 'timstof' in s:
        return 'timsTOF'
    if re.search(r'orbitrap|exactive|qft|itft|qehf|hybrid ft|(^|[-\s])ft($|[-\s])|hrms-ft|qit-ft', s):
        return 'Orbitrap'
    if re.search(r'tof|maxis|impact|synapt', s):
        return 'QTOF'
    if re.search(r'qqq|qq|quattro', s):
        return 'triple quadrupole'
    if re.search(r'trap|ltq|(^|-)q?it$|^lit$|qit', s):
        return 'ion trap'
    return 'other'


def table():
    import pandas as pd
    m = pd.read_parquet(ROOT / 'work/meta.parquet', columns=['ingest_lib', 'struct_idx', 'instrument_type'])
    m['c'] = [instr_class(x) for x in m.instrument_type]
    t = m.groupby(['struct_idx', 'ingest_lib']).c.agg(lambda x: x.value_counts().index[0])
    return {(int(s), l): c for (s, l), c in t.items()}


def add(u, c):
    assert '\nSpectra:\n' in u and 'Instrument:' not in u, u[:200]
    return u.replace('\nSpectra:\n', f'\nInstrument: {c}.\nSpectra:\n', 1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--src', required=True); ap.add_argument('--out', required=True); ap.add_argument('--fixed', default='timsTOF')
    a = ap.parse_args(); T = None; n = collections.Counter()
    with open(a.src) as f, open(a.out, 'w') as o:
        for l in f:
            d = json.loads(l); s = int(d.get('struct_idx', -1) or -1); c = a.fixed
            if s >= 0:
                T = T if T is not None else table()
                c = T.get((s, d.get('lib')), a.fixed)
            d['messages'][1]['content'] = add(d['messages'][1]['content'], c); n[c] += 1
            o.write(json.dumps(d, ensure_ascii=False) + '\n')
    print(f'{sum(n.values()):,} rows -> {a.out}: {dict(n.most_common())}', flush=True)


if __name__ == '__main__':
    main()
