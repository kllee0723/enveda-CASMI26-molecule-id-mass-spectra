"""Simulated spectra from the fine-tuned GLACIER (weights file, Unknown slot) with the adducts and collision energies of a plan (ms2smiles/acq_plan.py: the set measured on a similar real molecule). All peaks the model gives are stored with sqrt(I / max); rows apply the filter (--floor, default 0.032 = 0.1%; --maxp 64). One process per worker, resumes from <out_dir>/shard_<k>.pos.
  /home/ri/Dev/arc26/.venv/bin/python ms2smiles/sim_glacier_ft.py --worker 0 --n_workers 2 --src plan.jsonl --weights ft_full.pt --out_dir D [--limit N]
Rows: .venv/bin/python ms2smiles/sim_glacier_ft.py --rows D --out rows.jsonl [--seed 1] (format of peak_trial_data.py; then formula_first_rows.py, canon_mix.py)
"""
import argparse, glob, importlib.util, json, os, sys, time, types
from pathlib import Path
import numpy as np
PKG = os.environ.get('GL_PKG', '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/public_backup/datasets/dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets/casmi26-glacier')
SITE = os.environ.get('GL_SITE', '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/iceberg/ice_site')
NAME = {'[M+CH2O2-H]-': '[M+CHO2]-', '[M-2H2O+H]+': '[M+H-2H2O]+'}
FLOOR, MAXP = 0.032, 64


def peaks(u, v):
    """everything the model gives (top 100 of gl_runner.post), sqrt(I / max); filtered when rows are drawn"""
    k = v > 0; u, v = u[k], v[k]; o = np.argsort(u)
    return [[round(float(a), 4), round(float(b), 4)] for a, b in zip(u[o], v[o])]


def draw(pk, floor=FLOOR, maxp=MAXP):
    """the filter of the real rows: floor, strongest maxp, sorted by m/z, 3 decimals"""
    x = [p for p in pk if p[1] >= floor]
    if len(x) > maxp:
        x = sorted(sorted(x, key=lambda p: -p[1])[:maxp])
    return [[a, round(b, 3)] for a, b in x]


def sim(a):
    spec = importlib.util.spec_from_file_location('gl_runner', f'{PKG}/gl_runner.py'); R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
    log = R.Log(quiet=True); pg = types.ModuleType('pygmtools'); pg.hungarian = lambda *x, **k: None; sys.modules['pygmtools'] = pg
    R.setup_env(types.SimpleNamespace(pkg=PKG, site=SITE, any_rdkit=False, wheels=None), log)
    import torch
    torch.set_num_threads(1)
    sys.path[:0] = ['ms2smiles', '.']
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors
    RDLogger.DisableLog('rdApp.*')
    import synth_frag as F
    plan = [json.loads(l) for l in open(a.src)][a.worker::a.n_workers]
    plan = plan[:a.limit or None]; smis = [x['smiles'] for x in plan]
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True); pos = out / f'shard_{a.worker}.pos'
    start = int(pos.read_text()) if pos.exists() else 0
    model = R.load_model(PKG, 'cuda', log); print(model.load_state_dict(torch.load(a.weights, map_location='cpu')), flush=True); model.eval()
    pred = R.Predictor(model, 'cuda', a.bs, log); t0, nf, ns = time.time(), 0, 0
    with open(out / f'shard_{a.worker}.jsonl', 'a') as f:
        for i in range(start, len(smis), a.chunk):
            chunk = smis[i:i + a.chunk]; recs = []; keys = []
            for j, s in enumerate(chunk):
                m = Chem.MolFromSmiles(s); c = R.canon(s) if m is not None else None
                if c is None:
                    nf += 1; recs.append(None); continue
                recs.append((m, []))
                for lab, ce in plan[i + j]['spectra']:
                    if not a.adducts or lab in a.adducts.split(','):
                        keys.append((c, NAME.get(lab, lab), 'Unknown', float(ce), j, lab))
            keys.sort(key=lambda k: (len(k[0]), k[0])); n = 0
            while n < len(keys):
                L = max(sum(ch.isalpha() for ch in k[0]) for k in keys[n:n + a.bs]); b = R.batch_size_for(L, a.bs, a.bs * R.ATOM_BUDGET_PER_BS); sub = keys[n:n + b]; n += len(sub)
                for k, o in zip(sub, pred._safe([x[:4] for x in sub])):
                    ns += 1
                    if o is not None and len(o[0]):
                        recs[k[4]][1].append((k[5], k[3], o))
            for r in recs:
                if r is None:
                    continue
                m, sp = r; nm = Descriptors.ExactMolWt(m); S = []
                for lab, ce, o in sorted(sp, key=lambda x: (x[0], x[1])):
                    pk = peaks(np.asarray(o[0], float), np.asarray(o[1], float))
                    if pk:
                        S.append({'adduct': lab, 'ce': ce, 'p': round(nm + F.ADDUCTS[lab][0], 4), 'pk': pk})
                if S:
                    f.write(json.dumps({'smiles': Chem.MolToSmiles(m), 'nm': round(nm, 4), 'spectra': S}) + '\n')
                else:
                    nf += 1
            f.flush(); pos.write_text(str(i + len(chunk)))
            if (i // a.chunk) % 10 == 0:
                print(f'worker {a.worker}: {i + len(chunk)}/{len(smis)} structures, {ns} spectra, {nf} failed ({time.time() - t0:.0f}s, {ns / (time.time() - t0):.0f}/s, feature fails {pred.n_feat_fail})', flush=True)
    print(f'worker {a.worker} done: {len(smis)} structures, {ns} spectra, {nf} failed ({time.time() - t0:.0f}s)', flush=True)


def rows(a):
    sys.path[:0] = ['ms2smiles', '.']
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors as D
    import synth_frag as F
    from build_data import SYSTEM
    from synth_think import formula_text
    rng = np.random.default_rng(a.seed); n = 0; ex = set(json.load(open(a.exclude))) if a.exclude else set(); drop = 0
    with open(a.out, 'w') as f:
        G_ = {}
        for dd in a.rows.split(','):
            for p in sorted(glob.glob(f'{dd}/shard_*.jsonl')):
                for l in open(p):
                    d = json.loads(l)
                    if d['smiles'] in G_:
                        G_[d['smiles']]['spectra'] += d['spectra']
                    else:
                        G_[d['smiles']] = d
        for d in G_.values():
            if 1:
                d['spectra'].sort(key=lambda x: (x['adduct'], x['ce'])); m = Chem.MolFromSmiles(d['smiles'])
                if m is None or Chem.MolToInchiKey(m)[:14] in ex or (a.skip_no_n and not any(x.GetAtomicNum() == 7 for x in m.GetAtoms())):
                    drop += 1; continue
                S = [dict(x, pk=([[u, round(v * v, 3)] for u, v in draw(x['pk'], a.floor, a.maxp)] if a.linear else draw(x['pk'], a.floor, a.maxp))) for x in d['spectra']]; S = [x for x in S if len(x['pk']) >= 3]
                if not S:
                    drop += 1; continue
                if len(S) > 4:   # as build_data.py: at most 4 random spectra of the molecule per row
                    S = sorted((S[i] for i in rng.permutation(len(S))[:4]), key=lambda x: (x['adduct'], x['ce']))
                pos = np.mean([F.ADDUCTS[s['adduct']][1] for s in S]) >= 0.5; head = [f'Neutral monoisotopic mass: {d["nm"]:.4f} Da ({"positive" if pos else "negative"} mode).']; has = rng.random() < 0.5
                if has:
                    head.append(f'Molecular formula: {formula_text(D.CalcMolFormula(m))}.')
                blocks = [f'{s["adduct"]} {s["ce"]:g} eV: <spec>' + json.dumps({'p': s['p'], 'pk': s['pk']}, separators=(',', ':')) + '</spec>' for s in S]
                t = Chem.MolToSmiles(m, doRandom=True, canonical=False)
                f.write(json.dumps({'messages': [dict(role='system', content=SYSTEM), dict(role='user', content='\n'.join(head + ['Spectra:'] + blocks + ['SMILES of the molecule:'])), dict(role='assistant', content=t)], 'struct_idx': -1, 'lib': 'sim_glacier_ft', 'has_formula': has}) + '\n'); n += 1
    print(f'{n} rows, {drop} dropped', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--src'); ap.add_argument('--out_dir'); ap.add_argument('--weights'); ap.add_argument('--worker', type=int, default=0); ap.add_argument('--n_workers', type=int, default=1); ap.add_argument('--seed', type=int, default=1); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--bs', type=int, default=32); ap.add_argument('--chunk', type=int, default=256)
    ap.add_argument('--rows'); ap.add_argument('--out'); ap.add_argument('--exclude'); ap.add_argument('--floor', type=float, default=FLOOR); ap.add_argument('--maxp', type=int, default=MAXP); ap.add_argument('--adducts', default='', help='simulate only these plan adducts'); ap.add_argument('--linear', action='store_true', help='rows with linear intensity (older models); floor is still on sqrt I'); ap.add_argument('--skip_no_n', action='store_true', help='rows: leave out structures without nitrogen')
    a = ap.parse_args(); rows(a) if a.rows else sim(a)
