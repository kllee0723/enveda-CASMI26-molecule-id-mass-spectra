"""(11-15 user "检查") Is CE-fill's 80 eV spectrum really closer to real npex 80 eV than GLACIER's, under the GLACIER eval metric?
Targets = the 69 npex single 80 eV rows of mce4/eval.jsonl (the rows the 80 eV specialist was judged on). Per row: its npex group (CE-fill
data.npx, same InChIKey-14 + adduct; target = the group's 80 eV single spectrum closest to the eval peaks), CE-fill v4u from up to 4 other real
single-energy spectra of the group nearest in energy, two input rules:
  any80 : other 80 eV replicates allowed as inputs (as ce_route_eval.py)
  no80  : no 80 eV input at all (the enveda generation case: enveda-180 has no 80 eV)
Score = glacier_ft_mce.score (prediction >= 0.032 sqrt, top 100, eval-row peaks sqrt, precursor out, ce_infer.cos) -- the exact metric of
eval_C_*.json; paired against the C base per-row scores (ce80_spec/eval_C_start.json 'npex single 80 eV', same row order).
  arc26 python (PYTHONPATH=ms2smiles): python ms2smiles/ce80_check.py"""
import json, sys
sys.argv = [sys.argv[0], '--v4']
import numpy as np, torch
sys.path.insert(0, '/home/ri/Dev/CASMI/ms2smiles')
import cefill_train as CF
from ce_infer import cos
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
M = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/magma_smoke'


def score(r, u, v):   # = glacier_ft_mce.score
    k = v >= 0.032; u, v = u[k], v[k]
    if len(u) > 100: q = np.argsort(-v)[:100]; q.sort(); u, v = u[q], v[q]
    p = np.array(r['peaks']); return cos(np.c_[p[:, 0], np.sqrt(p[:, 1])], u, v, r['prec'])


def main():
    EV = [json.loads(l) for l in open(M + '/mce4/eval.jsonl')]
    rows = [r for r in EV if r['grp'] != 'tims' and len(r['ces']) == 1 and round(r['ces'][0]) == 80]
    base = json.load(open(M + '/ce80_spec/eval_C_start.json'))['npex single 80 eV']; assert len(base) == len(rows), (len(base), len(rows))
    data = CF.Data(); G = {}
    for g in data.npx: G.setdefault((g['ik'], g['adduct']), []).append(g)
    model = CF.CEFill().to('cuda'); model.load_state_dict(torch.load(CF.W / 'v4u/model.pt', map_location='cuda'), strict=False); model.eval()

    def predict(g, j, ins):
        e = data.example(g, j, ins)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16): p = model(CF.collate([e], 'cuda')).float().cpu().numpy()[0]
        cm, v = np.asarray(e['cm'], float), np.clip(p[:len(e['cm'])], 0, None)
        if v.max() <= 0: return None
        v = np.sqrt(v / v.max()); o = np.argsort(cm); return cm[o], v[o]
    out = {'any80': [], 'no80': []}; nmiss = 0
    for r, b in zip(rows, base):
        ik = Chem.MolToInchiKey(Chem.MolFromSmiles(r['smiles']))[:14]; gs = G.get((ik, r['adduct']), [])
        best = None
        for g in gs:
            for j, c in enumerate(g['ces']):
                if len(g['cs'][j]) == 1 and round(c) == 80:
                    tm, ti = data.spec(g, j); p = np.array(r['peaks']); s = cos(np.c_[p[:, 0], np.sqrt(p[:, 1])], tm, np.sqrt(ti / ti.max()), r['prec'])
                    if best is None or s > best[0]: best = (s, g, j)
        if best is None: nmiss += 1; [out[k].append((b, np.nan)) for k in out]; continue
        _, g, j = best; singles = [k for k in range(len(g['ces'])) if k != j and len(g['cs'][k]) == 1]
        for rule in out:
            cand = singles if rule == 'any80' else [k for k in singles if round(g['ces'][k]) != 80]
            ins = sorted(sorted(cand, key=lambda k: abs(g['ces'][k] - 80))[:CF.MAXIN])
            uv = predict(g, j, ins) if ins else None
            out[rule].append((b, score(r, *uv) if uv else np.nan))
    print(f'npex single 80 eV eval rows {len(rows)} | no npex group / 80 eV target found {nmiss}')
    for rule, v in out.items():
        a = np.array(v, float); ok = ~np.isnan(a[:, 1]); d = a[ok, 1] - a[ok, 0]
        bs = [np.random.default_rng(i).choice(d, len(d)).mean() for i in range(2000)]
        print(f'{rule:5s} n {ok.sum():3d} | GLACIER C base {a[ok, 0].mean():.4f} | CE-fill {a[ok, 1].mean():.4f} | CE-fill - C base {d.mean():+.4f} [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}] | better {(d > 0).sum()} worse {(d < 0).sum()}')


if __name__ == '__main__':
    main()
