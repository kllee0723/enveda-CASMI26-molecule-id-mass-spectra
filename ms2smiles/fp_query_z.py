"""(11-21 user "并集 + 门控 0.3 + w 1.0 冒烟，提交") FPNet query fingerprints for the PubChem candidate union: per test molecule z = FPNet logits
(0.5 x (mean per-spectrum logits + mean per-polarity merged-spectrum logits), spectra / merge / CE handling identical to fpnet_tt_kaggle.py),
saved as {molecule_id: float16 vector} in an .npz; pcf_post.build(fpz=...) adds each molecule's top 100 same-formula PubChem structures by f . z.
  python fp_query_z.py --test TEST.parquet --code CASMI_CODE --ckpt FPNET.pt --out Z.npz"""
import argparse, sys, time
import numpy as np, pyarrow.parquet as pq, torch
ap = argparse.ArgumentParser()
for k_ in ('test', 'code', 'ckpt', 'out'): ap.add_argument('--' + k_, required=True)
a = ap.parse_args(); t0 = time.time(); sys.path.insert(0, a.code)
from casmi import fpnet, chem
from casmi.spectra import merge_spectra
dev = 'cuda' if torch.cuda.is_available() else 'cpu'


def item(mz, it, prec, adduct, ce, mode, cen=1):
    pmz, pit = fpnet.prep_peaks(np.asarray(mz, np.float64), np.asarray(it, np.float64), float(prec)); ok = ce == ce and ce is not None
    return dict(mz=pmz, it=pit, prec=float(prec), adduct_ix=chem.adduct_index(adduct), ce=float(ce) if ok else 0.0, ce_known=float(ok), n_merged=min(max(1, cen), 8), mode=float(mode))


def ce_of(v):
    c = [float(q) for q in v] if v is not None and len(v) else []; return (float(np.mean(c)) if c else float('nan')), max(1, len(c))


def query_items(g):
    spec = []
    for r in g.itertuples():
        ce, cen = ce_of(r.collision_energy_ev)
        spec.append(dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64), prec=float(r.precursor_mz),
                         adduct=str(r.adduct) if r.adduct else 'unknown', ce=ce, cen=cen, mode=1 if 'pos' in str(r.ionization_mode).lower() else -1))
    spec = spec[:16]; items_s = [item(s['mz'], s['it'], s['prec'], s['adduct'], s['ce'], s['mode'], s['cen']) for s in spec]; items_m = []
    for md in (1, -1):
        grp = [s for s in spec if s['mode'] == md]
        if not grp: continue
        mm, ii = merge_spectra([(s['mz'], s['it']) for s in grp]); prec = float(np.median([s['prec'] for s in grp])); ces = [s['ce'] for s in grp if s['ce'] == s['ce']]
        ads = [s['adduct'] for s in grp]; pmz, pit = fpnet.prep_peaks(mm, ii, prec)
        items_m.append(dict(mz=pmz, it=pit, prec=prec, adduct_ix=chem.adduct_index(max(set(ads), key=ads.count)), ce=float(np.mean(ces)) if ces else 0.0,
                            ce_known=float(bool(ces)), n_merged=min(sum(s['cen'] for s in grp), 8), mode=float(md)))
    return items_s, items_m


@torch.no_grad()
def logits(model, items_s, items_m):
    dt = fpnet.autocast_dtype(dev); out = []
    for items in (items_s, items_m):
        args = fpnet.collate(items, dev)
        with torch.autocast(dev, dtype=dt):
            z, _ = model(*args)
        out.append(z.float().mean(0))
    return 0.5 * (out[0] + out[1])


T = pq.read_table(a.test).to_pandas(); model = fpnet.load_model(a.ckpt, dev).eval(); Z = {}
for m, g in T.groupby('molecule_id', sort=False):
    try: Z[str(m)] = logits(model, *query_items(g)).cpu().numpy().astype(np.float16)
    except Exception as e: print('fp_query_z: skipped', m, repr(e), flush=True)
np.savez(a.out, **Z); print(f'[fp_query_z {time.time() - t0:.0f}s] z for {len(Z)} molecules -> {a.out}', flush=True)
