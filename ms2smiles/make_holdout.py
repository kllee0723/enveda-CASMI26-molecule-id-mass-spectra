"""Eval set v4: 3 disjoint groups (A, B, C) of 400 molecules, each tims 240 / np 77 / npex 83, of which 38 / 13 / 13 simulate class 1.
Identity = identity_group of the public identity-disjoint folds (stored key or scorer key shared), so tautomer aliases stay together.
class 2: every spectrum of the identity group leaves training. class 1: only the query library's spectra leave; spectra from other
libraries stay, and a candidate is rejected if any kept spectrum has the same m/z list as a query spectrum (libraries copy each other).
Membership in PubChem / COCONUT is stored per molecule; the class-3 simulation masks the group from every database at evaluation time.
  .venv/bin/python -W ignore ms2smiles/make_holdout.py
Output: work/ms2smiles/eval_v4/holdout.parquet, drop_rows.npy (row numbers of meta.parquet that leave training), summary.json
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors as RD
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from train_fp import neutral_mass, NP_EXAMPLES, ENVEDA, WORK
RDLogger.DisableLog('rdApp.*')
B = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/public_backup/datasets'
FOLDS = f'{B}/dmitriigluzdov__casmi26-natural-product-panel-benchmark/casmi26-identity-disjoint-validation-folds/structures.parquet'
PP = f'{B}/dmitriigluzdov__casmi26-pubchem-popularity-prior/'
NP_LIBS = {'riken', 'gnps', 'massbank', 'mona', 'msdial', 'spectraverse', 'masaryk'}
SEED, GROUPS = 20261106, 'ABC'
QUOTA = {'tims': (240, 38), 'np': (77, 13), 'npex': (83, 13)}
OUT = WORK / 'ms2smiles' / 'eval_v4'


def main():
    OUT.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(SEED)
    meta = pd.read_parquet(WORK / 'meta.parquet', columns=['struct_idx', 'ingest_lib', 'precursor_mz', 'adduct'])
    st = pd.read_parquet(WORK / 'structs.parquet', columns=['inchikey14', 'normalized_smiles', 'fold'])
    fo = pd.read_parquet(FOLDS, columns=['inchikey14', 'identity_group', 'fold_identity', 'fold_scaffold']).drop_duplicates('inchikey14')
    st = st.merge(fo, on='inchikey14', how='left', validate='one_to_one'); assert st.identity_group.notna().all()
    p = np.load(WORK / 'peaks.npz'); ind, mz = p['indptr'], p['mz']
    ok = ~np.isnan(neutral_mass(meta.precursor_mz.values, meta.adduct.values))
    gid = st.identity_group.values[meta.struct_idx.values]
    rows = pd.DataFrame({'row': np.arange(len(meta)), 'g': gid, 's': meta.struct_idx.values, 'lib': meta.ingest_lib.values, 'ok': ok})
    by = {g: d for g, d in rows.groupby('g', sort=True)}
    libs = {g: set(d.lib) for g, d in by.items()}
    usable = {g: set(d.lib[d.ok]) for g, d in by.items()}
    gs = np.array(sorted(by))

    def sig(r):
        return tuple(np.round(mz[ind[r]:ind[r + 1]], 2).tolist())

    def class1_ok(g, q):
        d = by[g]; a = {sig(r) for r in d.row[d.lib == q]}; b = {sig(r) for r in d.row[d.lib != q]}
        return not (a & b) and (d.lib != q).any()

    def qlib(vset, g):
        if vset == 'tims':
            return ENVEDA
        if vset == 'npex':
            return NP_EXAMPLES
        return rng.choice(sorted(usable[g] & NP_LIBS))

    elig = {'tims': [g for g in gs if ENVEDA in usable[g] and NP_EXAMPLES not in libs[g]],
            'npex': [g for g in gs if NP_EXAMPLES in usable[g]],
            'np': [g for g in gs if usable[g] & NP_LIBS and not libs[g] & {ENVEDA, NP_EXAMPLES}]}
    print({k: len(v) for k, v in elig.items()}, flush=True)
    out, stats = [], {}
    for vset in ('npex', 'tims', 'np'):  # npex first: it is the scarce set
        n, n1 = QUOTA[vset]; order = rng.permutation(elig[vset]).tolist(); c1, rej = [], 0
        for g in order:
            if len(c1) == n1 * 3:
                break
            q = qlib(vset, g)
            if class1_ok(g, q):
                c1.append((g, q))
            elif (by[g].lib != q).any():
                rej += 1
        taken = {g for g, _ in c1}
        c2 = [(g, qlib(vset, g)) for g in order if g not in taken][:(n - n1) * 3]
        assert len(c1) == n1 * 3 and len(c2) == (n - n1) * 3, (vset, len(c1), len(c2))
        stats[vset + '_class1_rejected_duplicate_spectra'] = rej
        for cls, items, m in ((1, c1, n1), (2, c2, n - n1)):
            for i, (g, q) in enumerate(items):
                d = by[g]; d = d[(d.lib == q) & d.ok]; s = int(d.s.value_counts().idxmax())
                out.append(dict(group=GROUPS[i // m], vset=vset, cls=cls, identity_group=int(g), struct_idx=s, query_lib=str(q), n_query=int((d.s == s).sum())))
    H = pd.DataFrame(out); assert H.identity_group.is_unique
    H['inchikey14'] = st.inchikey14.values[H.struct_idx]; H['smiles'] = st.normalized_smiles.values[H.struct_idx]
    H['fold_identity'] = st.fold_identity.values[H.struct_idx].astype(int); H['fold_scaffold'] = st.fold_scaffold.values[H.struct_idx].astype(int); H['scaffold_fold_prep'] = st.fold.values[H.struct_idx]

    mols = [Chem.MolFromSmiles(s) for s in H.smiles]
    H['mass'] = [Descriptors.ExactMolWt(m) for m in mols]; H['rings'] = [RD.CalcNumRings(m) for m in mols]; H['sp3'] = [RD.CalcFractionCSP3(m) for m in mols]
    H['scorer_key'] = [Chem.MolToInchiKey(m)[:14] for m in mols]

    # membership: any stored key of the identity group, or the scorer key
    members = {int(g): set(d.inchikey14) for g, d in st[st.identity_group.isin(H.identity_group)].groupby('identity_group')}
    keys_of = {r.identity_group: members[r.identity_group] | {r.scorer_key} for r in H.itertuples()}
    K = np.array(sorted(set().union(*keys_of.values())), dtype='S14'); pc = set()
    for pre in ('pc_', 'delta_pc_', 'growth_pc_'):
        ik = np.load(PP + pre + 'ik14.npy', mmap_mode='r')
        for s in range(0, len(ik), 10_000_000):
            c = np.asarray(ik[s:s + 10_000_000]); j = np.minimum(np.searchsorted(K, c), len(K) - 1)
            pc.update(x.decode() for x in c[K[j] == c])
    # the public coco_meta.pkl leaves out structures already in the pool (train + COCONUT), so use the full COCONUT key list
    ck = set(np.load(WORK / 'coconut_ik14.npy', allow_pickle=True).astype(str).tolist())
    H['in_pubchem'] = [bool(keys_of[g] & pc) for g in H.identity_group]; H['in_coconut'] = [bool(keys_of[g] & ck) for g in H.identity_group]
    assert H.in_coconut.any()
    H['mask_keys'] = [sorted(keys_of[g]) for g in H.identity_group]

    # rows that leave training
    drop = []
    for r in H.itertuples():
        d = by[r.identity_group]; drop.append(d.row[d.lib == r.query_lib].values if r.cls == 1 else d.row.values)
    drop = np.unique(np.concatenate(drop))
    # the rest of enveda-np-examples never trains (one npex molecule stays unused, as before)
    drop = np.union1d(drop, rows.row[rows.lib == NP_EXAMPLES].values)
    H.to_parquet(OUT / 'holdout.parquet'); np.save(OUT / 'drop_rows.npy', drop)

    chk = rows[~rows.row.isin(drop)]
    c2g = set(H.identity_group[H.cls == 2])
    assert not set(chk.g) & c2g
    c1 = H[H.cls == 1]
    assert all(not ((chk.g == r.identity_group) & (chk.lib == r.query_lib)).any() for r in c1.itertuples())
    stats |= dict(seed=SEED, molecules=len(H), rows_total=len(rows), rows_dropped=len(drop), rows_dropped_share=len(drop) / len(rows), structures_fully_removed=int(st.identity_group.isin(c2g).sum()),
                  class1_groups_with_training_spectra=int(c1.identity_group.isin(set(chk.g)).sum()))
    json.dump(stats, open(OUT / 'summary.json', 'w'), indent=1); print(stats)
    T = H.assign(acyclic=H.rings == 0, spectra=H.n_query)
    print(T.groupby(['group', 'vset', 'cls']).size().unstack(['vset', 'cls']).to_string())
    print(T.groupby('vset').agg(n=('mass', 'size'), mass=('mass', 'mean'), sp3=('sp3', 'mean'), rings=('rings', 'mean'), acyclic=('acyclic', 'mean'), query_spectra=('spectra', 'mean'), in_pubchem=('in_pubchem', 'mean'), in_coconut=('in_coconut', 'mean')).round(3).to_string())
    print(T.groupby('group').agg(mass=('mass', 'mean'), sp3=('sp3', 'mean'), rings=('rings', 'mean'), acyclic=('acyclic', 'mean'), in_pubchem=('in_pubchem', 'mean'), in_coconut=('in_coconut', 'mean')).round(3).to_string())
    print('in neither database:', T[~T.in_pubchem & ~T.in_coconut].groupby(['vset', 'cls']).size().to_dict())
    print('query libraries of np:', T[T.vset == 'np'].query_lib.value_counts().to_dict())
    print('identity folds:', T.fold_identity.value_counts().sort_index().to_dict())


if __name__ == '__main__':
    main()
