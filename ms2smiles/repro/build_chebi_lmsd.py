"""(12-12 midx2) Rebuild of the ChEBI + LIPID MAPS candidate bank that Engine 2 (frozen cell 32) reads:
dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/casmi-chebi-lmsd-structures (by sergiomalv, CC BY 4.0; build script not
published, procedure in its ATTRIBUTION.md / stats.json). Inputs are only the two public CC BY 4.0 sources:
  ChEBI release 255 chebi.sdf.gz (EBI FTP archive rel255, the release named in ATTRIBUTION.md)
  LIPID MAPS LMSD.sdf.zip (lipidmaps.org; only the current release is downloadable, the original used the 2026-10-03 one)
and the public COCONUT candidate keys (prvsiyan/coconut-casmi26-candidates coco_meta.pkl) for the "not in COCONUT" filter.
Procedure (ATTRIBUTION.md): RDKit 2026.03.3; ChEBI 2/3-star; largest organic fragment, uncharged; entries with dummy atoms /
R-groups, isotopes or no carbon dropped; key = standard InChIKey first block; first occurrence kept (ChEBI in file order, then
LMSD); keys present in COCONUT removed; neutral monoisotopic mass; 6,930-bit packed fingerprint = Engine 2's fp_and_mass
(Morgan r2 4096 + Morgan r3 4096 + RDKit path 2048 + MACCS, prvsiyan's fp_bits.npy selection).
No competition data is read.
  python build_chebi_lmsd.py --chebi chebi.sdf.gz --lmsd LMSD.sdf.zip --coco_meta coco_meta.pkl --fp_bits fp_bits.npy --out OUT_DIR
         [--limit N] [--compare ORIG_DIR]"""
import argparse, gzip, io, json, os, pickle, sys, time, zipfile
from collections import Counter
from multiprocessing import Pool
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')
G = {}


def _init(bits_path):
    G['bits'] = np.load(bits_path)
    G['m2'] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    G['m3'] = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=4096)
    G['rk'] = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048, maxPath=6)
    G['lf'] = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)
    G['un'] = rdMolStandardize.Uncharger()


def process(item):
    """item = (source, source_id, star, molblock or None) -> (status, record or None)"""
    src, sid, star, mb = item
    if not mb or not mb.strip():
        return 'empty', None
    m = Chem.MolFromMolBlock(mb)
    if m is None:
        return f'{src} parse', None
    if any(a.GetAtomicNum() == 0 for a in m.GetAtoms()):
        return 'dummy/R-group', None
    if any(a.GetIsotope() for a in m.GetAtoms()):
        return 'isotope', None
    try:
        m = G['un'].uncharge(G['lf'].choose(m))
    except Exception:
        return 'standardise', None
    if not any(a.GetAtomicNum() == 6 for a in m.GetAtoms()):
        return 'no carbon', None
    smi = Chem.MolToSmiles(m)
    m2 = Chem.MolFromSmiles(smi)
    if m2 is None:
        return 'reparse', None
    ik = Chem.MolToInchiKey(m2)
    if not ik:
        return 'no inchikey', None
    fp = np.concatenate([G['m2'].GetFingerprintAsNumPy(m2).astype(np.uint8), G['m3'].GetFingerprintAsNumPy(m2).astype(np.uint8),
                         G['rk'].GetFingerprintAsNumPy(m2).astype(np.uint8), np.array(MACCSkeys.GenMACCSKeys(m2), dtype=np.uint8)])[G['bits']]
    return 'ok', (ik[:14], smi, src, sid, star, float(ExactMolWt(m2)), np.packbits(fp))


def sdf_records(fh):
    """split an SDF stream into (molblock, {prop: value}) without RDKit (keeps file order, tolerant to bad blocks)"""
    buf = []
    for line in fh:
        if line.startswith('$$$$'):
            txt = ''.join(buf); buf = []
            i = txt.find('M  END')
            mb = txt[:i + 6] if i >= 0 else ''
            props, key = {}, None
            for l in txt[i + 6:].splitlines() if i >= 0 else []:
                if l.startswith('> '):
                    key = l[l.find('<') + 1:l.rfind('>')]; props[key] = ''
                elif key is not None and l.strip():
                    props[key] = (props[key] + '\n' + l) if props[key] else l
            yield mb, props
        else:
            buf.append(line)


def chebi_items(path, limit):
    n = 0
    with io.TextIOWrapper(gzip.open(path), encoding='utf-8', errors='replace') as fh:
        for mb, p in sdf_records(fh):
            star = (p.get('Star') or p.get('STAR') or p.get('star') or '').strip()
            sid = (p.get('ChEBI ID') or '').strip()
            if star not in ('2', '3'):
                continue
            yield ('ChEBI', sid, star, mb); n += 1
            if limit and n >= limit: return


def lmsd_items(path, limit):
    n = 0
    with zipfile.ZipFile(path) as z:
        name = [x for x in z.namelist() if x.lower().endswith('.sdf')][0]
        with io.TextIOWrapper(z.open(name), encoding='utf-8', errors='replace') as fh:
            for mb, p in sdf_records(fh):
                yield ('LIPID MAPS LMSD', (p.get('LM_ID') or '').strip(), '', mb); n += 1
                if limit and n >= limit: return


def main():
    ap = argparse.ArgumentParser()
    for k in ('chebi', 'lmsd', 'coco_meta', 'fp_bits', 'out'): ap.add_argument('--' + k, required=True)
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--workers', type=int, default=8); ap.add_argument('--compare')
    a = ap.parse_args(); t0 = time.time(); os.makedirs(a.out, exist_ok=True)
    assert rdBase.rdkitVersion == '2026.03.3', rdBase.rdkitVersion
    st, recs = Counter(), []
    with Pool(a.workers, initializer=_init, initargs=(a.fp_bits,)) as pool:
        for name, items in (('chebi', chebi_items(a.chebi, a.limit)), ('lmsd', lmsd_items(a.lmsd, a.limit))):
            k0 = len(recs)
            for s, r in pool.imap(process, items, chunksize=256):
                st[s] += 1
                if r is not None: recs.append(r)
            st[f'standardised_{name}'] = len(recs) - k0
            print(name, 'done', len(recs) - k0, f'{time.time() - t0:.0f}s', flush=True)
    seen, uniq = set(), []
    for r in recs:
        if r[0] not in seen: seen.add(r[0]); uniq.append(r)
    st['unique'] = len(uniq)
    coco = set(pickle.load(open(a.coco_meta, 'rb'))['keys'])
    new = [r for r in uniq if r[0] not in coco]
    st['new_vs_coconut'] = len(new); st['new_chebi'] = sum(r[2] == 'ChEBI' for r in new); st['new_lmsd'] = len(new) - st['new_chebi']
    meta = dict(keys=[r[0] for r in new], smiles=[r[1] for r in new], source=[r[2] for r in new], src_id=[r[3] for r in new], star=[r[4] for r in new])
    mass = np.array([r[5] for r in new], np.float64); fp = np.stack([r[6] for r in new]) if new else np.zeros((0, 867), np.uint8)
    pickle.dump(meta, open(f'{a.out}/bio_meta.pkl', 'wb'), protocol=4); np.save(f'{a.out}/bio_mass.npy', mass); np.save(f'{a.out}/bio_fp.npy', fp)
    pd.DataFrame(dict(inchikey14=meta['keys'], smiles=meta['smiles'], source=meta['source'], source_id=meta['src_id'], chebi_star=meta['star'],
                      monoisotopic_mass=mass)).to_parquet(f'{a.out}/bio_structures.parquet', index=False)
    st['rdkit'] = rdBase.rdkitVersion; st['seconds'] = round(time.time() - t0)
    json.dump(dict(st), open(f'{a.out}/stats.json', 'w'), indent=1); print(json.dumps(dict(st)), flush=True)
    if a.compare:
        o = pd.read_parquet(f'{a.compare}/bio_structures.parquet'); n = pd.read_parquet(f'{a.out}/bio_structures.parquet')
        ofp = np.load(f'{a.compare}/bio_fp.npy', mmap_mode='r'); nfp = np.load(f'{a.out}/bio_fp.npy')
        if a.limit:   # partial build: compare only ids we processed
            o = o[o.source_id.isin(set(n.source_id))]
        oi = dict(zip(o.inchikey14, o.index)); ni = dict(zip(n.inchikey14, n.index)); sh = sorted(set(oi) & set(ni))
        cmp = dict(orig=len(o), rebuilt=len(n), shared=len(sh), only_orig=len(set(oi) - set(ni)), only_rebuilt=len(set(ni) - set(oi)),
                   smiles_equal=float(np.mean([o.smiles[oi[k]] == n.smiles[ni[k]] for k in sh])) if sh else None,
                   fp_equal=float(np.mean([np.array_equal(ofp[oi[k]], nfp[ni[k]]) for k in sh])) if sh else None,
                   source_id_equal=float(np.mean([o.source_id[oi[k]] == n.source_id[ni[k]] for k in sh])) if sh else None,
                   mass_maxdiff=float(max(abs(o.monoisotopic_mass[oi[k]] - n.monoisotopic_mass[ni[k]]) for k in sh)) if sh else None)
        json.dump(cmp, open(f'{a.out}/compare.json', 'w'), indent=1); print('COMPARE', json.dumps(cmp), flush=True)


if __name__ == '__main__':
    main()
