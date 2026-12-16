"""(11-15 user "80ev的dreams拟合谱，glacier还没有训过？" -> "准备数据，先不要开训") GLACIER training rows from CE-fill 80 eV spectra.
Why: npex route test (ce_route_eval.py): CE-fill v4u from REAL spectra at 80 eV 0.817 vs GLACIER C base 0.675 (+0.143); real timsTOF 80 eV
exists only in npex (enveda-180 has 20 / 40 / 60 eV and merged lists), and external QTOF 80 eV hurt (GLACIER.md 11-10).
  gen  OUT   (GPU, arc26)  every enveda-180 (structure, adduct) group of groups_v4 with >= 1 real single-energy spectrum, eval molecules out
             (the GLACIER pool's set: base2/test.jsonl + ce80_test/test_B_npex.jsonl, InChIKey-14), precursor m/z <= 1200 -> one 80 eV spectrum
             predicted by CE-fill v4u from up to MAXIN (4) single-energy spectra, highest energies first (= cont12_ce80.py), ALL peaks >= 0.1 %
             of the max kept (GLACIER.md: keep every peak when simulating; the label step keeps the top 50 as for real rows).
             Writes the layout glacier_ft_data6.py reads (run it with cwd OUT): OUT/work/{meta.parquet, structs.parquet (link), peaks.npz},
             OUT/lab/missing.parquet, plus OUT/gen_info.parquet (q, sid, ik, adduct, input energies).
  label      (CPU) cd OUT && GL_DEPTH=4 GL_PPM=10 python ms2smiles/glacier_ft_data6.py <ms-pred src> lab <workers>   -> OUT/lab/extra.jsonl
             (labelling rules: >= 60 eV depth 4; enveda-type spectra 10 ppm, no m/z < 60 cut)
  pool OUT   (CPU) label rows -> the pool5 rules: layer 2 for 10 ppm sets (ex >= 0.6, >= 3 explained peaks, left60 >= 0.5), precursor m/z <= 1200,
             precursor within 50 ppm of structure + adduct (data contract 1), fragments with > 4 breakpoints dropped; enveda-type row (no m/z < 60
             cut, no 'instr' key = the enveda slot). -> OUT/pool.jsonl (pool5 row format + gen='cefill_v4u_80') and OUT/pool.parquet.
             Names are 'G<q>' (q = row of OUT/work/meta.parquet), so they never collide with pool5's 'R<q>'.
Mixing with pool5 and the training recipe are decided at training time (not here)."""
import json, os, sys, time, collections
import numpy as np, pandas as pd
mode, OUT = sys.argv[1], sys.argv[2]
TEST_ADDUCTS = {'[M+H]+', '[M-H]-', '[M+CH2O2-H]-', '[M+NH4]+', '[M+Na]+', '[M-H2O+H]+', '[M+K]+', '[M-2H2O+H]+', '[M+Cl]-', '[M-H2O-H]-'}
REPO = '/home/ri/Dev/CASMI'; M ='/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/magma_smoke'


def eval_keys():
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*'); ev = set()
    for f in ('/base2/test.jsonl', '/ce80_test/test_B_npex.jsonl'):
        for l in open(M + f):
            m = Chem.MolFromSmiles(json.loads(l)['smiles'])
            if m: ev.add(Chem.MolToInchiKey(m)[:14])
    return ev


def gen():
    sys.argv = [sys.argv[0], '--v4']
    import torch
    sys.path.insert(0, f'{REPO}/ms2smiles'); import cefill_train as CF
    t0 = time.time(); data = CF.Data(); ev = eval_keys(); C = collections.Counter(); G = {}
    for g in data.G1:
        if g['lib'] != 'enveda-180': continue
        C['enveda-180 groups'] += 1
        if not any(len(c) == 1 for c in g['cs']): C['no single-energy spectrum'] += 1; continue
        if g['ik'] in ev: C['eval molecule'] += 1; continue
        if g['prec'] > 1200: C['precursor m/z > 1200'] += 1; continue
        if g['adduct'] not in TEST_ADDUCTS: C['not a test adduct (dimers etc.; no GLACIER slot)'] += 1; continue
        G.setdefault((g['sid'], g['adduct']), g)
    keys = sorted(G); C['(structure, adduct) to predict'] = len(keys)
    if os.environ.get('CE80_LIMIT'): keys = keys[:int(os.environ['CE80_LIMIT'])]; C['smoke limit'] = len(keys); print(dict(C), f'| eval keys {len(ev)} | {time.time() - t0:.0f}s', flush=True)
    model = CF.CEFill().to('cuda'); model.load_state_dict(torch.load(CF.W / 'v4u/model.pt', map_location='cuda'), strict=False); model.eval()
    rng = np.random.default_rng(0); meta, info, ip, MZ, IT = [], [], [0], [], []
    for s in range(0, len(keys), 64):
        E, kk = [], []
        for k in keys[s:s + 64]:
            g = G[k]; singles = [q for q, c in enumerate(g['cs']) if len(c) == 1]; ins = sorted(sorted(singles, key=lambda q: -g['ces'][q])[:CF.MAXIN])
            tm, ti = data.spec(g, ins[-1]); E.append(data.example(g, None, ins, rng, None, target=(tm, ti, 80.0))); kk.append(k)
        def run(ex):
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                return list(model(CF.collate(ex, 'cuda')).float().cpu().numpy())
        try:
            P = run(E)
        except torch.OutOfMemoryError:   # (11-15) a batch with very many candidates: one group at a time
            torch.cuda.empty_cache(); P = [run([e])[0] for e in E]; C['batches retried one by one (OOM)'] += 1
        for k, e, p in zip(kk, E, P):
            cm, v = np.asarray(e['cm'], float), np.clip(p[:len(e['cm'])], 0, None)
            if v.max() <= 0: C['empty prediction'] += 1; continue
            v = v / v.max(); keep = np.flatnonzero(v >= 0.001); keep = keep[np.argsort(cm[keep])]
            if len(keep) < 3: C['< 3 peaks'] += 1; continue
            g = G[k]; meta.append((int(k[0]), 'enveda-180', float(g['prec']), k[1], 80.0)); MZ.append(cm[keep]); IT.append(v[keep]); ip.append(ip[-1] + len(keep))
            info.append((len(meta) - 1, int(k[0]), g['ik'], k[1], json.dumps([g['ces'][q] for q in e.get('ins', [])] or [float(x) for x in e['ces']])))
        if (s // 64) % 300 == 0: print(f'  predicted {min(s + 64, len(keys)):,} / {len(keys):,} ({time.time() - t0:.0f}s)', flush=True)
    os.makedirs(f'{OUT}/work', exist_ok=True); os.makedirs(f'{OUT}/lab', exist_ok=True)
    mt = pd.DataFrame(meta, columns=['struct_idx', 'ingest_lib', 'precursor_mz', 'adduct', 'ce']); mt.to_parquet(f'{OUT}/work/meta.parquet')
    np.savez(f'{OUT}/work/peaks.npz', indptr=np.array(ip, np.int64), mz=np.concatenate(MZ).astype(np.float64), intensity=np.concatenate(IT).astype(np.float32))
    if not os.path.exists(f'{OUT}/work/structs.parquet'): os.symlink(f'{REPO}/work/structs.parquet', f'{OUT}/work/structs.parquet')
    mt[['struct_idx', 'adduct', 'ce']].to_parquet(f'{OUT}/lab/missing.parquet')
    pd.DataFrame(info, columns=['q', 'sid', 'ik', 'adduct', 'input_ces']).to_parquet(f'{OUT}/gen_info.parquet')
    n = np.diff(ip); C['spectra written'] = len(mt); print(dict(C), '| peaks per spectrum median', int(np.median(n)), 'p90', int(np.percentile(n, 90)), '| adducts', mt.adduct.value_counts().to_dict(), f'| {time.time() - t0:.0f}s', flush=True)


def pool():
    sys.path.insert(0, f'{REPO}/ms2smiles'); os.chdir(REPO)
    import label_filter_stats as S, synth_frag as SF
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*'); S.PPM = 10
    L = open(f'{OUT}/lab/extra.jsonl').readlines(); st = pd.read_parquet(f'{REPO}/work/structs.parquet', columns=['exact_mass']).exact_mass.values
    mt = pd.read_parquet(f'{OUT}/work/meta.parquet'); AL = {'[M+CHO2]-': '[M+CH2O2-H]-', '[M+H-2H2O]+': '[M-2H2O+H]+'}; C = collections.Counter(); C['label rows'] = len(L); C['asked'] = len(mt)
    out, par = open(f'{OUT}/pool.jsonl', 'w'), []
    for l in L:
        r = S.one(l)
        if r is None: C['unparsable / no fragments'] += 1; continue
        q, left, ex, nex, npk, prec = r
        if not (ex >= 0.6 and nex >= 3): C['layer 2: ex / peaks'] += 1; continue
        if left < 0.5: C['left60 < 0.5'] += 1; continue
        if prec > 1200: C['m/z > 1200'] += 1; continue
        d = json.loads(l); si = int(mt.struct_idx.values[q]); a = AL.get(d['adduct'], d['adduct'])
        th = st[si] + SF.ADDUCTS[a][0] if a in SF.ADDUCTS else np.nan
        if th == th and abs(prec - th) / th * 1e6 > 50: C['precursor error > 50 ppm'] += 1; continue
        m = Chem.MolFromSmiles(d['smiles']); nb = [0] * m.GetNumAtoms()
        for b in m.GetBonds():
            i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx(); nb[i] |= 1 << j; nb[j] |= 1 << i
        fr = []
        for f in d['frags']:   # = glacier_pool.row: breakpoints = atoms in the fragment with a bond leaving it
            x = int(f); c = 0; y = x; i = 0
            while y:
                if y & 1 and nb[i] & ~x: c += 1
                y >>= 1; i += 1
            if c <= 4: fr.append(f)
        C['fragments dropped (> 4 breakpoints)'] += len(d['frags']) - len(fr)
        if not fr: C['no fragment left'] += 1; continue
        o = dict(name=f'G{q}', smiles=d['smiles'], adduct=d['adduct'], ce=d['ce'], prec=d['prec'], frags=fr, raw=d['raw'], lib='enveda-180', ic='timsTOF', ppm=10, ex=round(ex, 3), gen='cefill_v4u_80')
        out.write(json.dumps(o) + '\n'); par.append((q, si, d['adduct'], d['ce'], 'enveda-180', 'timsTOF', 10, prec, round(ex, 3), nex)); C['pool rows'] += 1
    out.close(); K = pd.DataFrame(par, columns=['q', 'si', 'adduct', 'ce', 'lib', 'ic', 'ppm', 'prec', 'ex', 'nex']); K.to_parquet(f'{OUT}/pool.parquet')
    print(dict(C)); print('molecules', K.si.nunique(), '| adducts', K.adduct.value_counts().to_dict(), '| ex median', round(K.ex.median(), 3), '| explained peaks median', int(K.nex.median()))


{'gen': gen, 'pool': pool}[mode]()
