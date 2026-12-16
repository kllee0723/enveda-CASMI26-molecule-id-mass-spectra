"""Fragment pre-training rows cut from SMILES (no chemistry judged: the model only sees every fragment and intensity once; reading
real spectra is the job of the thinking SFT that follows). Two steps:

  cache: per structure the atom masks of its fragments, into binary shards (5.5 KB per structure on average).
         Pool: the --src rows' answers, one per InChIKey-14, without the --exclude molecules, mixtures, charged molecules, elements outside
         ORDER and masses above --max_mass. Fragment: a connected piece after cutting at most 4 bonds with all its inner bonds kept (no ring
         opening). All 1 and 2-bond cuts; 3 and 4-bond cuts are sampled above --budget combinations (46% of the structures, all above 40
         heavy atoms). Real fold-0 spectra, excl. precursor: <= 3 cuts explain 85% of strong peaks / 71% of all, <= 4 90% / 79%.
  rows:  two rows per structure from one draw of its fragments:
         spectra row:   prompt = mass, formula half of the time, 1-4 spectra, 'Annotate the peaks:';
                        answer = <think> at most --max_lines peaks, strongest first, '<m/z> <ion formula> <fragment SMILES>' </think>
         fragments row: prompt = mass, the same lines shuffled with a --noise share from another molecule, SMILES prompt;
                        answer = '<formula>\n<SMILES>', 50:50 canonical prompt + answer / plain prompt + random spelling

Draw: 8-32 fragments per spectrum, by size (heavy atoms) in the shares of real peaks by m/z / precursor (SIZE_SHARE: enveda-180, top 32 peaks, 60000
spectra; uniform draws would give 5 times too many fragments above 90%). Neutral H: own H +- cuts, with --h_extra_p two more either way. Intensities random.
Isotopes: --iso_p of the peaks are 13C (37Cl / 81Br when the fragment holds Cl / Br), written with the suffix '+13C' / '+37Cl'.
Spectra as enveda-180 / test: spectra per molecule 14 / 24 / 25 / 37% (test), adducts per molecule 62 / 35 / 3% (enveda), collision energies 20 / 40 / 60
eV 17 / 56 / 27% (stepped written as 40 eV), precursor peak 57%, a peak above precursor + 0.5 Da 58% (test keeps them up to + 2 Da). Not annotated.
Adducts: chosen by structure, P(adduct | functional groups, mass) of fit_adduct_multi.py with one factor per adduct so that the pool's shares are the
targets: rare adducts --rare_share each, so that all are seen, the rest 78:22 [M+H]+ / [M-H]-. Water losses need that many O atoms and only change the precursor.
Carriers (real-spectrum test 2026-11-05, 48-250 molecules per adduct from train_fold0_v2, <= 4 cuts; rate of peaks that the plain proton table leaves
unexplained and that the carrier explains, real vs mismatched spectrum): only Na stays on fragments, 0.206 vs 0.096 in [M+Na]+, about as many peaks as the
proton table's excess; K 0.065 vs 0.076, NH4 0.149 vs 0.135, Cl 0.132 vs 0.135, formate 0.138 vs 0.211: no evidence, so these lose the adduct.

  python ms2smiles/synth_frag.py cache --src a.jsonl b.jsonl --exclude val.jsonl --out_dir D
  python ms2smiles/synth_frag.py rows --cache D --policy work/ms2smiles/adduct_multi.json --n 1000000 --out rows.jsonl

--npex_int (2026-11-06): each spectrum takes the intensities of a random enveda-np-examples spectrum (floor 0.1%, top 64, so at most 64 peaks and the npex peak
count), assigned to its m/z at random; --sqrt writes sqrt(I), which the encoder's linear byte can resolve (0.1% -> 8). --exclude_keys: json list of InChIKey-14 left
out of the pairs and of the noise lines. --split writes <out>_spectra.jsonl and <out>_fragments.jsonl.
"""
import argparse, base64, glob, itertools, json, random, re, struct, sys, zlib
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
from synth_think import MASS, E_MASS, PROTON, ORDER, SYSTEM, MIN_MZ, hill
from build_sim_rows import adduct_features, ADDUCT_SMARTS

PLAIN, CANON = 'SMILES of the molecule:', 'Canonical SMILES of the molecule:'
ANNOTATE = 'Annotate the peaks:'
H2O, C13, CL37 = 18.0105647, 1.00335484, 1.99704990
# adduct -> (precursor shift from the neutral mass, positive mode, O atoms needed)
ADDUCTS = {'[M+H]+': (PROTON, True, 0), '[M-H]-': (-PROTON, False, 0), '[M+Na]+': (MASS['Na'] - E_MASS, True, 0),
           '[M+CH2O2-H]-': (46.00547931 - PROTON, False, 0), '[M+NH4]+': (14.0030740052 + 3 * MASS['H'] + PROTON, True, 0),
           '[M-H2O+H]+': (PROTON - H2O, True, 1), '[M+Cl]-': (MASS['Cl'] + E_MASS, False, 0), '[M+K]+': (MASS['K'] - E_MASS, True, 0),
           '[M-2H2O+H]+': (PROTON - 2 * H2O, True, 2), '[M-H2O-H]-': (-PROTON - H2O, False, 1)}
KEEP_METAL = {'[M+Na]+': ('Na', 0.5)}
CES, CE_P = ['20 eV', '40 eV', '60 eV'], [0.17, 0.56, 0.27]
P_PRECURSOR, P_ABOVE = 0.57, 0.58
N_SPEC_P, N_ADDUCT_P = (0.14, 0.24, 0.25, 0.37), (0.62, 0.35, 0.03)
SIZE_EDGES, SIZE_SHARE = (0.6, 0.7, 0.8, 0.9), (0.824, 0.076, 0.045, 0.035, 0.020)
ALCOHOL = None
POLICY = {}
NPEX, EXCL = [], set()


def adduct_x(m):
    """adduct_features + aliphatic hydroxyl (water losses) and O count / 10."""
    from rdkit import Chem
    global ALCOHOL
    if ALCOHOL is None:
        ALCOHOL = Chem.MolFromSmarts('[CX4][OX2H1]')
    return np.r_[adduct_features(m), float(m.HasSubstructMatch(ALCOHOL)), sum(a.GetAtomicNum() == 8 for a in m.GetAtoms()) / 10]


def enum_fragments(m, seed, max_cuts, budget):
    """{atom mask: bonds leaving it} of the pieces left by cutting at most max_cuts bonds, inner bonds all kept."""
    n = m.GetNumAtoms()
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in m.GetBonds()]
    adj = [0] * n
    for a, b in bonds:
        adj[a] |= 1 << b
        adj[b] |= 1 << a
    rng, out, whole = random.Random(seed), {}, (1 << n) - 1
    for k in range(1, max_cuts + 1):
        if k > len(bonds):
            break
        total = 1
        for i in range(k):
            total = total * (len(bonds) - i) // (i + 1)
        combos = itertools.combinations(range(len(bonds)), k) if k <= 2 or total <= budget else \
            (rng.sample(range(len(bonds)), k) for _ in range(budget))
        for c in combos:
            cut = list(adj)
            for i in c:
                a, b = bonds[i]
                cut[a] &= ~(1 << b)
                cut[b] &= ~(1 << a)
            rest = whole
            while rest:
                f = front = rest & -rest
                while front:
                    x = front & -front
                    front ^= x
                    new = cut[x.bit_length() - 1] & ~f
                    f |= new
                    front |= new
                rest &= ~f
                if f == whole:
                    continue
                inner = [(f >> bonds[i][0] & 1) + (f >> bonds[i][1] & 1) for i in c]
                if 2 not in inner:
                    cuts = sum(inner)
                    if cuts < out.get(f, 99):
                        out[f] = cuts
    return out


def cache_one(job):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    smi, seed, max_cuts, budget = job
    m = Chem.MolFromSmiles(smi)
    frags = enum_fragments(m, seed, max_cuts, budget)
    if not frags:
        return None
    nb = (m.GetNumAtoms() + 7) // 8
    blob = zlib.compress(b''.join(k.to_bytes(nb, 'little') + bytes([c]) for k, c in frags.items()), 6)
    s = smi.encode()
    return struct.pack('<II', len(s), len(blob)) + s + blob


def read_shard(path):
    with open(path, 'rb') as f:
        while True:
            h = f.read(8)
            if not h:
                return
            a, b = struct.unpack('<II', h)
            yield f.read(a).decode(), f.read(b)


def repair_shard(path):
    """Structures of a shard cut by a crash: every complete record is checked, the file is truncated after the last good one."""
    done, good = [], 0
    with open(path, 'rb') as f:
        while True:
            h = f.read(8)
            if len(h) < 8:
                break
            a, b = struct.unpack('<II', h)
            s, blob = f.read(a), f.read(b)
            if a == 0 or len(s) < a or len(blob) < b:
                break
            try:
                zlib.decompress(blob)
                done.append(s.decode())
            except (zlib.error, UnicodeDecodeError):
                break
            good = f.tell()
    with open(path, 'r+b') as f:
        f.truncate(good)
    return done


def unpack(m, blob):
    nb = (m.GetNumAtoms() + 7) // 8
    raw = zlib.decompress(blob)
    return [(int.from_bytes(raw[i:i + nb], 'little'), raw[i + nb]) for i in range(0, len(raw), nb + 1)]


def pool_one(smi):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors
    RDLogger.DisableLog('rdApp.*')
    if '.' in smi:
        return None
    m = Chem.MolFromSmiles(smi)
    if m is None or m.GetNumAtoms() < 3 or Chem.GetFormalCharge(m) != 0 or any(a.GetFormalCharge() for a in m.GetAtoms()) \
            or any(a.GetSymbol() not in ORDER for a in m.GetAtoms()) or not any(a.GetSymbol() == 'C' for a in m.GetAtoms()):
        return None
    return Chem.MolToInchiKey(m)[:14], Chem.MolToSmiles(m), Descriptors.ExactMolWt(m)


def answers(f):
    for l in open(f):
        yield json.loads(l)['messages'][-1]['content'].split()[-1]


def cache(a):
    with Pool(a.workers) as p:
        ex = {r[0] for f in a.exclude for r in p.imap_unordered(pool_one, answers(f), chunksize=200) if r}
        print(f'{len(ex)} excluded molecules', flush=True)
        seen, stat = {}, Counter()
        for f in a.src:
            for r in p.imap_unordered(pool_one, dict.fromkeys(answers(f)), chunksize=200):
                if r is None:
                    stat['filtered'] += 1
                elif r[0] in ex:
                    stat['excluded'] += 1
                elif r[2] > a.max_mass:
                    stat['heavy'] += 1
                elif r[0] not in seen:
                    seen[r[0]] = r[1]
            print(f'{f}: pool {len(seen)} {dict(stat)}', flush=True)
        smis = list(seen.values())
        random.Random(a.seed).shuffle(smis)
        if a.limit:
            smis = smis[:a.limit]
        Path(a.out_dir).mkdir(parents=True, exist_ok=True)
        done = set()
        if a.resume:
            for k in range(a.shards):
                if Path(f'{a.out_dir}/shard_{k}.bin').exists():
                    done.update(repair_shard(f'{a.out_dir}/shard_{k}.bin'))
            print(f'resume: {len(done)} structures already in the shards', flush=True)
        outs = [open(f'{a.out_dir}/shard_{k}.bin', 'ab' if a.resume else 'wb') for k in range(a.shards)]
        jobs = ((s, a.seed * 1000003 + i, a.max_cuts, a.budget) for i, s in enumerate(smis) if s not in done)
        n = size = 0
        for i, r in enumerate(p.imap_unordered(cache_one, jobs, chunksize=50)):
            if r:
                outs[i % a.shards].write(r)
                n += 1
                size += len(r)
            if (i + 1) % 100000 == 0:
                print(f'{len(done) + i + 1}/{len(smis)} structures, new {size / 1e9:.2f} GB', flush=True)
        for f in outs:
            f.close()
    print(f'{n} structures, {size / 1e9:.2f} GB -> {a.out_dir}')


def ion(rng, c, h, cuts, label, positive, a):
    """m/z and written formula of one fragment ion."""
    lo, hi = max(h - cuts, 0), h + cuts
    if rng.random() < a.h_extra_p:
        lo, hi = max(lo - 2, 0), hi + 2
    nh = int(rng.integers(lo, hi + 1))
    metal = KEEP_METAL.get(label)
    heavy = sum(MASS[e] * v for e, v in c.items())
    if metal and rng.random() < metal[1]:
        mz, name, wh = heavy + nh * MASS['H'] + MASS[metal[0]] - E_MASS, metal[0], nh
    elif positive:
        mz, name, wh = heavy + nh * MASS['H'] + PROTON, '', nh + 1
    else:
        if nh == 0:
            return None
        mz, name, wh = heavy + nh * MASS['H'] - PROTON, '', nh - 1
    f = hill(Counter({**c, 'H': wh})) + name
    if rng.random() < a.iso_p:
        if c.get('Cl', 0) or c.get('Br', 0):
            mz, f = mz + CL37, f + '+37Cl'
        elif c.get('C', 0):
            mz, f = mz + C13, f + '+13C'
    return mz, f


def draw_by_size(rng, sizes, k):
    """k fragment indices, per fragment first a size bin in SIZE_SHARE, then uniform in it; empty bins are left out."""
    bins = np.digitize(sizes, SIZE_EDGES)
    members = [np.flatnonzero(bins == b) for b in range(len(SIZE_SHARE))]
    p = np.array([s if len(x) else 0.0 for s, x in zip(SIZE_SHARE, members)])
    if p.sum() == 0:
        return np.zeros(0, int)
    counts = rng.multinomial(k, p / p.sum())
    return rng.permutation(np.concatenate([rng.choice(x, size=min(int(c), len(x)), replace=False) for x, c in zip(members, counts) if len(x)]))


def choose_adducts(rng, x, n_o, n_spec):
    names = [k for k in ADDUCTS if ADDUCTS[k][2] <= n_o]
    p = np.array([POLICY[k]['boost'] / (1 + np.exp(-(POLICY[k]['b'] + np.dot(POLICY[k]['w'], x)))) for k in names])
    k = min(n_spec, len(names), 1 + int(rng.choice(3, p=N_ADDUCT_P)))
    ads = list(rng.choice(names, size=k, replace=False, p=p / p.sum()))
    return ads + [str(s) for s in rng.choice(ads, size=n_spec - k)]


def make_pair(job):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdMolDescriptors
    RDLogger.DisableLog('rdApp.*')
    smi, blob, other, seed, a = job
    rng = np.random.default_rng(seed)
    m = Chem.MolFromSmiles(smi)
    if EXCL and Chem.MolToInchiKey(m)[:14] in EXCL:
        return None
    if other and EXCL and Chem.MolToInchiKey(Chem.MolFromSmiles(other[0]))[:14] in EXCL:
        other = None
    n = m.GetNumAtoms()
    frags = unpack(m, blob)
    sym, hs = [x.GetSymbol() for x in m.GetAtoms()], [x.GetTotalNumHs() for x in m.GetAtoms()]
    atoms_of = lambda mask: [i for i in range(n) if mask >> i & 1]
    sizes = np.array([bin(f[0]).count('1') / n for f in frags])
    neutral, formula = Descriptors.ExactMolWt(m), rdMolDescriptors.CalcMolFormula(m)
    n_spec = 1 + int(rng.choice(4, p=N_SPEC_P))
    labels = choose_adducts(rng, adduct_x(m), sum(s == 'O' for s in sym), n_spec)
    blocks, peaks = [], []
    for label, ce in zip(labels, rng.choice(CES, size=n_spec, p=CE_P)):
        shift, positive, _ = ADDUCTS[label]
        prec = neutral + shift
        pk = {}
        extra = [round(float(prec), 4)] if rng.random() < P_PRECURSOR else []
        if rng.random() < P_ABOVE:
            extra.append(round(float(prec + rng.uniform(0.5, 2.0)), 4))
        ref = NPEX[int(rng.integers(len(NPEX)))] if a.npex_int else None
        want = max(3, len(ref) - len(extra)) if a.npex_int else None
        # with npex counts, draw more than needed: masses outside the m/z range and duplicate m/z are dropped, and the count must still reach the npex spectrum's
        for i in draw_by_size(rng, sizes, min(len(sizes), 3 * want) if a.npex_int else int(rng.integers(8, 33))):
            if a.npex_int and len(pk) >= want:
                break
            atoms = atoms_of(frags[i][0])
            r = ion(rng, Counter(sym[j] for j in atoms), sum(hs[j] for j in atoms), frags[i][1], label, positive, a)
            if r is None or r[0] < MIN_MZ or r[0] > prec - 0.5:
                continue
            pk.setdefault(round(float(r[0] + np.clip(rng.normal(0, 0.001), -0.003, 0.003)), 4), (r[1], atoms))
        if len(pk) < 3:
            continue
        mzs = np.array(sorted(set(pk) | set(extra)))
        if a.npex_int:
            mzs = mzs[np.sort(rng.permutation(len(mzs))[:64])]
            raw = rng.permutation(ref)[:len(mzs)] if len(ref) >= len(mzs) else rng.choice(ref, size=len(mzs))
        else:
            raw = np.exp(rng.uniform(np.log(0.01), 0.0, size=len(mzs)))
        raw = raw / raw.max()
        blocks.append(f'{label} {ce}: <spec>' + json.dumps({'p': round(float(prec), 4), 'pk': [[float(x), round(float(np.sqrt(y) if a.sqrt else y), 3)] for x, y in zip(mzs, raw)]},
                                                          separators=(',', ':')) + '</spec>')
        peaks += [(float(y), float(x), *pk[float(x)]) for x, y in zip(mzs, raw) if float(x) in pk]
    if not blocks:
        return None
    lines, used = [], set()
    for _, mz, f, atoms in sorted(peaks, key=lambda t: -t[0]):
        if mz in used:
            continue
        used.add(mz)
        lines.append(f'{mz:.4f} {f} {Chem.MolFragmentToSmiles(m, atomsToUse=atoms)}')
        if len(lines) >= a.max_lines:
            break
    pos_any = any(ADDUCTS[x][1] for x in labels)
    neg_any = any(not ADDUCTS[x][1] for x in labels)
    mode = 'positive and negative' if pos_any and neg_any else 'positive' if pos_any else 'negative'
    head = [f'Neutral monoisotopic mass: {neutral:.4f} Da ({mode} mode).']
    has_f = rng.random() < 0.5
    if has_f:
        c = Counter(sym)
        c['H'] = sum(hs)
        head.append(f"Molecular formula: {formula} ({', '.join(f'{e} {c[e]}' for e in ORDER if c.get(e, 0) > 0)}).")
    r1 = ('\n'.join(head + ['Spectra:'] + blocks + [ANNOTATE]), '<think>\n' + '\n'.join(['Peak assignments:'] + lines) + '\n</think>')
    # fragments row: the listed lines, shuffled, with some lines of another molecule
    items = list(lines)
    if other and a.noise > 0:
        om = Chem.MolFromSmiles(other[0])
        ofr = unpack(om, other[1])
        on = om.GetNumAtoms()
        for i in rng.permutation(len(ofr))[:max(1, int(a.noise * len(items)))]:
            at = [j for j in range(on) if ofr[i][0] >> j & 1]
            oc = Counter(om.GetAtomWithIdx(j).GetSymbol() for j in at)
            oc['H'] = sum(om.GetAtomWithIdx(j).GetTotalNumHs() for j in at) + 1
            mz = sum(MASS[e] * v for e, v in oc.items()) - E_MASS
            if mz >= MIN_MZ and mz < neutral:
                items.append(f'{mz:.4f} {hill(oc)} {Chem.MolFragmentToSmiles(om, atomsToUse=at)}')
    rng.shuffle(items)
    canon = rng.random() < 0.5
    ans = Chem.MolToSmiles(m) if canon else Chem.MolToSmiles(m, doRandom=True, canonical=False)
    r2 = ('\n'.join([f'Neutral monoisotopic mass: {neutral:.4f} Da.', 'Fragments:'] + items + [CANON if canon else PLAIN]), f'{formula}\n{ans}')
    return [json.dumps({'messages': [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': u}, {'role': 'assistant', 'content': v}]},
                       ensure_ascii=False) for u, v in (r1, r2)]


def init_rows(policy, npex_int=False, exclude_keys=None):
    POLICY.update(json.load(open(policy)))
    if npex_int:
        import pandas as pd
        from train_fp import WORK
        lib = pd.read_parquet(WORK / 'meta.parquet', columns=['ingest_lib']).ingest_lib.values
        p = np.load(WORK / 'peaks.npz')
        ip, it = p['indptr'], p['intensity']
        for r in np.flatnonzero(lib == 'enveda-np-examples'):
            x = it[ip[r]:ip[r + 1]].astype(float)
            if len(x) and x.max() > 0:
                x = x / x.max()
                NPEX.append(np.sort(x[x >= 0.001])[::-1][:64])
    if exclude_keys:
        EXCL.update(json.load(open(exclude_keys)))


def rows(a):
    files = sorted(glob.glob(f'{a.cache}/shard_*.bin'))
    rng = random.Random(a.seed)
    rng.shuffle(files)

    def jobs():
        i, prev = 0, None
        while True:
            for f in files:
                for rec in read_shard(f):
                    if i >= a.n:
                        return
                    yield rec[0], rec[1], prev, a.seed * 1000003 + i, a
                    prev, i = rec, i + 1
    n = bad = 0
    outs = [open(f'{a.out}_spectra.jsonl', 'w'), open(f'{a.out}_fragments.jsonl', 'w')] if a.split else [open(a.out, 'w')] * 2
    with Pool(a.workers, init_rows, (a.policy, a.npex_int, a.exclude_keys)) as p:
        for r in p.imap_unordered(make_pair, jobs(), chunksize=50):
            if r is None:
                bad += 1
                continue
            outs[0].write(r[0] + '\n')
            outs[1].write(r[1] + '\n')
            n += 1
    for f in outs:
        f.close()
    print(f'{n} structures, {2 * n} rows -> {a.out} ({bad} skipped)')


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    c = sp.add_parser('cache')
    c.add_argument('--src', nargs='+', required=True); c.add_argument('--exclude', nargs='*', default=[]); c.add_argument('--out_dir', required=True)
    c.add_argument('--max_mass', type=float, default=1200.0); c.add_argument('--max_cuts', type=int, default=4); c.add_argument('--budget', type=int, default=20000)
    c.add_argument('--shards', type=int, default=20); c.add_argument('--seed', type=int, default=1); c.add_argument('--workers', type=int, default=20); c.add_argument('--limit', type=int, default=0)
    c.add_argument('--resume', action='store_true', help='keep the complete records of the shards, compute the other structures')
    r = sp.add_parser('rows')
    r.add_argument('--cache', required=True); r.add_argument('--policy', default='work/ms2smiles/adduct_multi.json'); r.add_argument('--n', type=int, default=1000000); r.add_argument('--out', required=True)
    r.add_argument('--seed', type=int, default=1); r.add_argument('--workers', type=int, default=20); r.add_argument('--h_extra_p', type=float, default=0.1); r.add_argument('--iso_p', type=float, default=0.1)
    r.add_argument('--max_lines', type=int, default=20); r.add_argument('--noise', type=float, default=0.2)
    r.add_argument('--npex_int', action='store_true'); r.add_argument('--sqrt', action='store_true'); r.add_argument('--exclude_keys'); r.add_argument('--split', action='store_true')
    a = ap.parse_args()
    {'cache': cache, 'rows': rows}[a.cmd](a)


if __name__ == '__main__':
    main()
