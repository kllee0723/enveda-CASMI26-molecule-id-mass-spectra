"""Train a spectrum -> Morgan fingerprint model on one CV fold and evaluate retrieval with MRR@25.

Train: every library except enveda-np-examples, excluding structures in the validation fold.
Val sets (each pooled per structure):
  tims   enveda-180 timsTOF spectra of fold-k structures (instrument-matched, drug-like chemistry)
  npex   all enveda-np-examples spectra (same pipeline as test, natural products); structures outside fold k
         still have other-library spectra in training (class-1-like), those in fold k do not (class-2-like)
  nplib  fold-k structures without enveda-180 spectra, using their other-library spectra (NP-rich chemistry,
         other instruments); subsampled
Candidates: pool structures within ±ppm of the neutral mass computed from precursor m/z and adduct.

Peaks enter through EmbeddingBags (sum of embeddings weighted by sqrt intensity), optionally at several
m/z resolutions and with neutral losses (precursor m/z - fragment m/z). With --set_size > 1 the spectra of one
molecule are encoded separately and mean-pooled in hidden space before the output layer.

Usage: python train_fp.py --fold 0 --res 1,0.1,0.01 --nl --set_size 4 --bs 512 --epochs 10 --tag D2
"""
import argparse, json, time
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path

WORK = Path('work')
PROTON, NA, K, NH4, CL = 1.007276, 22.989218, 38.963158, 18.033823, 34.969402
FORMIC, ACETIC, H2O = 46.005479, 60.021129, 18.010565
# adduct -> (molecules per ion, mass added to n*M); neutral M = (m/z - shift) / n
ADDUCT_MASS = {
    '[M+H]+': (1, PROTON), '[M-H]-': (1, -PROTON), '[M+Na]+': (1, NA), '[M+K]+': (1, K), '[M+NH4]+': (1, NH4),
    '[M+Cl]-': (1, CL), '[M+CH2O2-H]-': (1, FORMIC - PROTON), '[M+C2H4O2-H]-': (1, ACETIC - PROTON),
    '[M-H2O+H]+': (1, PROTON - H2O), '[M-2H2O+H]+': (1, PROTON - 2 * H2O), '[M-H2O-H]-': (1, -PROTON - H2O),
    '[2M+H]+': (2, PROTON), '[2M+Na]+': (2, NA), '[2M-H]-': (2, -PROTON),
}
ADDUCTS = list(ADDUCT_MASS)  # one-hot order; anything else -> "other"
MAX_MZ, MIN_NL, MAX_NL = 1500.0, 0.5, 500.0
NP_EXAMPLES, ENVEDA = 'enveda-np-examples', 'enveda-180'


def instrument_group(s):
    s = str(s).lower()
    if s == 'timstof': return 0
    if 'orbitrap' in s or 'ft' in s: return 1
    if 'tof' in s: return 2
    return 3


def meta_features(meta):
    f = [meta.ionization_mode.eq('positive').astype(np.float32).values[:, None],
         (meta.precursor_mz.values / 1000.0).astype(np.float32)[:, None],
         np.nan_to_num(meta.ce.values / 100.0, nan=-1.0).astype(np.float32)[:, None],
         meta.ce.isna().astype(np.float32).values[:, None]]
    ad = np.zeros((len(meta), len(ADDUCTS) + 1), np.float32)
    ad[np.arange(len(meta)), meta.adduct.map({a: i for i, a in enumerate(ADDUCTS)}).fillna(len(ADDUCTS)).astype(int)] = 1
    ig = np.zeros((len(meta), 4), np.float32)
    ig[np.arange(len(meta)), meta.instrument_type.map(instrument_group).values] = 1
    return np.hstack(f + [ad, ig])


def neutral_mass(precursor_mz, adduct):
    na = pd.Series(adduct).map(lambda a: ADDUCT_MASS.get(a, (np.nan, np.nan)))
    n = np.array([x[0] for x in na], float); shift = np.array([x[1] for x in na], float)
    return (np.asarray(precursor_mz, float) - shift) / n


class PeakBatcher:
    """Gathers the peaks of a list of spectra into flat GPU tensors (row id, m/z, sqrt intensity, precursor)."""

    def __init__(self, peaks, precursor_mz):
        self.indptr, self.mz = peaks['indptr'], peaks['mz']
        self.w = np.sqrt(peaks['intensity'])
        self.prec = precursor_mz.astype(np.float32)

    def __call__(self, idx, dev):
        starts, lens = self.indptr[idx], self.indptr[idx + 1] - self.indptr[idx]
        pos = np.repeat(starts - np.r_[0, np.cumsum(lens)[:-1]], lens) + np.arange(lens.sum())
        row = np.repeat(np.arange(len(idx)), lens)
        t = lambda a: torch.from_numpy(a).to(dev, non_blocking=True)
        return t(row), t(self.mz[pos]), t(self.w[pos]), t(self.prec[idx])


class MultiResBag(nn.Module):
    """Sum of intensity-weighted bin embeddings at several resolutions."""

    def __init__(self, max_val, resolutions, hidden):
        super().__init__()
        self.res = resolutions
        self.sizes = [int(max_val / r) + 1 for r in resolutions]
        self.bags = nn.ModuleList(nn.EmbeddingBag(n, hidden, mode='sum') for n in self.sizes)
        for b in self.bags:
            nn.init.normal_(b.weight, std=0.02)

    def forward(self, val, w, row, n):
        counts = torch.bincount(row, minlength=n)
        offsets = torch.cumsum(counts, 0) - counts
        out = 0
        for r, size, bag in zip(self.res, self.sizes, self.bags):
            idx = (val / r).long().clamp_(0, size - 1)
            out = out + bag(idx, offsets, per_sample_weights=w)
        return out


class FPNet(nn.Module):
    def __init__(self, n_meta, n_out, res, use_nl, hidden=2048, p=0.3):
        super().__init__()
        self.peak = MultiResBag(MAX_MZ, res, hidden)
        self.nl = MultiResBag(MAX_NL, res, hidden) if use_nl else None
        self.meta = nn.Linear(n_meta, hidden)
        self.body = nn.Sequential(nn.GELU(), nn.Dropout(p), nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(p))
        self.out = nn.Linear(hidden, n_out)

    def forward(self, row, mz, w, prec, m, group, n_groups):
        n = m.shape[0]
        h = self.peak(mz, w, row, n) + self.meta(m)
        if self.nl is not None:
            nl = prec[row] - mz
            k = (nl > MIN_NL) & (nl < MAX_NL)
            h = h + self.nl(nl[k], w[k], row[k], n)
        h = self.body(h)
        # mean-pool the spectra of each group (molecule) in hidden space
        pooled = torch.zeros(n_groups, h.shape[1], device=h.device, dtype=h.dtype).index_add_(0, group, h)
        pooled = pooled / torch.bincount(group, minlength=n_groups).clamp(min=1)[:, None].to(h.dtype)
        return self.out(pooled)


def iter_batches(rows, gid, groups_per_batch):
    """rows sorted by gid (0..G-1, contiguous) -> (rows, local group ids, n_groups) per batch of groups."""
    n_groups = int(gid.max()) + 1
    bounds = np.searchsorted(gid, np.arange(0, n_groups + groups_per_batch, groups_per_batch))
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b > a:
            g = gid[a:b] - gid[a]
            yield rows[a:b], g, int(g[-1]) + 1


def sample_epoch(rows, key, set_size, rng):
    """Keep at most set_size random rows per group key; return rows sorted by a shuffled contiguous group id."""
    order = np.lexsort((rng.random(len(rows)), key))
    rows, key = rows[order], key[order]
    first = np.r_[True, key[1:] != key[:-1]]
    gidx = np.cumsum(first) - 1
    rank = np.arange(len(rows)) - np.flatnonzero(first)[gidx]
    keep = rank < set_size
    rows, gidx = rows[keep], gidx[keep]
    new_id = rng.permutation(int(gidx.max()) + 1)[gidx]
    o = np.argsort(new_id, kind='stable')
    return rows[o], new_id[o]


@torch.no_grad()
def predict(model, batcher, M, rows, gid, dev, groups_per_batch=2048):
    """Per-group fingerprint probabilities; groups pooled inside the model."""
    model.eval()
    out = []
    for r, g, n in iter_batches(rows, gid, groups_per_batch):
        row, mz, w, prec = batcher(r, dev)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=str(dev).startswith('cuda')):
            logit = model(row, mz, w, prec, torch.from_numpy(M[r]).to(dev), torch.from_numpy(g).to(dev), n)
        out.append(torch.sigmoid(logit.float()).cpu().numpy())
    return np.concatenate(out)


def predict_structures(model, batcher, M, rows, struct_of, pool_in_model, dev):
    """Pool all given rows per structure -> (structure ids, probabilities)."""
    rows = rows[np.argsort(struct_of[rows], kind='stable')]
    sids, gid = np.unique(struct_of[rows], return_inverse=True)
    if pool_in_model:
        return sids, predict(model, batcher, M, rows, gid, dev)
    prob = predict(model, batcher, M, rows, np.arange(len(rows)), dev)
    pooled = np.zeros((len(sids), prob.shape[1]), np.float32)
    np.add.at(pooled, gid, prob)
    return sids, pooled / np.bincount(gid)[:, None]


class Pool:
    """Candidate structures sorted by exact mass, with fingerprints and inchikey14 lookup."""

    def __init__(self, inchikey14, exact_mass, fp_bits):
        o = np.argsort(exact_mass)
        self.ik, self.mass, self.fp = np.asarray(inchikey14)[o], np.asarray(exact_mass)[o], fp_bits[o]
        self.norm = np.sqrt(self.fp.sum(1))

    def window(self, m, ppm):
        lo, hi = np.searchsorted(self.mass, [m * (1 - ppm * 1e-6), m * (1 + ppm * 1e-6)])
        return lo, hi


def evaluate(prob, true_ik, true_fp, nmass, pool, ppm=10.0):
    """Rank pool candidates within ±ppm of the measured neutral mass by fingerprint cosine.
    Returns per-structure ranks (inf when the truth is missing from the top 25 or the window)."""
    res = []
    for p, ik, tfp, m in zip(prob, true_ik, true_fp, nmass):
        lo, hi = pool.window(m, ppm)
        score = (pool.fp[lo:hi] @ p) / (np.linalg.norm(p) * pool.norm[lo:hi] + 1e-9)
        hit = np.flatnonzero(pool.ik[lo:hi] == ik)
        rank = int((score > score[hit[0]]).sum()) + 1 if len(hit) else np.inf
        res.append(dict(n_cand=hi - lo, in_window=bool(len(hit)), rank=rank,
                        cos=float(p @ tfp / (np.linalg.norm(p) * np.sqrt(tfp.sum()) + 1e-9))))
    return pd.DataFrame(res)


def summarize(df):
    r = df['rank'].values
    return {'n': len(df), 'mrr25': float(np.where(r <= 25, 1 / r, 0).mean()),
            **{f'top{k}': float((r <= k).mean()) for k in (1, 5, 25)},
            'in_window': float(df.in_window.mean()), 'cands_median': float(df.n_cand.median()),
            'fp_cosine': float(df.cos.mean())}


def val_sets(meta, structs, fold, rng, n_nplib=5000):
    lib, sf = meta.ingest_lib.values, meta.fold.values
    enveda_structs = np.unique(meta.struct_idx.values[lib == ENVEDA])
    nplib_structs = np.setdiff1d(np.flatnonzero(structs.fold.values == fold), enveda_structs)
    nplib_structs = rng.choice(nplib_structs, min(n_nplib, len(nplib_structs)), replace=False)
    return {
        'tims': np.flatnonzero((sf == fold) & (lib == ENVEDA) & meta.instrument_type.eq('timsTOF').values),
        'npex': np.flatnonzero(lib == NP_EXAMPLES),
        'nplib': np.flatnonzero(np.isin(meta.struct_idx.values, nplib_structs) & (lib != NP_EXAMPLES)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--res', default='0.1', help='comma-separated m/z bin widths')
    ap.add_argument('--nl', action='store_true', help='add neutral-loss embeddings')
    ap.add_argument('--set_size', type=int, default=1, help='spectra per molecule pooled in the model (1 = per spectrum)')
    ap.add_argument('--epochs', type=int, default=5)
    ap.add_argument('--bs', type=int, default=1024, help='groups (molecules) per batch')
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--peak_drop', type=float, default=0.1)
    ap.add_argument('--mz_jitter', type=float, default=0.0, help='per-spectrum m/z shift, ppm (std)')
    ap.add_argument('--peak_jitter', type=float, default=0.0, help='per-peak m/z noise, ppm (std)')
    ap.add_argument('--int_noise', type=float, default=0.0, help='log-normal intensity noise (std)')
    ap.add_argument('--hidden', type=int, default=2048)
    ap.add_argument('--tag', default='')
    ap.add_argument('--full', action='store_true', help='train on all spectra (incl. enveda-np-examples), no evaluation')
    ap.add_argument('--np_weight', type=int, default=1, help='oversample natural products (structure in COCONUT) N times')
    ap.add_argument('--np_only', action='store_true', help='train on natural products only')
    ap.add_argument('--init', default=None, help='initialize from these weights (fine-tuning)')
    ap.add_argument('--sim', default=None, help='simulated training spectra (sim_fp_data.py npz), training only')
    args = ap.parse_args()
    res = [float(r) for r in args.res.split(',')]
    tag = ('full' if args.full else f'fold{args.fold}') + (f'_{args.tag}' if args.tag else '')
    dev = 'cuda'
    torch.manual_seed(0); rng = np.random.default_rng(0)

    meta = pd.read_parquet(WORK / 'meta.parquet')
    structs = pd.read_parquet(WORK / 'structs.parquet')
    batcher = PeakBatcher(np.load(WORK / 'peaks.npz'), meta.precursor_mz.values)
    fp_bits = np.unpackbits(np.load(WORK / 'fp.npy'), axis=1).astype(np.float32)
    M = meta_features(meta)
    struct_of = meta.struct_idx.values
    nmass_row = neutral_mass(meta.precursor_mz.values, meta.adduct.values)

    if args.full:
        tr_idx, vsets = np.arange(len(meta)), {}
    else:
        tr_idx = np.flatnonzero((meta.fold.values != args.fold) & (meta.ingest_lib.values != NP_EXAMPLES))
        vsets = val_sets(meta, structs, args.fold, rng)
    if args.set_size > 1:
        lib_code = pd.factorize(meta.ingest_lib)[0]
        tr_key = struct_of[tr_idx].astype(np.int64) * 64 + lib_code[tr_idx]
    else:
        tr_key = np.arange(len(tr_idx))
    if args.np_weight > 1 or args.np_only:
        # natural product = structure listed in COCONUT; copies get distinct keys so each is sampled independently
        is_np = structs.inchikey14.isin(set(np.load(WORK / 'coconut_ik14.npy'))).values[struct_of[tr_idx]]
        print(f'natural-product training spectra: {is_np.sum():,} / {len(tr_idx):,}', flush=True)
        if args.np_only:
            tr_idx, tr_key = tr_idx[is_np], tr_key[is_np]
        else:
            extra = np.flatnonzero(is_np)
            tr_idx = np.concatenate([tr_idx] + [tr_idx[extra]] * (args.np_weight - 1))
            tr_key = np.concatenate([tr_key] + [tr_key[extra] + (j + 1) * 2 ** 40 for j in range(args.np_weight - 1)])
    if args.sim:
        # simulated rows appended after the real ones (row ids >= len(meta)), their structures after structs.parquet's
        z = np.load(args.sim)
        n_real, n_sim = len(meta), len(z['precursor_mz'])
        sm = pd.DataFrame({'ionization_mode': np.where(z['positive'], 'positive', 'negative'), 'precursor_mz': z['precursor_mz'],
                           'ce': z['ce'], 'adduct': z['adduct'], 'instrument_type': 'simulated'})
        M = np.vstack([M, meta_features(sm)])
        batcher.indptr = np.r_[batcher.indptr, z['indptr'][1:] + batcher.indptr[-1]]
        batcher.mz = np.r_[batcher.mz, z['mz']]
        batcher.w = np.r_[batcher.w, np.sqrt(z['intensity'])]
        batcher.prec = np.r_[batcher.prec, z['precursor_mz'].astype(np.float32)]
        sim_struct = z['struct'].astype(np.int64) + len(fp_bits)
        struct_of = np.r_[struct_of, sim_struct]
        # training targets as 0/1 uint8 (float32 for ~2M more structures would not fit on the GPU); fp_bits stays the
        # real structures' matrix for the evaluation
        fp_train = np.vstack([fp_bits.astype(np.uint8), np.unpackbits(z['fp'], axis=1)])
        sim_rows = np.arange(n_real, n_real + n_sim)
        tr_idx = np.r_[tr_idx, sim_rows]
        tr_key = np.r_[tr_key, sim_struct * 64 + 63 if args.set_size > 1 else np.arange(len(tr_key), len(tr_key) + n_sim)]
        print(f'simulated: {n_sim:,} spectra of {len(z["inchikey14"]):,} structures added to training', flush=True)
    print(f'{tag}: {vars(args)}', flush=True)
    print(f'train spectra {len(tr_idx):,} ({len(np.unique(tr_key)):,} groups) | ' + ' | '.join(
        f'{k} {len(v):,} spectra / {len(np.unique(struct_of[v])):,} structures' for k, v in vsets.items()), flush=True)

    Y = torch.from_numpy(fp_train if args.sim else fp_bits).to(dev)
    model = FPNet(M.shape[1], fp_bits.shape[1], res, args.nl, args.hidden).to(dev)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=dev))
    print(f'params: {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M', flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * int(np.ceil(len(np.unique(tr_key)) / args.bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.05)
    pool_in_model = args.set_size > 1

    # per-epoch monitor: pooled BCE on the first 3000 tims structures
    mon_rows = vsets['tims'][np.isin(struct_of[vsets['tims']], np.unique(struct_of[vsets['tims']])[:3000])] if vsets else None

    for ep in range(args.epochs):
        model.train(); t0 = time.time(); tot = 0.0; n = 0
        rows, gid = sample_epoch(tr_idx, tr_key, args.set_size, rng)
        for r, g, ng in iter_batches(rows, gid, args.bs):
            row, mz, w, prec = batcher(r, dev)
            if args.mz_jitter or args.peak_jitter:
                shift = torch.randn(len(r), device=dev) * args.mz_jitter * 1e-6
                mz = mz * (1 + shift[row] + torch.randn_like(mz) * args.peak_jitter * 1e-6)
                prec = prec * (1 + shift)
            if args.int_noise:
                w = w * torch.exp(torch.randn_like(w) * args.int_noise)
            if args.peak_drop:
                k = torch.rand_like(w) >= args.peak_drop
                row, mz, w = row[k], mz[k], w[k]
            gs = np.zeros(ng, np.int64); gs[g] = struct_of[r]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logit = model(row, mz, w, prec, torch.from_numpy(M[r]).to(dev), torch.from_numpy(g).to(dev), ng)
            loss = F.binary_cross_entropy_with_logits(logit.float(), Y[torch.from_numpy(gs).to(dev)].float())
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            if sched.last_epoch + 1 < steps: sched.step()
            tot += loss.item(); n += 1
        vloss = float('nan')
        if mon_rows is not None:
            sids, pv = predict_structures(model, batcher, M, mon_rows, struct_of, pool_in_model, dev)
            vloss = F.binary_cross_entropy(torch.from_numpy(pv).clamp(1e-6, 1 - 1e-6), torch.from_numpy(fp_bits[sids])).item()
        print(f'epoch {ep + 1}/{args.epochs} train_bce {tot / n:.4f} val_bce(tims) {vloss:.4f} ({time.time() - t0:.0f}s)', flush=True)

    torch.save(model.state_dict(), WORK / f'fp_{tag}.pt')
    (WORK / f'fp_{tag}.json').write_text(json.dumps(
        {'res': res, 'nl': args.nl, 'hidden': args.hidden, 'set_size': args.set_size,
         'n_meta': int(M.shape[1]), 'n_out': int(fp_bits.shape[1])}, indent=2))
    if args.full:
        return

    # final evaluation on each val set against the train-structure pool
    pool = Pool(structs.inchikey14.values, structs.exact_mass.values, fp_bits)
    summary = {'args': vars(args)}
    for name, rows in vsets.items():
        sids, prob = predict_structures(model, batcher, M, rows, struct_of, pool_in_model, dev)
        nm = pd.Series(nmass_row[rows]).groupby(struct_of[rows]).median().reindex(sids).values
        nm = np.where(np.isnan(nm), structs.exact_mass.values[sids], nm)
        df = evaluate(prob, structs.inchikey14.values[sids], fp_bits[sids], nm, pool)
        df['struct_idx'] = sids
        df['cls'] = np.where(structs.fold.values[sids] == args.fold, 'c2', 'c1')
        np.savez_compressed(WORK / f'pred_{tag}_{name}.npz', struct_idx=sids, prob=prob.astype(np.float16), nmass=nm)
        df.to_parquet(WORK / f'eval_{tag}_{name}.parquet')
        summary[name] = summarize(df)
        if name == 'npex':
            summary['npex_by_class'] = {c: summarize(d) for c, d in df.groupby('cls')}
    (WORK / f'metrics_{tag}.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != 'args'}, indent=2))


if __name__ == '__main__':
    main()
