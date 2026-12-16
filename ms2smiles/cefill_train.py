"""CE-fill v0 (user 11-13): inputs = several real spectra of one molecule (each with adduct + collision energy) + a target collision energy
-> the spectrum at that energy. Minimal version: frozen DreaMS (ssl_model.ckpt) per input spectrum (precursor token + 64 strongest peaks) ->
per-peak 1024-d tokens + Linear + embeddings (energy: Fourier of eV; adduct; instrument; m/z Fourier) -> 3-layer fusion Transformer over all
input tokens -> decoder: one query per candidate m/z (cefill_data.cands: input peaks + even-electron ion sub-formulas), query = m/z Fourier +
target energy + adduct + instrument + [is input peak, max input intensity at this m/z, intensity-weighted mean input energy], 4 layers of
cross-attention (no self-attention: any number of queries) -> softplus intensity. Loss 1 - cosine on sqrt intensities; target peaks no
candidate covers stay in the target norm. Training targets: half of the examples have a 35 / 50 / 80 eV target (user "训练数据重点选取 35，50，80"),
the rest leave-one-energy-out. Test = molecules with crc32(inchikey14) % 10 == 0, inputs = all other energies of the group.
Baselines on the same test examples: nearest input energy, linear and geometric interpolation between the two neighbours (extrapolation:
nearest / log-linear from the two nearest).
  arc26 python: python ms2smiles/cefill_train.py --out DIR [--steps 20000] [--bs 32] [--smoke]"""
import argparse, collections, json, math, os, pickle, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path[:0] = [str(Path(__file__).resolve().parent)]
import cefill_data as CD
import dreams_model as DM
ROOT = Path(__file__).resolve().parents[1]; W = Path('/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/cefill')
CKPT = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/external/dreams/ssl_model.ckpt'
NP, FOCUS, MAXIN, D, MCE = 64, (35.0, 50.0, 80.0), 4, 512, 8
V2 = '--v2' in sys.argv   # v2 (user 11-13 "35，50 用插值做训练数据，限定timsTOF"): v1 + training groups = enveda-180 (timsTOF) only; half of the examples get a pseudo
# target at 35 eV (geometric interpolation of a real 20 and 40 eV spectrum, w 0.75) or 50 eV (40 + 60, w 0.5); inputs = 1-4 random real spectra of the group
V4 = '--v4' in sys.argv   # v4 (user 11-14 "改模型，冒烟，准备数据，只追加真实复合谱即可"): energy SETS per spectrum (input and target), groups_v4.pkl (v1 rule + real merged spectra), v3 training otherwise
V3 = '--v3' in sys.argv or V4   # v3 (user 11-13 17:20 "从v1起，混合v1和原v2的数据，1 epoch"): v1 weights + one pass over v1's real targets (all libraries) + v2's timsTOF pseudo targets
V1 = '--v1' in sys.argv or V2 or V3 or V4; NF = 10 if V1 else 3   # v1 (11-13): replicate / same-energy pairs, hold-out merged into training, output = nearest-energy input + correction
ADDS = ['?'] + sorted(CD.ADD) + ['[2M+H]+', '[2M+Na]+', '[2M-H]-']; INSTS = ['?', 'qtof', 'orbitrap', 'tims', 'other']


def inst_id(lib, inst):
    s = f'{lib} {inst}'.lower()
    return 3 if 'enveda' in s or 'tims' in s else 1 if 'tof' in s else 2 if 'orbi' in s or 'exactive' in s or 'ft' in s else 4


def tol(m): return np.maximum(0.003, m * 10e-6)


def top(mz, it, prec):
    it = it.astype(np.float64); o = np.argsort(-it)[:NP]; o = np.sort(o); mz, it = mz[o].astype(np.float64), it[o]
    return mz, it / max(it.max(), 1e-12)


def project(cm, tm, ti):
    """target intensities on the candidates (nearest within tolerance, summed) + the covered share of the squared norm"""
    y = np.zeros(len(cm)); 
    if len(cm) == 0: return y
    i = np.clip(np.searchsorted(cm, tm), 1, max(1, len(cm) - 1)); j = np.where(np.abs(tm - cm[i - 1]) <= np.abs(tm - cm[np.minimum(i, len(cm) - 1)]), i - 1, np.minimum(i, len(cm) - 1))
    ok = np.abs(tm - cm[j]) <= tol(tm); np.add.at(y, j[ok], ti[ok]); return y


def cosine(pm, pi, tm, ti, sq=False):
    if sq: pi, ti = np.sqrt(np.maximum(pi, 0)), np.sqrt(ti)
    if len(pm) == 0 or pi.max() <= 0: return 0.0
    o = np.argsort(pm); pm, pi = pm[o], pi[o]
    # greedy one-to-one is overkill at 3 mDa: every target peak goes to its nearest predicted peak within tolerance; a predicted peak with several targets takes the strongest
    y = np.zeros(len(pm)); i = np.clip(np.searchsorted(pm, tm), 1, max(1, len(pm) - 1)); hi = np.minimum(i, len(pm) - 1)
    j = np.where(np.abs(tm - pm[i - 1]) <= np.abs(tm - pm[hi]), i - 1, hi); ok = np.abs(tm - pm[j]) <= tol(tm); np.maximum.at(y, j[ok], ti[ok])
    return float((y * pi).sum() / (np.linalg.norm(pi) * np.linalg.norm(ti) + 1e-12))


class Data:
    def __init__(self):
        self.G = pickle.load(open(W / 'groups.pkl', 'rb')); self.G1 = pickle.load(open(W / ('groups_v4.pkl' if V4 else 'groups_v1.pkl'), 'rb')) if V1 else None; p = np.load(ROOT / 'work/peaks.npz'); self.ip, self.mz, self.it = p['indptr'], p['mz'], p['intensity']
        n = np.diff(self.ip); G2 = []   # peaks.npz holds the cleaned peaks: spectra with < 3 of them are dropped, groups need 2 energies
        for g in self.G:
            k = [i for i, r in enumerate(g['rows']) if n[r] >= 3]
            if len(k) >= 2: G2.append({**g, 'ces': [g['ces'][i] for i in k], 'rows': [g['rows'][i] for i in k]})
        print('groups', len(self.G), '->', len(G2), 'after the cleaned-peak filter', flush=True); self.G = [{**g, 'cs': [(c,) for c in g['ces']]} for g in G2]
        if self.G1 is not None: self.G1 = [g if 'cs' in g else {**g, 'cs': [(c,) for c in g['ces']]} for g in self.G1]
        # (user 11-13 "测试用 npex") main test = enveda-np-examples groups; their molecules leave training in every library. Secondary: the 10% hash hold-out.
        self.npx = [g for g in self.G if g['lib'] == 'enveda-np-examples']; nik = {g['ik'] for g in self.npx}
        self.tr = [g for g in self.G if not g['test'] and g['ik'] not in nik]; self.te = [g for g in self.G if g['test'] and g['ik'] not in nik]
        print('npex test groups', len(self.npx), 'molecules', len(nik), '| energies', sorted(collections.Counter(c for g in self.npx for c in g['ces']).items()), flush=True)
        if V1:   # training = every v1 group outside npex and outside the small 2% hold-out; tests keep the v0 definition (one spectrum per energy, inputs = other energies)
            self.te = [g for g in self.te if __import__('zlib').crc32(str(g['ik']).encode()) % 50 == 0]; self.tr = [g for g in self.G1 if g['ik'] not in nik and not g['test']]
        if V2 or V3:
            if V2: self.tr = [g for g in self.tr if g['lib'] == 'enveda-180']
            self.pse = []   # (group index, target energy, rows at the lower energy, rows at the upper energy, w)
            for gi, g in enumerate(self.tr):
                by = collections.defaultdict(list)
                if g['lib'] != 'enveda-180': continue
                for k, c in enumerate(g['ces']):
                    if len(g['cs'][k]) == 1: by[c].append(k)   # v4: pseudo targets from single-energy spectra only
                for t, lo, hi in ((35.0, 20.0, 40.0), (50.0, 40.0, 60.0)):
                    if lo in by and hi in by: self.pse.append((gi, t, by[lo], by[hi], (t - lo) / (hi - lo)))
            print('v2: timsTOF training groups', len(self.tr), '| energies', collections.Counter(c for g in self.tr for c in g['ces']).most_common(6), '| pseudo targets', collections.Counter(x[1] for x in self.pse), flush=True)
        self.foc = [(gi, j) for gi, g in enumerate(self.tr) for j, c in enumerate(g['ces']) if c in FOCUS and len(g['cs'][j]) == 1]
        print('groups train', len(self.tr), 'test', len(self.te), '| focus targets (train)', len(self.foc), collections.Counter(self.tr[gi]['ces'][j] for gi, j in self.foc), flush=True)

    def spec(self, g, k):
        r = g['rows'][k]; return top(self.mz[self.ip[r]:self.ip[r + 1]], self.it[self.ip[r]:self.ip[r + 1]], g['prec'])

    def example(self, g, j, ins, rng=None, maxq=None, target=None):
        S = [self.spec(g, k) for k in ins]; ces = [g['ces'][k] for k in ins]; tm, ti = self.spec(g, j) if target is None else target[:2]
        allm = np.concatenate([s[0] for s in S]); cm, isin, _ = CD.cands(allm, g['formula'], g['adduct'], g['prec'])
        y = project(cm, tm, ti)
        if maxq is not None and len(cm) > maxq:   # training: every input-peak candidate and every candidate with target intensity, random others
            must = isin | (y > 0); rest = np.flatnonzero(~must); keep = np.flatnonzero(must)
            if len(keep) < maxq: keep = np.concatenate([keep, rng.choice(rest, maxq - len(keep), replace=False)])
            keep = np.sort(keep[:maxq]) if len(keep) > maxq else np.sort(keep); cm, isin, y = cm[keep], isin[keep], y[keep]
        # per-candidate summary of the inputs: max intensity and intensity-weighted mean energy at this m/z
        mx = np.zeros(len(cm)); num = np.zeros(len(cm)); den = np.zeros(len(cm))
        for (m, i), c in zip(S, ces):
            v = project(cm, m, i); mx = np.maximum(mx, v); num += v * c; den += v
        feat = np.stack([isin.astype(float), mx, np.where(den > 0, num / np.maximum(den, 1e-9), 0.0) / 100.0], 1)
        if V1:   # nearest-energy input (the output's starting point; several inputs at that energy: their mean) + the neighbours below / above the target energy
            t = g['ces'][j] if target is None else target[2]; ca = np.array(ces); P = [project(cm, m, i) for m, i in S]; dmin = np.abs(ca - t).min(); near = np.mean([P[k] for k in range(len(S)) if abs(ca[k] - t) == dmin], 0)
            lo = [k for k in range(len(S)) if ca[k] < t]; hi = [k for k in range(len(S)) if ca[k] > t]; z = np.zeros(len(cm))
            kl = max(lo, key=lambda k: ca[k]) if lo else None; kh = min(hi, key=lambda k: ca[k]) if hi else None
            feat = np.concatenate([feat, np.stack([near, P[kl] if lo else z, P[kh] if hi else z, z + ((t - ca[kl]) / 100 if lo else 0), z + ((ca[kh] - t) / 100 if hi else 0), z + bool(lo), z + bool(hi)], 1)], 1)
        return {'S': S, 'ces': ces, 'css': [g['cs'][k] for k in ins], 'tcs': g['cs'][j] if target is None else (target[2],), 'tce': g['ces'][j] if target is None else target[2], 'cm': cm, 'feat': feat, 'y': y, 'tnorm': float(np.sqrt(ti.sum())), 'tm': tm, 'ti': ti, 'g': g,
                'ad': ADDS.index(g['adduct']) if g['adduct'] in ADDS else 0, 'inst': inst_id(g['lib'], g['inst'])}

    def epoch_items(self, seed=0):
        """v3: every real target (a spectrum of a training group with >= 1 other spectrum) once + every pseudo target once, shuffled"""
        it = [(0, gi, j) for gi, g in enumerate(self.tr) if len(g['ces']) >= 2 for j in range(len(g['ces']))] + [(1, k, 0) for k in range(len(self.pse))]
        rng = np.random.default_rng(seed); o = rng.permutation(len(it)); print('v3 epoch items', len(it), '| real', sum(x[0] == 0 for x in it), '| pseudo', len(self.pse), flush=True)
        return [it[i] for i in o]

    def item_example(self, x, rng):
        kind, gi, j = x
        if kind == 1: return self.pseudo_example(rng, gi)
        g = self.tr[gi]; others = [k for k in range(len(g['ces'])) if k != j]; n = int(rng.integers(1, min(MAXIN, len(others)) + 1))
        return self.example(g, j, sorted(rng.choice(others, n, replace=False).tolist()), rng, 768)

    def pseudo_example(self, rng, idx=None):
        for _ in range(20):
            gi, t, lo, hi, w = self.pse[int(rng.integers(len(self.pse))) if idx is None else idx]; g = self.tr[gi]; a, c = int(rng.choice(lo)), int(rng.choice(hi))
            am, ai = self.spec(g, a); cmz, ci = self.spec(g, c); v = am.copy(); y = (ai ** (1 - w)) * (project(am, cmz, ci) ** w); ok = y > 1e-4
            if ok.sum() < 3: continue
            tm, ti = am[ok], y[ok] / y[ok].max(); n = int(rng.integers(1, min(MAXIN, len(g['ces'])) + 1))
            ins = sorted(rng.choice(len(g['ces']), n, replace=False).tolist()); return self.example(g, None, ins, rng, 768, target=(tm, ti, t))
        return None

    def train_example(self, rng):
        if V2 and rng.random() < 0.5:
            e = self.pseudo_example(rng)
            if e is not None: return e
        if rng.random() < 0.5 and self.foc: gi, j = self.foc[int(rng.integers(len(self.foc)))]; g = self.tr[gi]
        else: g = self.tr[int(rng.integers(len(self.tr)))]; j = int(rng.integers(len(g['ces'])))
        others = [k for k in range(len(g['ces'])) if k != j]; n = int(rng.integers(1, min(MAXIN, len(others)) + 1))
        ins = sorted(rng.choice(others, n, replace=False).tolist()); return self.example(g, j, ins, rng, 768)

    def test_examples(self, n_other=1500, seed=0):
        rng = np.random.default_rng(seed); foc = [(g, j) for g in self.te for j, c in enumerate(g['ces']) if c in FOCUS]
        oth = [(g, int(rng.integers(len(g['ces'])))) for g in [self.te[i] for i in rng.permutation(len(self.te))[:n_other]]]
        npx = [(g, j) for g in self.npx for j in range(len(g['ces']))]; lab = ['npex'] * len(npx) + ['focus'] * len(foc) + ['other'] * len(oth)
        out = []
        for g, j in npx + foc + oth:
            others = [k for k in range(len(g['ces'])) if k != j]
            if len(others) > MAXIN: others = sorted(sorted(others, key=lambda k: abs(g['ces'][k] - g['ces'][j]))[:MAXIN])
            out.append((g, j, others))
        out = [x + (l,) for x, l in zip(out, lab)]
        if V4:   # merged targets: 2% hold-out v4 groups (molecules outside training and npex), inputs = up to 4 other spectra nearest in mean energy
            nik = {g['ik'] for g in self.npx}; mg = [(g, j) for g in self.G1 if g['test'] and g['ik'] not in nik for j, c in enumerate(g['cs']) if len(c) > 1]
            for i in rng.permutation(len(mg))[:min(n_other, len(mg))]:
                g, j = mg[i]; others = sorted(sorted([k for k in range(len(g['cs'])) if k != j], key=lambda k: abs(g['ces'][k] - g['ces'][j]))[:MAXIN]); out.append((g, j, others, 'merged'))
        return out


def collate(E, dev):
    B = len(E); K = max(len(e['S']) for e in E); Q = max(len(e['cm']) for e in E)
    sp = torch.zeros(B, K, NP + 1, 2); sm = torch.zeros(B, K, NP + 1, dtype=torch.bool); ce = torch.zeros(B, K); cm = torch.zeros(B, Q, dtype=torch.float64)
    ft = torch.zeros(B, Q, NF); y = torch.zeros(B, Q); qm = torch.zeros(B, Q, dtype=torch.bool)
    cs = torch.zeros(B, K, MCE); csm = torch.zeros(B, K, MCE, dtype=torch.bool); tcs = torch.zeros(B, MCE); tcsm = torch.zeros(B, MCE, dtype=torch.bool)
    for b, e in enumerate(E):
        for k, ((m, i), c) in enumerate(zip(e['S'], e['ces'])):
            n = len(m); sp[b, k, 0, 0] = e['g']['prec']; sp[b, k, 0, 1] = 1.1; sp[b, k, 1:n + 1, 0] = torch.from_numpy(m).float(); sp[b, k, 1:n + 1, 1] = torch.from_numpy(i).float()
            sm[b, k, :n + 1] = True; ce[b, k] = c
            for u, x in enumerate(e['css'][k][:MCE]): cs[b, k, u] = x; csm[b, k, u] = True
        for u, x in enumerate(e['tcs'][:MCE]): tcs[b, u] = x; tcsm[b, u] = True
        q = len(e['cm']); cm[b, :q] = torch.from_numpy(e['cm']); ft[b, :q] = torch.from_numpy(e['feat']).float(); y[b, :q] = torch.from_numpy(e['y']).float(); qm[b, :q] = True
    t = lambda x: x.to(dev)
    return dict(sp=t(sp), sm=t(sm), ce=t(ce), cm=t(cm.float()), ft=t(ft), y=t(y), qm=t(qm), tce=t(torch.tensor([e['tce'] for e in E])), ad=t(torch.tensor([e['ad'] for e in E])),
                inst=t(torch.tensor([e['inst'] for e in E])), tnorm=t(torch.tensor([e['tnorm'] for e in E])), cs=t(cs), csm=t(csm), tcs=t(tcs), tcsm=t(tcsm))


class Fourier(nn.Module):
    def __init__(self, d, lo, hi):
        super().__init__(); self.register_buffer('f', torch.exp(torch.linspace(math.log(2 * math.pi / hi), math.log(2 * math.pi / lo), d // 2)))
    def forward(self, x): a = x.unsqueeze(-1).float() * self.f; return torch.cat([a.sin(), a.cos()], -1)


class XLayer(nn.Module):
    def __init__(self, d, h):
        super().__init__(); self.a = nn.MultiheadAttention(d, h, batch_first=True); self.n1 = nn.LayerNorm(d); self.n2 = nn.LayerNorm(d); self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    def forward(self, q, mem, pad):
        q = q + self.a(self.n1(q), mem, mem, key_padding_mask=pad, need_weights=False)[0]; return q + self.ff(self.n2(q))


class CEFill(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = DM.DreaMSBackbone(DM.BackboneCfg()); DM.load_ssl_state(self.backbone, CKPT)
        for p in self.backbone.parameters(): p.requires_grad = False
        self.unf = False
        self.fmz = Fourier(256, 0.001, 2000.0); self.fce = Fourier(64, 1.0, 400.0)
        self.proj = nn.Linear(1024, D); self.mz_in = nn.Sequential(nn.Linear(256, D), nn.GELU(), nn.Linear(D, D)); self.ce_in = nn.Sequential(nn.Linear(64, D), nn.GELU(), nn.Linear(D, D))
        self.ad = nn.Embedding(len(ADDS), D); self.inst = nn.Embedding(len(INSTS), D); self.prec = nn.Parameter(torch.zeros(D)); self.it_in = nn.Linear(1, D)
        self.fuse = nn.TransformerEncoder(nn.TransformerEncoderLayer(D, 8, 4 * D, 0.0, 'gelu', batch_first=True, norm_first=True), 3)
        self.nme = nn.Embedding(MCE + 1, D); nn.init.zeros_(self.nme.weight)   # v4: number of merged energies (zero init: single energies exactly as v3)
        self.q_in = nn.Sequential(nn.Linear(256 + NF, D), nn.GELU(), nn.Linear(D, D)); self.dec = nn.ModuleList([XLayer(D, 8) for _ in range(4)])
        self.head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D), nn.GELU(), nn.Linear(D, 2 if V1 else 1))
        if V1: nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)   # start exactly at the nearest-energy input spectrum

    def ce_enc(self, c, m):   # energy set -> D: ce_in(mean of the Fourier features over the set) + count embedding; a one-element set = v3's encoding
        f = self.fce(c); mf = m.unsqueeze(-1).float(); f = (f * mf).sum(-2) / mf.sum(-2).clamp(min=1)
        return self.ce_in(f) + self.nme(m.sum(-1).clamp(max=MCE))

    def forward(self, b):
        B, K, L, _ = b['sp'].shape; sp = b['sp'].reshape(B * K, L, 2)
        with torch.set_grad_enabled(self.unf and torch.is_grad_enabled()), torch.autocast('cuda', enabled=False):   # (11-14) --unfreeze: DreaMS gets gradients (kept in eval mode: no dropout)
            self.backbone.eval(); x = self.backbone(sp.float())                                   # (B*K, L, 1024), every spectrum padded to 65 (as pre-training)
        cond = (self.ad(b['ad']) + self.inst(b['inst']))[:, None, :]
        x = self.proj(x.float()).reshape(B, K, L, D) + self.mz_in(self.fmz(b['sp'][..., 0])) + self.it_in(b['sp'][..., 1:2]) + (self.ce_enc(b['cs'], b['csm']) if V4 else self.ce_in(self.fce(b['ce'])))[:, :, None, :] + cond[:, None]
        x[:, :, 0] = x[:, :, 0] + self.prec
        mem = x.reshape(B, K * L, D); pad = ~b['sm'].reshape(B, K * L); mem = self.fuse(mem, src_key_padding_mask=pad)
        q = self.q_in(torch.cat([self.fmz(b['cm']), b['ft']], -1)) + (self.ce_enc(b['tcs'], b['tcsm']) if V4 else self.ce_in(self.fce(b['tce'])))[:, None, :] + cond
        for l in self.dec: q = l(q, mem, pad)
        if V1:   # intensity = nearest-energy input * exp(scale) + new intensity (softplus, starts near 0)
            h = self.head(q).float(); return (b['ft'][..., 3] * torch.exp(h[..., 0].clamp(-6, 6)) + F.softplus(h[..., 1] - 6.0)) * b['qm']
        return F.softplus(self.head(q).squeeze(-1)) * b['qm']


def _ident(x): return x


def loss_fn(p, b):
    ps, ys = torch.sqrt(p + 1e-8) * b['qm'], torch.sqrt(b['y'])
    return (1 - (ps * ys).sum(1) / (ps.norm(dim=1) * b['tnorm'] + 1e-8)).mean()


def baselines(e):
    """peak lists predicted without a model, from the input spectra and energies"""
    S, ces, t = e['S'], np.array(e['ces']), e['tce']; grid = e['cm'][e['feat'][:, 0] > 0]; V = np.stack([project(grid, m, i) for m, i in S]); out = {}
    o = np.argsort(np.abs(ces - t)); out['nearest'] = V[o[0]]
    lo = [k for k in range(len(ces)) if ces[k] < t]; hi = [k for k in range(len(ces)) if ces[k] > t]
    if lo and hi:
        a = max(lo, key=lambda k: ces[k]); c = min(hi, key=lambda k: ces[k]); w = (t - ces[a]) / (ces[c] - ces[a])
        out['linear'] = (1 - w) * V[a] + w * V[c]; out['geometric'] = V[a] ** (1 - w) * V[c] ** w
    elif len(ces) >= 2:
        a, c = o[1], o[0]; w = (t - ces[a]) / (ces[c] - ces[a]) if ces[c] != ces[a] else 1.0   # extrapolation from the two nearest (log-linear, floor 1e-3, clipped)
        out['linear'] = np.clip((1 - w) * V[a] + w * V[c], 0, None); out['geometric'] = np.clip(np.exp((1 - w) * np.log(V[a] + 1e-3) + w * np.log(V[c] + 1e-3)) - 1e-3, 0, None)
    else: out['linear'] = out['geometric'] = V[0]
    tcs = e.get('tcs', (t,))
    if len(tcs) > 1:   # v4: merged target = sum of the single-energy inputs at its energies when all are present (A-style), else the nearest-energy baseline
        css = e['css']; hit = [next((k for k in range(len(css)) if css[k] == (c,)), None) for c in tcs]
        out['sum'] = sum(V[k] for k in hit) if all(h is not None for h in hit) else out['nearest']
    return grid, out


@torch.no_grad()
def evaluate(model, data, dev, tests, bs=8, maxq=6000, log=None):
    model.eval(); R = collections.defaultdict(list); rng = np.random.default_rng(1)
    for s in range(0, len(tests), bs):
        E = [data.example(g, j, ins, rng, maxq) for g, j, ins, _ in tests[s:s + bs]]
        with torch.autocast('cuda', dtype=torch.bfloat16): p = model(collate(E, dev)).float().cpu().numpy()
        for k, e in enumerate(E):
            t = e['tce']; oc = np.array(e['ces']); pos = 'between' if oc.min() < t < oc.max() else 'above' if t > oc.max() else 'below'
            lb = tests[s + k][3]; fc = t in FOCUS
            fc = fc and lb != 'merged'; tags = [lb, f'{lb} {pos}'] + ([f'{lb} {t:g} eV'] if fc else []) + ([f'{lb} 35/50/80'] if fc and lb == 'npex' else []) + (['other tims'] if e['inst'] == 3 and lb == 'other' else [])
            grid, bl = baselines(e); r = {'model': cosine(e['cm'], p[k, :len(e['cm'])], e['tm'], e['ti']), 'model_sqrt': cosine(e['cm'], p[k, :len(e['cm'])], e['tm'], e['ti'], True)}
            for n, v in bl.items(): r[n] = cosine(grid, v, e['tm'], e['ti']); r[n + '_sqrt'] = cosine(grid, v, e['tm'], e['ti'], True)
            for tg in tags: R[tg].append(r)
    rows = []
    for tg in sorted(R):
        v = R[tg]; m = {k: float(np.mean([x[k] for x in v])) for k in v[0]}; d = np.array([x['model'] - max(x['nearest'], x['linear'], x['geometric'], x.get('sum', -1)) for x in v])
        rows.append((tg, len(v), m)); print(f"{tg:18s} n {len(v):5d} | cos model {m['model']:.3f} nearest {m['nearest']:.3f} linear {m['linear']:.3f} geometric {m['geometric']:.3f} | sqrt-cos model {m['model_sqrt']:.3f} nearest {m['nearest_sqrt']:.3f} linear {m['linear_sqrt']:.3f} geom {m['geometric_sqrt']:.3f} | model - best baseline per example {d.mean():+.3f} (se {d.std() / max(1, len(d)) ** 0.5:.3f})" + (f" | sum-of-singles {m['sum']:.3f}" if 'sum' in m else ''), flush=True)
    if log: json.dump([(a, n, m) for a, n, m in rows], open(log, 'w'), indent=1)
    model.train()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--steps', type=int, default=20000); ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--lr', type=float, default=3e-4); ap.add_argument('--smoke', action='store_true'); ap.add_argument('--v1', action='store_true'); ap.add_argument('--v2', action='store_true'); ap.add_argument('--v3', action='store_true'); ap.add_argument('--v4', action='store_true'); ap.add_argument('--unfreeze', type=int, default=0, help='DreaMS layers to train from the top (-1 = all of DreaMS)'); ap.add_argument('--bb_lr_mult', type=float, default=0.1); ap.add_argument('--init'); ap.add_argument('--eval_every', type=int, default=5000); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); dev = 'cuda'; torch.manual_seed(0); data = Data(); tests = data.test_examples(200 if a.smoke else 1500)
    if a.smoke: tests = tests[:40] + tests[-40:]; a.steps = 60; a.eval_every = 60
    print('test examples', collections.Counter(x[3] for x in tests), flush=True)
    model = CEFill().to(dev)
    if a.unfreeze:   # (11-14 user "试一下打开dreams部分的更新") the top N transformer layers (+ the final LayerNorm), or all of DreaMS; lr x bb_lr_mult
        bb = model.backbone; te = bb.transformer_encoder; nl = te.n_layers
        sel = list(bb.parameters()) if a.unfreeze < 0 else [p for i in range(nl - a.unfreeze, nl) for m in (te.atts[i], te.ffs[i], te.scales[2 * i], te.scales[2 * i + 1]) for p in m.parameters()] + list(te.scales[2 * nl].parameters())
        for p in sel: p.requires_grad = True
        model.unf = True; print('DreaMS unfrozen:', 'all' if a.unfreeze < 0 else f'top {a.unfreeze} of {nl} layers', '|', sum(p.numel() for p in sel) / 1e6, 'M params, lr x', a.bb_lr_mult, flush=True)
    bbp = {id(p) for p in model.backbone.parameters()}; tr = [p for p in model.parameters() if p.requires_grad]; trb = [p for p in tr if id(p) in bbp]; trh = [p for p in tr if id(p) not in bbp]
    print('trainable', sum(p.numel() for p in tr) / 1e6, 'M', flush=True)
    if a.init:
        sd = torch.load(a.init, map_location=dev); r = model.load_state_dict(sd, strict=False); print('init from', a.init, '| backbone in checkpoint', any(k.startswith('backbone.') for k in sd), '| missing (non-backbone)', [k for k in r.missing_keys if not k.startswith('backbone.')], '| unexpected', r.unexpected_keys, flush=True)
    if V3:
        items = data.epoch_items(); 
        if a.smoke: items = items[:a.bs * 60]
        a.steps = (len(items) + a.bs - 1) // a.bs; print('v3: 1 epoch =', a.steps, 'steps of', a.bs, flush=True)
    groups = [{'params': trh, 'lr': a.lr}] + ([{'params': trb, 'lr': a.lr * a.bb_lr_mult}] if trb else [])
    opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=0.01); sched = torch.optim.lr_scheduler.OneCycleLR(opt, [g['lr'] for g in groups], total_steps=a.steps, pct_start=0.05)
    keep = lambda k: a.unfreeze != 0 or not k.startswith('backbone.')   # an unfrozen DreaMS is saved with the model
    from torch.utils.data import IterableDataset, DataLoader
    class DS(IterableDataset):
        def __iter__(s):
            wi = torch.utils.data.get_worker_info(); rng = np.random.default_rng(1000 + (wi.id if wi else 0))
            if V3:   # one pass: worker w takes batches w, w + nw, ... (the DataLoader interleaves the workers round-robin)
                nw, w = (wi.num_workers, wi.id) if wi else (1, 0)
                for b in range(w, a.steps, nw):
                    E = [data.item_example(x, rng) for x in items[b * a.bs:(b + 1) * a.bs]]; E = [e for e in E if e is not None]
                    if E: yield E
                return
            while True: yield [data.train_example(rng) for _ in range(a.bs)]
    dl = iter(DataLoader(DS(), batch_size=None, collate_fn=_ident, num_workers=0 if a.smoke else 8, prefetch_factor=None if a.smoke else 4)); t0 = time.time(); run = []
    for step in range(1, a.steps + 1):
        try: b = collate(next(dl), dev)
        except StopIteration:
            print('data exhausted at step', step, '- final eval', flush=True)
            evaluate(model, data, dev, tests, log=f'{a.out}/eval_{step - 1}.json'); torch.save({k: v for k, v in model.state_dict().items() if keep(k)}, f'{a.out}/model.pt'); break
        with torch.autocast('cuda', dtype=torch.bfloat16): p = model(b)
        loss = loss_fn(p.float(), b); opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(tr, 1.0); opt.step(); sched.step(); run.append(loss.item())
        if step % (10 if a.smoke else 200) == 0: print(f'step {step}/{a.steps} loss {np.mean(run):.4f} ({time.time() - t0:.0f}s, max mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB)', flush=True); run = []
        if step % a.eval_every == 0 or step == a.steps:
            evaluate(model, data, dev, tests, log=f'{a.out}/eval_{step}.json'); torch.save({k: v for k, v in model.state_dict().items() if keep(k)}, f'{a.out}/model.pt')


if __name__ == '__main__': main()
