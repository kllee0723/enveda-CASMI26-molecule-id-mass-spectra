"""(11-25 user "继续" after spec_noise_pairs.py) Noise model that makes a simulated (GLACIER) spectrum of the e2e training rows look like a timsTOF real one,
fitted on the paired analysis (logs/spec_noise_pairs.json, timsTOF) and the unpaired one (spec_domain_stats.py):
  1 intensity jitter     x 10^N(0, JIT) per peak, renormalised (matched-peak log10 ratio sd 0.61 is mostly GLACIER error -> JIT 0.25)
  2 isotopes             peaks >= 0.05 get an M+1 at +1.00336 with prob P_ISO 0.75, relative ~ 0.011 x (m/z / 16) (real: 70-82 % of strong fragments,
                         precursor M+1 ~ 0.18); simulated spectra have none
  3 noise peaks          Poisson(N_NOISE 5) per spectrum, intensity lognormal (median 0.033, log10 sd 0.40 = real unexplained non-isotope peaks),
                         15 % at m/z 50-100, the rest uniform 100 .. precursor
  4 m/z jitter           x (1 + N(3, 6) ppm) (real - simulated of matched peaks: +2.9 +- 6.0 ppm)
  5 row form of the real rows (build_data.spectrum_block + rule 13): drop > precursor + 2 Da, max-normalise, intensity >= 0.01, strongest 32, 4 / 3 decimals
     (simulated rows keep peaks down to 0.001 (draw floor 0.032 on sqrt intensities) -> the "floor" variant = step 5 only)
noisify(pk, prec, rng, mode='full'|'floor') -> new pk list.  Check: python ms2smiles/sim_noise.py check [N 1500] -> stats of timsTOF real / sim raw /
sim floor / sim full on train_ep2.jsonl rows (same measures as spec_domain_stats.py)."""
import json, os, random, re, sys
import numpy as np
JIT, P_ISO, ISO_K, N_NOISE, NZ_MED, NZ_SD, LOW = 0.25, 0.9, 0.011 / 16, 3, 0.033, 0.40, 0.15   # (11-25 check: 0.75 / 5 gave iso 0.55 vs 0.67, peaks 21 vs 18)
ISO = 1.00336


def row_form(mz, it, prec):
    k = mz <= prec + 2.0; mz, it = mz[k], it[k]
    if not len(it) or it.max() <= 0: return []
    it = it / it.max(); k = it >= 0.01; mz, it = mz[k], it[k]
    if len(mz) > 32: o = np.argsort(-it, kind='stable')[:32]; mz, it = mz[o], it[o]
    o = np.argsort(mz, kind='stable'); return [[round(float(a), 4), round(float(b), 3)] for a, b in zip(mz[o], it[o])]


def noisify(pk, prec, rng, mode='full'):
    a = np.asarray(pk, float).reshape(-1, 2); mz, it = a[:, 0].copy(), a[:, 1].copy()
    if mode == 'floor' or not len(mz): return row_form(mz, it, prec)
    it = it * 10 ** rng.normal(0, JIT, len(it)); it = it / it.max()
    s = np.flatnonzero((it >= 0.05) & (rng.random(len(it)) < P_ISO))
    im, ii = mz[s] + ISO, it[s] * np.clip(ISO_K * mz[s] * rng.lognormal(0, 0.25, len(s)), 0.02, 0.8)
    n = rng.poisson(N_NOISE); lo = rng.random(n) < LOW
    nm = np.where(lo, rng.uniform(50, 100, n), rng.uniform(100, max(101.0, prec), n)); ni = 10 ** rng.normal(np.log10(NZ_MED), NZ_SD, n)
    mz = np.concatenate([mz, im, nm]); it = np.concatenate([it, ii, ni])
    mz = mz * (1 + rng.normal(3e-6, 6e-6, len(mz)))
    return row_form(mz, it, prec)


def stats(blocks):
    out = []
    for p, pk in blocks:
        a = np.asarray(pk, float).reshape(-1, 2)
        if not len(a): continue
        mz, it = a[:, 0], a[:, 1]; ip = np.flatnonzero(np.abs(mz - p) < 0.01); pi = it[ip].max() if len(ip) else 0.0
        i1 = np.flatnonzero(np.abs(mz - (p + ISO)) < 0.002); strong = np.flatnonzero((it >= 0.2) & (mz < p - 1))
        fi = sum(bool(np.any(np.abs(mz - (mz[j] + ISO)) < 0.002)) for j in strong) / max(1, len(strong))
        out.append((len(a), np.median(it), (it < 0.05).mean(), pi > 0, len(i1) > 0, fi, (mz < 100).mean()))
    o = np.array(out, float)
    return dict(spectra=len(o), peaks_med=float(np.median(o[:, 0])), int_med=round(float(np.median(o[:, 1])), 3), weak_share=round(float(o[:, 2].mean()), 3),
                prec_present=round(float(o[:, 3].mean()), 3), prec_iso=round(float(o[:, 4].mean()), 3), frag_iso=round(float(o[:, 5].mean()), 3), low_mz_share=round(float(o[:, 6].mean()), 3))


if __name__ == '__main__' and sys.argv[1:2] == ['check']:
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 1500
    O = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/e2e_oldsim_v1/train_ep2.jsonl'
    INS = re.compile(r'Instrument: ([^.\n]+)\.'); BLK = re.compile(r'\n(\[[^\]]+\][+-]?) ([^:]+): <spec>(\{.*?\})</spec>')
    rr = random.Random(2); fsz = os.path.getsize(O); B = {'GLACIER': [], 'timsTOF': []}; got = {'GLACIER': 0, 'timsTOF': 0}
    with open(O, 'rb') as f:
        while min(got.values()) < N:
            f.seek(rr.randrange(fsz)); f.readline(); l = f.readline()
            if not l: continue
            u = json.loads(l)['messages'][1]['content']; m = INS.search(u); g = m.group(1) if m else None
            if g not in B or got[g] >= N: continue
            got[g] += 1
            for ad, ce, js in BLK.findall(u):
                if 'merged' in ce: continue
                s = json.loads(js); B[g].append((s['p'], s['pk']))
    rng = np.random.default_rng(0)
    R = {'timsTOF real (single)': stats(B['timsTOF']), 'sim raw (single)': stats(B['GLACIER']),
         'sim floor 0.01 / 32': stats([(p, noisify(pk, p, rng, 'floor')) for p, pk in B['GLACIER']]),
         'sim full noise': stats([(p, noisify(pk, p, rng, 'full')) for p, pk in B['GLACIER']])}
    import pandas as pd; pd.set_option('display.width', 250); print(pd.DataFrame(R).T.to_string())
