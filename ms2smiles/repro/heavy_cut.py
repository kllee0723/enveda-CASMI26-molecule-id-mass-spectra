"""RECONSTRUCTED 12-11 (not byte-identical source), see ms2smiles/REPRODUCE_E2E_MIX.md. Stand-in for the lost
v13g_mix3/heavy_cut.py used by mix3 / mix4 (and mix5's first cut): down-sample simulated rows whose neutral mass is > 500 Da
so that they are 18 % of the rows.

Source: ms2smiles/heavy_cut2.py (git fb51557), whose docstring reads "v13g_mix3/heavy_cut.py with the >500 Da share as an
argument (mix4 0.18, ...)", and logs/e2e_mix5/rows.sh, which called the original as `heavy_cut.py <in> <out> <seed>`.
This file keeps that 3-argument call and fixes the share at 0.18; the sampling code is heavy_cut2.py's verbatim, so with the
same input file and seed the output is expected to be identical (cannot be verified: the original is deleted).
Check against logs/e2e_mix5/rows.out: npex 1,210,469 rows, 0.377 above 500 Da -> keep 0.363 -> 919,339 rows (seed 1);
COCONUT 389,594 -> 322,925 (seed 2).

  python ms2smiles/repro/heavy_cut.py <in.jsonl> <out.jsonl> <seed> [share=0.18]
"""
import re, sys, random

SHARE = 0.18


def main():
    src, out, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]); sh = float(sys.argv[4]) if len(sys.argv) > 4 else SHARE
    rx = re.compile(r'Neutral monoisotopic mass: ([0-9.]+) Da'); L = open(src).readlines()
    m = [float(rx.search(l).group(1)) for l in L]; h = sum(x > 500 for x in m); n = len(L)
    k = min(1.0, sh * (n - h) / ((1 - sh) * h)) if h else 1.0; r = random.Random(seed)
    keep = [l for l, x in zip(L, m) if x <= 500 or r.random() < k]; open(out, 'w').writelines(keep)
    print(f'{n:,} rows, {h / n:.3f} above 500 Da, keep fraction {k:.3f} -> {len(keep):,} rows, '
          f'{sum(1 for l in keep if float(rx.search(l).group(1)) > 500) / len(keep):.3f} above 500 Da')


if __name__ == '__main__':
    main()
