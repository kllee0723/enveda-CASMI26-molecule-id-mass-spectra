"""(11-17 user "b，用23.9%") v13g_mix3/heavy_cut.py with the >500 Da share as an argument (mix4 0.18, v8 0.239).
  python ms2smiles/heavy_cut2.py <in> <out> <seed> <share>"""
import re, sys, random
src, out, seed, sh = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]); rx = re.compile(r'Neutral monoisotopic mass: ([0-9.]+) Da'); L = open(src).readlines()
m = [float(rx.search(l).group(1)) for l in L]; h = sum(x > 500 for x in m); n = len(L); k = min(1.0, sh * (n - h) / ((1 - sh) * h)) if h else 1.0; r = random.Random(seed)
keep = [l for l, x in zip(L, m) if x <= 500 or r.random() < k]; open(out, 'w').writelines(keep)
print(f'{n:,} rows, {h / n:.3f} above 500 Da, keep fraction {k:.3f} -> {len(keep):,} rows, {sum(1 for l in keep if float(rx.search(l).group(1)) > 500) / len(keep):.3f} above 500 Da')
