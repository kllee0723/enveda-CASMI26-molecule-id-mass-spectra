"""(12-01 SUBMISSION.md "下次提交顺手做" GLACIER speed-up, user "1没做吗？") Patch the gl_cos_kaggle.py EMBEDDED in the fusion e2e driver (the 11-26
query-sqrt version, older than ms2smiles/gl_cos_kaggle.py) with exactly the two output-preserving speed-ups of the local file:
  1 _cos: vectorised pair search, greedy matching in the original order (bit-identical)
  2 GL_PIPE > 0: DataLoader workers featurise + collate the same a.bs slices (same GPU batches -> bit-identical predictions at OMP 1)
Nothing else of the local file (GL_ROUTE / GL_QSQRT / GL_SCORE / GL_MERGE) is taken. patch(src) -> src."""


def rep(s, a, b):
    assert s.count(a) == 1, (s.count(a), a[:90]); return s.replace(a, b)


COS_OLD = """    pairs = []
    for x_, x in enumerate(m1):
        t = max(tol, x * ppm * 1e-6); lo, hi = np.searchsorted(m2, x - t), np.searchsorted(m2, x + t, 'right')
        for b in range(lo, hi): pairs.append((i1[x_] * i2[b], x_, b))
    u1, u2, s = set(), set(), 0.0
    for v, p, q in sorted(pairs, reverse=True):
        if p in u1 or q in u2: continue
        u1.add(p); u2.add(q); s += v
"""
COS_NEW = """    m1 = np.asarray(m1, float); t = np.maximum(tol, m1 * ppm * 1e-6)   # (12-01 gl_speed_patch) vectorised pair search, original greedy order -> bit-identical
    lo, hi = np.searchsorted(m2, m1 - t), np.searchsorted(m2, m1 + t, 'right'); cnt = hi - lo; s = 0.0
    if cnt.sum():
        p = np.repeat(np.arange(len(m1)), cnt); q = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt) + np.repeat(lo, cnt)
        v = i1[p] * i2[q]; u1 = np.zeros(len(m1), bool); u2 = np.zeros(len(m2), bool)
        for k in np.lexsort((-q, -p, -v)).tolist():
            a_, b_ = p[k], q[k]
            if u1[a_] or u2[b_]: continue
            u1[a_] = True; u2[b_] = True; s += v[k]
"""
LOOP_OLD = """cache, canon, stopped = {}, {}, False
with torch.no_grad():
    for s in range(0, len(jobs), a.bs):
"""
LOOP_NEW = """cache, canon, stopped = {}, {}, False
PIPE = int(os.environ.get('GL_PIPE', '0'))   # (12-01 gl_speed_patch) > 0: DataLoader workers featurise + collate the same slices


def _ident(x): return x


class _Batches(torch.utils.data.Dataset):   # the same a.bs slices as the serial loop -> the same GPU batches
    def __len__(self): return (len(jobs) + a.bs - 1) // a.bs

    def __getitem__(self, b):
        items, idx, bad, cz = [], [], [], {}
        for q in range(b * a.bs, min((b + 1) * a.bs, len(jobs))):   # job positions (DataLoader turns tuples into lists)
            j = jobs[q]
            if j[0] not in cz: cz[j[0]] = gl.canon(j[0])
            c = cz[j[0]]
            if c is None: bad.append(q); continue
            try: items.append(gl_fast.cache_item(FZ, gl_ds, FCACHE, c, j[1], j[3], j[2]) if FAST else FZ.item(c, j[1], j[3], j[2])); idx.append(q)
            except Exception: bad.append(q)
        return b, idx, bad, (gl_ds.IntenDataset.collate_fn(items) if items else None)


with torch.no_grad():
    if PIPE > 0:
        print(f'GL cos: pipelined featurisation, {PIPE} workers', flush=True)
        dl = torch.utils.data.DataLoader(_Batches(), batch_size=None, shuffle=False, num_workers=PIPE, prefetch_factor=4, persistent_workers=False, collate_fn=_ident)
        for b, idx, bad, batch in dl:
            if a.deadline and time.time() > a.deadline: stopped = True; break
            for q in bad: cache[jobs[q]] = None
            if batch is not None:
                for q, sp in zip(idx, m.predict_inten_frag_batch(gl._batch_to_device(batch, DEV))['spec']):
                    cache[jobs[q]] = gl.post(sp.float().cpu().numpy())
            if (b * a.bs) % (a.bs * 200) == 0: print(f'GL cos: predicted {b * a.bs}/{len(jobs)} ({time.time() - t0:.0f}s)', flush=True)
        del dl
    for s in (range(0, len(jobs), a.bs) if PIPE <= 0 else ()):
"""


def patch(src):
    src = rep(src, COS_OLD, COS_NEW)
    return rep(src, LOOP_OLD, LOOP_NEW)


if __name__ == '__main__':
    import sys
    out = patch(open(sys.argv[1]).read()); open(sys.argv[2], 'w').write(out); print('patched ->', sys.argv[2])
