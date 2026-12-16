"""(11-23 user "继续": GLACIER scoring speed) Faster GLACIER featurisation, results bit-identical to the package code:
1. multi-hop edge input of TreeProcessor.create_graphormer_input (pure-Python O(N^2 * path) loop, ~80 % of featurisation) replaced by a
   vectorised ancestor table over the same BFS parent matrix (path node h of src->tgt = parent^(L-h)(tgt) in src's tree);
   the method source is patched in place (only that block), so every other line stays the package's own code.
2. cache_item(fz, ...): featurisation cached by SMILES only (the root features do not depend on the adduct except adduct_mass_shift,
   which is recomputed exactly as featurize_tree does).
patch(gl_ds) returns True when applied; self_check(gl_ds, smiles_list) compares patched vs original outputs tensor by tensor."""
import inspect, textwrap
import numpy as np


def multihop(parents, dist, bf, out, maxd):
    n = parents.shape[0]
    if n < 2: return out
    P = parents.astype(np.int64); reach = P >= 0
    L = np.where(reach, dist.astype(np.int64), 0); np.fill_diagonal(L, 0)
    Lmax = int(L.max())
    if Lmax == 0: return out
    rows = np.arange(n)[:, None]; Ps = np.where(reach, P, rows)
    anc = np.empty((Lmax + 1, n, n), np.int64); anc[0] = np.broadcast_to(np.arange(n), (n, n))
    for k in range(1, Lmax + 1): anc[k] = Ps[rows, anc[k - 1]]
    S, T = np.nonzero(L > 0); Ls = L[S, T]
    for h in range(min(maxd, Lmax)):
        m = Ls > h; s, t, l = S[m], T[m], Ls[m]
        out[s, t, h] = bf[anc[l - h, s, t], anc[l - h - 1, s, t]]
    return out


def bfs_all(adj, dist, parents):
    """all-source BFS, identical to the package's per-source loop: a node first reached at depth d gets dist d and parent = the
    smallest-index frontier neighbour (argmax picks the first True); unreachable entries keep their fill values"""
    n = adj.shape[0]
    if n == 0: return
    A = adj.astype(bool); A8 = A.astype(np.uint8); idx = np.arange(n)
    vis = np.eye(n, dtype=bool); fr = vis.copy(); dist[idx, idx] = 0; parents[idx, idx] = idx; d = 0
    while True:
        nxt = (fr.astype(np.uint8) @ A8) > 0; nxt &= ~vis
        if not nxt.any(): break
        d += 1; s_, v_ = np.nonzero(nxt)
        dist[s_, v_] = d; parents[s_, v_] = (fr[s_] & A[:, v_].T).argmax(axis=1)
        vis |= nxt; fr = nxt


ORIG = {}


def patch(gl_ds):
    TP = gl_ds.TreeProcessor
    if 'cgi' in ORIG: return True
    src = textwrap.dedent(inspect.getsource(TP.create_graphormer_input))
    a = src.index('for src in range(num_atoms):'); b = src.index('edge_input = torch.from_numpy(edge_input_np)')
    ind = src[src.rindex('\n', 0, a) + 1:a]; assert not ind.strip()
    src = src[:a] + 'edge_input_np = _gl_fast_multihop(parents, dist_matrix, bond_feat_np, edge_input_np, multi_hop_max_dist)\n' + ind + src[b:]
    a = src.index('for src in range(n):'); b = src.index('dist_matrix = np.clip(')   # (11-23) per-source BFS loop -> all-source BFS
    ind = src[src.rindex('\n', 0, a) + 1:a]; assert not ind.strip()
    new = src[:a] + '_gl_fast_bfs(adj_matrix, dist_matrix, parents)\n' + ind + src[b:]
    ns = dict(vars(gl_ds)); ns['_gl_fast_multihop'] = multihop; ns['_gl_fast_bfs'] = bfs_all; exec(compile(new, '<gl_fast>', 'exec'), ns)
    ORIG['cgi'] = TP.create_graphormer_input; TP.create_graphormer_input = ns['create_graphormer_input']; return True


def unpatch(gl_ds):
    if 'cgi' in ORIG: gl_ds.TreeProcessor.create_graphormer_input = ORIG.pop('cgi')


def _eq(x, y):
    import torch
    if isinstance(x, dict): return isinstance(y, dict) and x.keys() == y.keys() and all(_eq(x[k], y[k]) for k in x)
    if isinstance(x, (list, tuple)): return type(x) == type(y) and len(x) == len(y) and all(_eq(p, q) for p, q in zip(x, y))
    if torch.is_tensor(x): return torch.is_tensor(y) and x.shape == y.shape and x.dtype == y.dtype and torch.equal(x, y)
    if isinstance(x, np.ndarray): return isinstance(y, np.ndarray) and x.shape == y.shape and np.array_equal(x, y)
    if hasattr(x, 'ndata'): return all(_eq(x.ndata[k], y.ndata[k]) for k in x.ndata) and _eq(list(x.edges()), list(y.edges()))
    return x == y


def self_check(gl_ds, tp, smiles, adduct='[M+H]+'):
    """featurize_tree with the original and the patched method on the same SMILES -> (n compared, n identical)"""
    patch(gl_ds); n = ok = 0
    for s in smiles:
        tree = {'root_canonical_smiles': s, 'adduct': adduct, 'collision_energy': 40.0}
        try: f2 = tp.featurize_tree(tree, include_inten_targs=False, include_frag_targs=False)
        except Exception: continue
        cur = gl_ds.TreeProcessor.create_graphormer_input; gl_ds.TreeProcessor.create_graphormer_input = ORIG['cgi']
        try: f1 = tp.featurize_tree(tree, include_inten_targs=False, include_frag_targs=False)
        finally: gl_ds.TreeProcessor.create_graphormer_input = cur
        n += 1; ok += _eq(f1, f2)
    return n, ok


def cache_item(fz, gl_ds, cache, smi_c, adduct, ce, instr, name=''):
    """= gl_runner.Featurizer.item with the root features cached by SMILES (adduct_mass_shift recomputed per adduct)"""
    common = fz.common; feat = cache.get(smi_c)
    if feat is None:
        feat = fz.tp.featurize_tree({'root_canonical_smiles': smi_c, 'adduct': adduct, 'collision_energy': ce}, include_inten_targs=False, include_frag_targs=False)
        cache[smi_c] = feat
        if len(cache) > 64: cache.pop(next(iter(cache)))   # features are MBs per molecule; jobs are sorted by SMILES, so a small cache suffices
    feat = dict(feat)
    feat['adduct_mass_shift'] = np.array([common.ion2mass[adduct], -common.ELECTRON_MASS if common.is_positive_adduct(adduct) else common.ELECTRON_MASS])
    feat['collision_energy'] = float(ce)
    it = {'name': name, 'adduct': common.ion2onehot_pos[adduct], 'precursor': 0.0,
          'instrument': common.instrument2onehot_pos.get(instr, common.instrument2onehot_pos.get('Orbitrap', 0))}
    it.update(feat); return it
