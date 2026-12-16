"""(12-12 midx2) retrained fp-models-v2 checkpoint vs the published one, on dataset A (c2_np_recs2: 250 common NPs, held out of
both trainings as 'forced' val structures): candidate score = pool fp . logits (score_model.Scorer), per record:
Spearman of candidate scores, rank-1 agreement, MRR@25 of the true structure for each model.
  python fpv2_compare.py PUBLISHED.pt RETRAINED.pt [merged]"""
import sys, json, numpy as np, pickle, casmi_core as cc, score_model
from scipy.stats import spearmanr
from hard_logits_combo_merge import merge_peaks
pub, new = sys.argv[1], sys.argv[2]; merged = len(sys.argv) > 3 and sys.argv[3] == 'merged'
pool = cc.Pool('.'); recs = pickle.load(open('data/c2_np_recs2.pkl', 'rb'))
A, B = score_model.Scorer(pub), score_model.Scorer(new)
rows = []
for r in recs:
    specs = [dict(mz=mz, it=it, prec=p, adduct=a, instrument=ins, ce=c, mode=m)
             for (mz, it), p, a, ins, c, m in zip(r['spec'], r['prec'], r['adduct'], r['instr'], r['ce'], r['mode'])]
    if merged:
        mz, it = merge_peaks(r['spec'])
        specs = [dict(mz=mz, it=it, prec=float(np.median([s['prec'] for s in specs])), adduct=specs[0]['adduct'], instrument=specs[0]['instrument'],
                      ce=float(np.mean([s['ce'] for s in specs])), mode=float(np.mean([s['mode'] for s in specs])))]
    cfp = pool.fps(r['cand']).astype(np.float32)
    sa, sb = cfp @ A.logits(specs).astype(np.float32), cfp @ B.logits(specs).astype(np.float32)
    def mrr(s):
        if r['truth'] < 0: return 0.0
        rk = 1 + int((s > s[r['truth']]).sum()); return 1.0 / rk if rk <= 25 else 0.0
    rows.append(dict(n=len(sa), sp=float(spearmanr(sa, sb).statistic) if len(sa) > 2 else 1.0, top1=int(sa.argmax() == sb.argmax()), ma=mrr(sa), mb=mrr(sb)))
sp = [x['sp'] for x in rows if np.isfinite(x['sp'])]
print(json.dumps(dict(records=len(rows), median_spearman=float(np.median(sp)), top1_agreement=float(np.mean([x['top1'] for x in rows])),
                      mrr25_published=float(np.mean([x['ma'] for x in rows])), mrr25_retrained=float(np.mean([x['mb'] for x in rows])))))
