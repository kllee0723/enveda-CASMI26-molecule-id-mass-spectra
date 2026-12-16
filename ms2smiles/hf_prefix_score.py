"""(11-19 user "现在logp打分很慢，需要优化…vllm换hf，前缀缓存共享等能提速多少？先本地试，但不要影响训练")
Teacher-forcing log P(SMILES | prompt) with HF transformers, two ways, for speed / agreement tests against infer_e2e --score_only (vLLM):
  full   : every candidate = prompt + SMILES + <|im_end|> in one padded batch (as tt_train score_epoch; prompt recomputed per candidate)
  prefix : prompt (with the spectra) run ONCE with use_cache -> cache copied to the batch (reorder_cache) -> only the candidate tails
           are run (prompt ~300 tokens vs tail ~40: the per-candidate compute drops several times; Qwen3.5 hybrid cache = gated
           delta net conv / recurrent states + full-attention KV, both copied)
Candidates are RDKit-canonicalised as infer_e2e union_scores (or read from a canonical cache, --canon_cache).
  arc26 python (PYTHONPATH=ms2smiles, E2E_INSTRUMENT=timsTOF):
  python ms2smiles/hf_prefix_score.py --model_dir M --prompts prompts.json --cands union.csv [--mols V0003,..] [--n 64] --mode prefix|full|both
        [--device cuda|cpu] [--dtype float16|bfloat16|float32] [--bs 64] [--out lp.json]"""
import argparse, copy, json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def load(model_dir, dev, dtype):
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
    from spec_encoder import SpectrumVisual, load_encoder_weights
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(model_dir, dtype=dtype)
    model.config.vision_config.spatial_merge_size = 1
    vis = SpectrumVisual(int(model.config.text_config.hidden_size)).to(dtype=dtype).dreams_fp32(dtype)   # (11-28) DreaMS encoder fp32 in fp16 / bf16 models
    assert load_encoder_weights(vis, model_dir) > 0
    model.model.visual = vis; model.to(dev).eval()
    return tok, model


def tails_of(tok, smiles, end):
    return [tok(s, add_special_tokens=False)['input_ids'] + [end] for s in smiles]


@torch.no_grad()
def score_full(model, b, tails, pad_id, end, dev, bs):
    ids0 = b['input_ids'][0].cpu(); P = len(ids0); res = []
    for i in range(0, len(tails), bs):
        tt = tails[i:i + bs]; B = len(tt); L = P + max(len(t) for t in tt)
        ids = torch.full((B, L), end, dtype=torch.long); att = torch.zeros((B, L), dtype=torch.long)
        for j, t in enumerate(tt):
            x = torch.cat([ids0, torch.tensor(t)]); ids[j, :len(x)] = x; att[j, :len(x)] = 1
        ids, att = ids.to(dev), att.to(dev)
        out = model(input_ids=ids, attention_mask=att, pixel_values=torch.cat([b['pixel_values']] * B).to(dev),
                    image_grid_thw=torch.cat([b['image_grid_thw']] * B).to(dev), mm_token_type_ids=(ids == pad_id).long())
        lp = torch.log_softmax(out.logits.float(), -1)
        for j, t in enumerate(tt):
            pos = torch.arange(P - 1, P - 1 + len(t), device=dev); res.append(float(lp[j, pos, torch.tensor(t, device=dev)].sum()))
    return res


@torch.no_grad()
def score_prefix(model, b, tails, pad_id, end, dev, bs):
    ids0 = b['input_ids'].to(dev); P = ids0.shape[1]
    out = model(input_ids=ids0, attention_mask=torch.ones_like(ids0), pixel_values=b['pixel_values'].to(dev), image_grid_thw=b['image_grid_thw'].to(dev),
                mm_token_type_ids=(ids0 == pad_id).long(), use_cache=True)
    cache0 = out.past_key_values; l0 = torch.log_softmax(out.logits[0, -1].float(), -1); res = []
    for i in range(0, len(tails), bs):
        tt = tails[i:i + bs]; B = len(tt); T = max(len(t) for t in tt)
        ids = torch.full((B, T), end, dtype=torch.long); att = torch.zeros((B, P + T), dtype=torch.long); att[:, :P] = 1
        for j, t in enumerate(tt):
            ids[j, :len(t)] = torch.tensor(t); att[j, P:P + len(t)] = 1
        ids, att = ids.to(dev), att.to(dev)
        c = copy.deepcopy(cache0); c.reorder_cache(torch.zeros(B, dtype=torch.long, device=dev))
        pos = (torch.arange(P, P + T, device=dev) + model.model.rope_deltas.to(dev).view(-1)[0]).view(1, 1, T).expand(3, B, T)   # mrope text positions
        o = model(input_ids=ids, attention_mask=att, past_key_values=c, use_cache=True, cache_position=torch.arange(P, P + T, device=dev),
                  position_ids=pos, mm_token_type_ids=torch.zeros_like(ids))
        lp = torch.log_softmax(o.logits.float(), -1)
        for j, t in enumerate(tt):
            tv = torch.tensor(t, device=dev)
            res.append(float(l0[tv[0]] + (lp[j, torch.arange(len(t) - 1, device=dev), tv[1:]].sum() if len(t) > 1 else 0.0)))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_dir', required=True); ap.add_argument('--prompts', required=True); ap.add_argument('--cands', required=True)
    ap.add_argument('--mols', default=''); ap.add_argument('--n', type=int, default=0); ap.add_argument('--mode', default='both')
    ap.add_argument('--device', default='cuda'); ap.add_argument('--dtype', default='float16'); ap.add_argument('--bs', type=int, default=64)
    ap.add_argument('--canon_cache', default=''); ap.add_argument('--out', default='')
    ap.add_argument('--deadline', type=float, default=0, help='(11-19 Kaggle) epoch seconds: stop before the next molecule; the out file holds what is done')
    ap.add_argument('--joint', action='store_true', help='(12-02 joint-formula-logp: A +0.0088 / B +0.0032) log P(formula + newline + SMILES | prompt WITHOUT its formula line) instead of log P(SMILES | prompt)')
    a = ap.parse_args()
    import pandas as pd
    from rdkit import Chem, RDLogger; RDLogger.DisableLog('rdApp.*')
    from infer_e2e import build_inputs, chat_text
    dev = torch.device(a.device); dtype = getattr(torch, a.dtype); t0 = time.time()
    tok, model = load(a.model_dir, dev, dtype); pad_id = tok.convert_tokens_to_ids('<|image_pad|>'); end = tok.convert_tokens_to_ids('<|im_end|>')
    print(f'model loaded ({time.time() - t0:.0f}s) on {dev} {a.dtype}', flush=True)
    P = json.load(open(a.prompts)); U = dict(pd.read_csv(a.cands, dtype=str, keep_default_na=False).values)
    mols = [m for m in (a.mols.split(',') if a.mols else P) if m in U]
    CC = json.load(open(a.canon_cache)) if a.canon_cache else {}
    out = {}; T = {'canon': 0.0, 'tok': 0.0, 'full': 0.0, 'prefix': 0.0}; n = 0; diff = []
    for i_m, m in enumerate(mols):
        if a.deadline and time.time() > a.deadline:
            print(f'DEADLINE after {i_m}/{len(mols)} molecules', flush=True); break
        ls = [x for x in dict.fromkeys(U[m].split(';')) if x and x != 'C'][:a.n or None]
        t = time.time(); cs = {}
        for x in ls:
            c = CC.get(x)
            if c is None:
                q = Chem.MolFromSmiles(x); c = Chem.MolToSmiles(q) if q is not None else None
            if c: cs[x] = c
        T['canon'] += time.time() - t; t = time.time()
        if a.joint:   # (12-02) the formula-first model's joint likelihood: no formula in the prompt, each candidate's own formula line first
            from rdkit.Chem.rdMolDescriptors import CalcMolFormula
            pj = '\n'.join(l for l in P[m].split('\n') if not l.startswith('Molecular formula:'))
            b = build_inputs(chat_text(pj), tok, 'cpu', dtype); tails = tails_of(tok, [CalcMolFormula(Chem.MolFromSmiles(c)) + '\n' + c for c in cs.values()], end)
        else:
            b = build_inputs(chat_text(P[m]), tok, 'cpu', dtype); tails = tails_of(tok, list(cs.values()), end)
        T['tok'] += time.time() - t; n += len(tails)
        r = {}
        for mode in (('full', 'prefix') if a.mode == 'both' else (a.mode,)):
            if dev.type == 'cuda': torch.cuda.synchronize()
            t = time.time(); r[mode] = (score_full if mode == 'full' else score_prefix)(model, b, tails, pad_id, end, dev, a.bs)
            if dev.type == 'cuda': torch.cuda.synchronize()
            T[mode] += time.time() - t
        if len(r) == 2: diff += [abs(x - y) for x, y in zip(r['full'], r['prefix'])]
        out[m] = dict(zip(cs, (round(x, 4) for x in r[a.mode if a.mode != 'both' else 'prefix'])))
        if (i_m + 1) % 20 == 0:
            print(f'{i_m + 1}/{len(mols)} molecules, {n} candidates | ' + ' | '.join(f'{k} {v:.1f}s' for k, v in T.items() if v), flush=True)
            if a.out: json.dump(out, open(a.out + '.tmp', 'w')); os.replace(a.out + '.tmp', a.out)
    print(f'TOTAL {len(mols)} molecules {n} candidates | ' + ' | '.join(f'{k} {v / max(n, 1) * 1e3:.2f} ms/cand' for k, v in T.items() if v), flush=True)
    if diff:
        import numpy as np; d = np.array(diff); print(f'full vs prefix |d log P|: max {d.max():.4f} mean {d.mean():.4f} | > 0.1: {(d > 0.1).sum()}', flush=True)
    if a.out: json.dump(out, open(a.out + '.tmp', 'w')); os.replace(a.out + '.tmp', a.out)


if __name__ == '__main__':
    main()
