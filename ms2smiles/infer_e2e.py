"""Standalone end-to-end inference: test.parquet -> submission.csv with the spectrum -> SMILES model only.

No ms-swift: the checkpoint is loaded with HF transformers, its vision tower replaced by SpectrumVisual, and the
prompt rebuilt exactly as build_data.py + the casmi_spec template produce it. For each molecule:
  1. up to MAX_SPECTRA spectra (most peaks first), the neutral mass from precursor m/z and adduct
  2. top-3 molecular formulas from formula.py (mass decomposition, fragment explanation, formula prior)
  3. samples per formula (default 80 / 32 / 16, unused shares go to the first formula)
  4. rank distinct structures (InChIKey connectivity block): mass within ±ppm and formula among the top 3 first,
     then mass only, then the rest; by sample frequency within each group; up to 25.
Usage: python infer_e2e.py --model_dir <ckpt> --test test.parquet --prior formula_prior.json --out submission.csv
"""
import argparse, hashlib, collections, json, math, os, re, sys, time, zlib
from collections import Counter
import multiprocessing as mp
from multiprocessing import Pool
from pathlib import Path

import numpy as np, pandas as pd, pyarrow.parquet as pq, torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spec_encoder import SpectrumVisual, spectrum_rows, load_encoder_weights
from spectra import top_peaks
from train_fp import neutral_mass, PROTON
from build_data import SYSTEM, MAX_SPECTRA, spectrum_block, formula_text
from formula import FormulaPredictor, prompt_inputs

SPEC_BLOCK_RE = re.compile(r'<spec>(.*?)</spec>', re.DOTALL)
THINK_RE = re.compile(r'<think>.*?</think>', re.DOTALL)
FORM_RE = re.compile(r'(?:[A-Z][a-z]?\d*)+')
TOP_N = 25
_FP = None
_KP, _KW = {}, 0.0   # (11-17 user "能否通过调参使两边都有效") fused: second prior = Kaggle formula_prior.json (COCONUT + train), weight --fuse_w_kaggle


def answer_smiles(s):
    """The SMILES of one sample: after a thinking block (closed in the sample, or only its end when the prompt opened
    it) and after a formula line (formula-first models write '<formula>\\n<SMILES>' when the prompt has no formula)."""
    t = THINK_RE.sub('', s).split('</think>')[-1].split()
    if len(t) >= 2 and FORM_RE.fullmatch(t[0]):
        from rdkit import Chem
        if Chem.MolFromSmiles(t[0]) is None:    # a formula, not an all-caps SMILES followed by run-on text
            return t[1]
    return t[0] if t else ''


def canonical_prompt(text):
    """The dual-mode models' canonical prompt: they answer the plain prompt with random spellings and this one canonically."""
    assert text.endswith('SMILES of the molecule:')
    return text[:-len('SMILES of the molecule:')] + 'Canonical SMILES of the molecule:'


def chat_text(user, think=False):
    """think: the thinking prefix (frag_think.py models write their peak assignments first), else the empty block.
    E2E_INSTRUMENT (e.g. timsTOF): models trained with instrument lines (add_instr.py) get 'Instrument: X.' before 'Spectra:'"""
    ins = os.environ.get('E2E_INSTRUMENT')
    if ins and '\nSpectra:\n' in user and '\nInstrument:' not in user:
        user = user.replace('\nSpectra:\n', f'\nInstrument: {ins}.\nSpectra:\n', 1)
    return (f'<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n'
            f'<|im_start|>assistant\n<think>\n' + ('' if think else '\n</think>\n\n'))


def ce_text(lst, mean=None):
    """(11-12) prompt text of a collision energy: a list of >1 distinct energies = merged spectrum -> '20,40,60 eV (merged)';
    one energy -> '40 eV'; none -> 'CE unknown'. Identical copies in build_data.py and sim3_rows.py."""
    v = sorted({round(float(x), 1) for x in (lst if lst is not None else []) if x == x})
    if len(v) > 1:
        return ','.join(f'{x:g}' for x in v) + ' eV (merged)'
    if v:
        return f'{v[0]:g} eV'
    return f'{mean:g} eV' if mean is not None and mean == mean else 'CE unknown'


def _ce_txt(meta, r, ce):
    # --ce_list (models trained on ce_text prompts, mix4 on): merged lists written out; otherwise the list mean as before
    return meta.ce_txt.values[r] if 'ce_txt' in meta else (f"{ce:g} eV" if ce == ce else "CE unknown")


SQRT_INT = False   # (11-15) --sqrt_int: prompt intensities sqrt(I), 3 decimals (12-layer DreaMS rows: peak_trial_sqrt.py); default off = all earlier models


def _block(peaks, r, prec):
    blk = spectrum_block(peaks, r, prec)
    if blk is None or not SQRT_INT:
        return blk
    d = json.loads(blk); d['pk'] = [[x, round(math.sqrt(y), 3)] for x, y in d['pk']]
    return json.dumps(d, separators=(',', ':'))


def molecule_prompts(meta, peaks, rows, floor=0.01):
    """Base prompt lines (without formula) for one molecule."""
    ip, mz, it = peaks
    n_strong = [int((it[ip[r]:ip[r + 1]] >= floor).sum()) for r in rows]
    chosen = [r for _, r in sorted(zip(n_strong, rows), key=lambda x: -x[0])][:MAX_SPECTRA]
    _sel = os.environ.get('E2E_SPEC_SELECT', '')   # '' = strongest first (all submissions up to 12-07); 'pol' = + both polarities; 'cover' = + each adduct
    if _sel in ('int', 'polint') and len(rows) > MAX_SPECTRA:   # (12-07 offline test) order by base_peak_intensity (null -> strong-peak order after the rest)
        bpi = [float(meta.base_peak_intensity.values[r]) if 'base_peak_intensity' in meta and meta.base_peak_intensity.values[r] == meta.base_peak_intensity.values[r] else -1.0 for r in rows]
        order = [r for _, _, r in sorted(zip(bpi, n_strong, rows), key=lambda x: (-x[0], -x[1]))]
        if _sel == 'int': chosen = order[:MAX_SPECTRA]
        else:
            chosen = []; seen = set()
            for r in order:
                if meta.positive.values[r] not in seen: chosen.append(r); seen.add(meta.positive.values[r])
            chosen += [r for r in order if r not in chosen][:MAX_SPECTRA - len(chosen)]
    if _sel in ('pol', 'cover') and len(rows) > MAX_SPECTRA:
        # (12-07 user "做") coverage first: the strongest spectrum of each polarity, then of each further adduct, then the rest by
        # strong-peak count (training draws 4 random spectra, so this is no further from training than strongest-first)
        order = [r for _, r in sorted(zip(n_strong, rows), key=lambda x: -x[0])]; chosen = []
        for key in ((lambda r: meta.positive.values[r]),) + (((lambda r: meta.adduct.values[r]),) if _sel == 'cover' else ()):
            seen = {key(r) for r in chosen}
            for r in order:
                if len(chosen) < MAX_SPECTRA and key(r) not in seen: chosen.append(r); seen.add(key(r))
        chosen += [r for r in order if r not in chosen][:MAX_SPECTRA - len(chosen)]
    if os.environ.get('E2E_VIEW2') == '1':   # (12-10 user "继续探索其它方法") second view: the same selection over the spectra view 1 left out (None: no spectra left)
        rest = [r for r in rows if r not in set(chosen)]
        if not rest: return None
        os.environ['E2E_VIEW2'] = '0'
        try: return molecule_prompts(meta, peaks, rest, floor)
        finally: os.environ['E2E_VIEW2'] = '1'
    chosen = sorted(chosen, key=lambda r: (meta.adduct.values[r], meta.ce.values[r]))
    parts = []
    for r in chosen:
        blk = _block(peaks, r, meta.precursor_mz.values[r])
        if blk is None:
            continue
        ce = meta.ce.values[r]
        parts.append(f'{meta.adduct.values[r]} {_ce_txt(meta, r, ce)}: <spec>{blk}</spec>')
    nm = float(np.nanmedian(meta.nmass.values[chosen]))
    pol = 'positive' if meta.positive.values[chosen].mean() >= 0.5 else 'negative'
    return f'Neutral monoisotopic mass: {nm:.4f} Da ({pol} mode).', parts, nm


def spectrum_subsets(meta, peaks, rows, k, floor=0.01):
    """Spectrum lines of up to k disjoint subsets of at most MAX_SPECTRA spectra (strongest first, dealt round-robin),
    so that molecules with more than MAX_SPECTRA spectra use them all across prompts; one subset otherwise."""
    ip, mz, it = peaks
    n_strong = [int((it[ip[r]:ip[r + 1]] >= floor).sum()) for r in rows]
    ordered = [r for _, r in sorted(zip(n_strong, rows), key=lambda x: -x[0])]
    n_sub = max(1, min(k, -(-len(ordered) // MAX_SPECTRA)))
    out = []
    for j in range(n_sub):
        parts = []
        for r in sorted(ordered[j::n_sub][:MAX_SPECTRA], key=lambda r: (meta.adduct.values[r], meta.ce.values[r])):
            blk = _block(peaks, r, meta.precursor_mz.values[r])
            if blk is not None:
                ce = meta.ce.values[r]
                parts.append(f'{meta.adduct.values[r]} {_ce_txt(meta, r, ce)}: <spec>{blk}</spec>')
        if parts:
            out.append(parts)
    return out


def split_shares(shares, n):
    """Each count split as evenly as possible over n prompts -> list over prompts of share lists."""
    return [[s // n + (1 if j < s % n else 0) for s in shares] for j in range(n)]


def top_formulas(base_prompt):
    m, pos, mz, it = prompt_inputs(base_prompt)
    return [f for f, _ in _FP.rank(m, mz, it, pos)[:int(os.environ.get('E2E_FORMS_K', '3'))]]   # (11-17) E2E_FORMS_K: debug dumps only


def scored_formulas(base_prompt):
    """(11-17, --formula_fuse) every formula.py candidate as (formula, explained fraction, ln(1 + prior count), ln(1 + Kaggle prior count)),
    ordered by the fused score without votes."""
    m, pos, mz, it = prompt_inputs(base_prompt)
    return sorted([(f, e, p, float(math.log1p(_KP.get(f, 0)))) for f, e, p, *_ in _FP.candidates(m, mz, it, pos)],
                  key=lambda x: -(x[1] + _FP.w_prior * x[2] + _KW * x[3]))


_FORM_LINE = re.compile(r'^(?:[A-Z][a-z]?\d*)+$')


def written_formula(sample, nm, ppm=10.0):
    """(11-17 user "改成只看分子式") the formula a formula-first answer writes on its first line, if its mass is within ±ppm of nm; else None."""
    lines = [x.strip() for x in str(sample).strip().split('\n') if x.strip()]
    if len(lines) < 2 or not _FORM_LINE.match(lines[0]):
        return None
    from formula import parse_formula
    from features import ELEM_MASS
    c = parse_formula(lines[0])
    if not c or any(e not in ELEM_MASS for e in c):
        return None
    return lines[0] if abs(sum(ELEM_MASS[e] * n for e, n in c.items()) - nm) / nm * 1e6 <= ppm else None



def _adduct_formula_ok(f, ads):
    """(11-20 user "如果没有副作用，就加上") adduct-implied element constraints on a prompt formula, as pcf_post.adduct_req: any of
    [M-H2O+H]+ / [M-H2O-H]- / [M-2H2O+H]+ -> O >= 1; [M-H]- -> at least one of O / N / S."""
    def n(e):
        m = re.search(e + r'(\d*)(?![a-z])', str(f)); return 0 if not m else int(m.group(1) or 1)
    if ads & {'[M-H2O+H]+', '[M-H2O-H]-', '[M-2H2O+H]+'} and n('O') < 1: return False
    if '[M-H]-' in ads and not (n('O') or n('N') or n('S')): return False
    return True


def vote_counts(samples, nm, ppm=10.0, written=False):
    """(11-17, --formula_fuse / --formula_source model) formula -> count over the right-mass (±ppm) samples of a no-formula prompt
    (vote_formula keeps only the top). written (--vote_written): a sample's own right-mass formula line counts first, its SMILES only without one."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdMolDescriptors
    RDLogger.DisableLog('rdApp.*')
    c = Counter()
    for s in samples:
        w = written_formula(s, nm, ppm) if written else None
        if w:
            c[w] += 1
            continue
        s = answer_smiles(s)
        m = Chem.MolFromSmiles(s) if s else None
        if m is None:
            continue
        try:
            if abs(Descriptors.ExactMolWt(m) - nm) / nm * 1e6 <= ppm:
                c[rdMolDescriptors.CalcMolFormula(m)] += 1
        except Exception:
            continue
    return dict(c)


def _formula_rules_ok(c):
    """formula.py enumerate_formulas' filters (elements / maxima, C > 0, integer RDBE >= 0, element ratios, SENIOR) for one formula."""
    from formula import MAX, VALENCE, HEAVY
    c = {e: c.get(e, 0) for e in set(c) | set(HEAVY) | {'H'}}
    if set(c) - set(HEAVY) - {'H'} or c['C'] == 0 or any(c[e] > MAX[e] for e in HEAVY):
        return False
    x = c['F'] + c['Cl'] + c['Br'] + c['I']
    r2 = 2 * c['C'] + 2 + c['N'] + c['P'] - c['H'] - x
    if r2 < 0 or r2 % 2 or not (0.2 <= c['H'] / c['C'] <= 3.1) or c['N'] / c['C'] > 1.3 or c['O'] / c['C'] > 1.2 \
            or c['P'] / c['C'] > 0.3 or c['S'] / c['C'] > 0.8 or x / c['C'] > 1.0:
        return False
    n = sum(c.values()); val = sum(VALENCE[e] * k for e, k in c.items())
    return not (val % 2 or val < 2 * (n - 1))


_XV = {}   # (11-23) {path: {molecule_id: [samples]}}, one entry per extra-votes file


def _extra_votes(args, path=None, w=None):
    """(11-21) {molecule_id: [samples]} from --extra_votes (or `path`, 11-23 --extra_votes2), cached per file; {} without the option or the file"""
    path = path or args.extra_votes; w = args.extra_vote_w if w is None else w
    if path not in _XV:
        _XV[path] = {}
        if path and os.path.exists(path):
            for l in open(path):
                try:
                    d = json.loads(l); _XV[path].setdefault(str(d['m']), []).extend(d['samples'])
                except Exception:
                    pass
            print(f'extra votes: {len(_XV[path])} molecules from {path} (weight {w})', flush=True)
    return _XV[path]


def fuse_formulas(scored, votes, base_prompt, w, k, lp_fn=None, lp_w=0.0):
    """(11-17 user "模型为主，formula为辅或只负责检查过滤") formula.py's candidates UNION the model's vote formulas that pass formula.py's
    rules; score = explained fraction + w_prior ln(1 + prior) + _KW ln(1 + Kaggle prior) + w * vote share; top k. Offline on v4ab (12-layer v7, vote 32): the truth
    is first 0.952 at w 0.5 vs 0.941 for vote-top-1-then-formula.py (formula_fusion_eval.py)."""
    from formula import _explained, formula_string, parse_formula
    norm = lambda f: formula_string(parse_formula(f))
    C = {norm(f): (e, p, kp) for f, e, p, kp in scored}
    tot = sum(votes.values()) or 1
    share = Counter()
    for f, n in votes.items():
        share[norm(f)] += n / tot
    m, pos, mz, it = prompt_inputs(base_prompt)
    # Opt in to structure-derived formulas omitted by formula.py's heuristic caps.
    # Default off: the broad audit found no relevance to the Enveda TIMS test domain.
    rescue_vote_formulas = os.environ.get('E2E_FORMULA_VOTE_RESCUE', '').strip().lower() in {'1', 'true', 'yes', 'on'}
    for f in (share if rescue_vote_formulas else ()):
        if f not in C:
            c = parse_formula(f)
            # Vote formulas come from RDKit-valid SMILES that already passed the exact-mass vote filter.
            # Keep the supported-element check, but do not apply the enumerator's heuristic caps (e.g. Br <= 2,
            # O/C <= 1.2) to a structure-derived formula; those caps can reject real, mass-verified formulas.
            if c and c.get('C', 0) > 0 and set(c) <= set(formula_elements()):
                e = _explained(f, mz, it, pos)
                C[f] = (0.0 if e != e else e, float(math.log1p(_FP.prior.get(f, 0))), float(math.log1p(_KP.get(f, 0))))
    zl = {}
    if lp_fn is not None and lp_w and len(C) > 1:   # optional experimental + lp_w * z(log P of the bare formula response line)
        try:
            _fs = list(C); _v = np.array(lp_fn(_fs), float); zl = dict(zip(_fs, (_v - _v.mean()) / (_v.std() + 1e-9)))
        except Exception as _e: print('formula log P failed (term skipped):', repr(_e)[:160], flush=True); zl = {}
    return sorted(C, key=lambda f: -(C[f][0] + _FP.w_prior * C[f][1] + _KW * C[f][2] + w * share.get(f, 0.0) + lp_w * zl.get(f, 0.0)))[:k]


def formula_elements():
    from formula import HEAVY
    return HEAVY + ['H']


def build_inputs(text, tok, device, dtype):
    spectra = []

    def _replace(match):
        rows = spectrum_rows(match.group(1).strip())
        if rows is None:
            return ''
        spectra.append(rows)
        return '<|vision_start|>' + '<|image_pad|>' * rows.shape[0] + '<|vision_end|>'

    text = SPEC_BLOCK_RE.sub(_replace, text)
    enc = tok(text, return_tensors='pt', add_special_tokens=False)
    out = {'input_ids': enc['input_ids'].to(device), 'attention_mask': enc['attention_mask'].to(device)}
    if spectra:
        out['pixel_values'] = torch.cat(spectra).to(device=device, dtype=dtype)
        out['image_grid_thw'] = torch.tensor([[1, 1, s.shape[0]] for s in spectra], dtype=torch.long, device=device)
    return out


_FZ = {}


def fz_bits(code, bits_path):
    """FPNet candidate fingerprint (v3 casmi.chem.raw_fingerprint restricted to fp_bits), loaded once per process."""
    if 'chem' not in _FZ:
        sys.path.insert(0, code)
        from casmi import chem
        _FZ['chem'], _FZ['bits'] = chem, np.load(bits_path)
    return lambda smi: (lambda r: None if r is None else r[_FZ['bits']].astype(np.float32))(_FZ['chem'].raw_fingerprint(smi))


def rank_samples(samples, nm, formulas, ppm=10.0, p_fp=None, w_fp=10.0, with_scores=False, z_fz=None, w_fz=3.0,
                 fz_code=None, fz_bits_path=None, dump=False, prefilter=False, adducts=()):
    """Top TOP_N distinct structures: mass (±ppm) and predicted-formula matches first, then mass-only matches, then
    the rest; within a tier by 10 * sample share + w_fp * cosine(F2 predicted fingerprint, Morgan bits) when p_fp is
    given (rerank.py fp10+filter: fold-0 MRR@25 0.114 -> 0.167 at 128 samples), else by count; with FPNet logits z_fz
    also + w_fz * z(f . z_fz), z-scored over the distinct structures (eval_fpnet_rerank.py: real class-3-like fold-0
    molecules 0.113 -> 0.164, ordinary 0.187 -> 0.197). with_scores: also [(sample share, F2 cosine, tier)] per listed
    structure (the fusion merge uses them).
    prefilter (11-14, user "能用简单的规则删除…减少其他排序方式的干扰…降低后续排序的计算量"): before any fingerprint / FPNet scoring,
    drop structures whose neutral mass is off by > ppm (tier 2) or that cannot form an observed water-loss adduct ([M-H2O+H]+ / [M-H2O-H]-
    need >= 1 O, [M-2H2O+H]+ >= 2 O); shares keep the full denominator. eval v3 (adduct_rules_eval.py): 0 of 462 sampled truths removed,
    59.8% of the distinct candidates removed, MRR unchanged. If nothing survives, the call is repeated without the filter."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors
    RDLogger.DisableLog('rdApp.*')
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fz_fp = fz_bits(fz_code, fz_bits_path) if z_fz is not None else None
    count, info, n_valid, fz = Counter(), {}, 0, {}
    need_o = (1 if adducts and ({'[M-H2O+H]+', '[M-H2O-H]-'} & set(adducts)) else 0) if not (adducts and '[M-2H2O+H]+' in adducts) else 2
    dropped = set()
    for s in samples:
        s = answer_smiles(s)
        m = Chem.MolFromSmiles(s) if s else None
        if m is None:
            continue
        try:  # a few parsed SMILES still fail InChI kekulization; an exception here would kill the whole shard
            ik = Chem.MolToInchiKey(m)[:14]
            if ik in dropped:
                n_valid += 1; continue
            if ik not in info:
                mass_ok = abs(Descriptors.ExactMolWt(m) - nm) / nm * 1e6 <= ppm
                if prefilter and (not mass_ok or (need_o and sum(a.GetAtomicNum() == 8 for a in m.GetAtoms()) < need_o)):
                    dropped.add(ik); n_valid += 1; continue
                cos = 0.0
                if p_fp is not None:
                    fp = gen.GetFingerprintAsNumPy(m).astype(np.float32)
                    cos = float(fp @ p_fp / (np.linalg.norm(p_fp) * np.sqrt(fp.sum()) + 1e-9))
                info[ik] = (Chem.MolToSmiles(m), 0 if mass_ok and rdMolDescriptors.CalcMolFormula(m) in formulas else
                            1 if mass_ok else 2, cos)
                if fz_fp is not None:
                    b = fz_fp(info[ik][0])
                    fz[ik] = float(b @ z_fz) if b is not None else None
        except Exception:
            continue
        count[ik] += 1
        n_valid += 1
    if prefilter and not count and dropped:   # nothing passes: rank as before
        return rank_samples(samples, nm, formulas, ppm, p_fp, w_fp, with_scores, z_fz, w_fz, fz_code, fz_bits_path, dump, False, ())
    score = {k: 10.0 * count[k] / max(n_valid, 1) + w_fp * info[k][2] for k in count}
    if fz:
        v = np.array([x for x in fz.values() if x is not None])
        if len(v) > 1:  # unparsable for FPNet: the molecule's mean (z 0)
            for k in count:
                score[k] += w_fz * ((fz[k] if fz.get(k) is not None else v.mean()) - v.mean()) / (v.std() + 1e-9)
    order = sorted(count, key=lambda k: (info[k][1], -score[k]))[:TOP_N]
    if with_scores:
        res = ([info[k][0] for k in order], order,
               [(round(count[k] / max(n_valid, 1), 4), round(info[k][2], 4), info[k][1]) for k in order])
        # dump: every distinct structure before the cut, [[inchikey14, smiles, tier, score]], for db_rerank.py
        return res + ([[k, info[k][0], info[k][1], round(float(score[k]), 4)] for k in count],) if dump else res
    return [info[k][0] for k in order], order


def merge_spectra(pairs, mz_tol=0.005):
    """v3 casmi.spectra.merge_spectra (that module needs numba): base-peak-normalised spectra merged, the larger
    intensity kept among peaks closer than mz_tol."""
    mzs, its = [], []
    for mz, it in pairs:
        mz = np.asarray(mz, np.float64); it = np.asarray(it, np.float64)
        if len(mz) == 0 or it.max() <= 0:
            continue
        mzs.append(mz); its.append(it / it.max())
    if not mzs:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    mz = np.concatenate(mzs); it = np.concatenate(its)
    o = np.argsort(mz); mz, it = mz[o], it[o]
    keep = np.ones(len(mz), bool)
    last = 0
    for j in range(1, len(mz)):
        if mz[j] - mz[last] < mz_tol:
            if it[j] >= it[last]:
                keep[last] = False; last = j
            else:
                keep[j] = False
        else:
            last = j
    return mz[keep].astype(np.float32), it[keep].astype(np.float32)


_NM_LIST = os.environ.get('FPNET_NMERGED') == 'list'   # (11-16) n_merged = CE-list length as in FPNet training (build_spec_cache ce_n); default off = 1 as before


def _ce_n(meta, r):
    if 'collision_energy_ev' not in meta: return 1
    v = meta.collision_energy_ev.values[r]
    return len(v) if v is not None and hasattr(v, '__len__') else 1


def fpnet_logits(paths, code, table, meta, rows_of, mol_ids, max_spectra=16):
    """FPNet logits per molecule as the v3 engine: mean over models of 0.5 * (mean per-spectrum logits + mean
    per-polarity merged-spectrum logits)."""
    sys.path.insert(0, code)
    from casmi import fpnet, chem
    good = []
    for p in paths:  # a checkpoint in another format is skipped, not fatal
        try:
            fpnet.load_model(p, 'cpu'); good.append(p)
        except Exception as e:
            print(f'FPNet checkpoint skipped: {p} ({e!r})', flush=True)
    bank = fpnet.ModelBank(good, 'cuda')
    mzs, its = table['ms2_mzs'], table['ms2_normalized_intensities']
    out = {}
    for m in mol_ids:
        spec = []
        for r in list(rows_of[m])[:max_spectra]:
            ce = meta.ce.values[r]
            spec.append(dict(mz=np.asarray(mzs[int(r)].as_py(), np.float64), it=np.asarray(its[int(r)].as_py(), np.float64),
                             prec=float(meta.precursor_mz.values[r]), adduct=meta.adduct.values[r], ce=ce,
                             mode=1 if meta.positive.values[r] else -1, cen=_ce_n(meta, r)))
        items_s, items_m = [], []
        for s in spec:
            pmz, pit = fpnet.prep_peaks(s['mz'], s['it'], s['prec'])
            ok = s['ce'] == s['ce']
            items_s.append(dict(mz=pmz, it=pit, prec=s['prec'], adduct_ix=chem.adduct_index(s['adduct']),
                                ce=float(s['ce']) if ok else 0.0, ce_known=float(ok), n_merged=(min(max(1, s['cen']), 8) if _NM_LIST else 1), mode=float(s['mode'])))
        for md in (1, -1):
            grp = [s for s in spec if s['mode'] == md]
            if not grp:
                continue
            mm, ii = merge_spectra([(s['mz'], s['it']) for s in grp])
            prec = float(np.median([s['prec'] for s in grp]))
            pmz, pit = fpnet.prep_peaks(mm, ii, prec)
            ces = [s['ce'] for s in grp if s['ce'] == s['ce']]
            ads = [s['adduct'] for s in grp]
            items_m.append(dict(mz=pmz, it=pit, prec=prec, adduct_ix=chem.adduct_index(max(set(ads), key=ads.count)),
                                ce=float(np.mean(ces)) if ces else 0.0, ce_known=float(bool(ces)),
                                n_merged=min(sum(max(1, g['cen']) for g in grp) if _NM_LIST else len(grp), 8), mode=float(md)))
        if items_s:
            out[m] = 0.5 * (bank.logits(items_s).mean(0) + bank.logits(items_m).mean(0))
    del bank
    torch.cuda.empty_cache()
    return out


def vote_formula(samples, nm, ppm=10.0):
    """Most frequent formula among the right-mass (±ppm) samples of a no-formula prompt, None if there are none
    (real class-3-like fold-0 molecules: top-1 82% vs formula.py 67%; ordinary fold 0: 88% vs 77%)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdMolDescriptors
    RDLogger.DisableLog('rdApp.*')
    c = Counter()
    for s in samples:
        s = answer_smiles(s)
        m = Chem.MolFromSmiles(s) if s else None
        if m is None:
            continue
        try:
            if abs(Descriptors.ExactMolWt(m) - nm) / nm * 1e6 <= ppm:
                c[rdMolDescriptors.CalcMolFormula(m)] += 1
        except Exception:
            continue
    return c.most_common(1)[0][0] if c else None


def main():
    global _FP, _KP, _KW
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_dir', required=True)
    ap.add_argument('--test', required=True)
    ap.add_argument('--prior', required=True, help='formula count JSON (formula.py load_prior; or pubchem_formula_count.json, pc_formula_count.py)')
    ap.add_argument('--w_prior', type=float, default=0.1,
                    help='(11-17) weight of ln(1 + prior count) in formula.py scores (out-of-library eval, formula_prior_eval.py: PubChem counts at 0.03)')
    ap.add_argument('--out', default='submission.csv')
    ap.add_argument('--split', default='80,32,16', help='samples for formula ranks 1,2,3')
    ap.add_argument('--spec_subsets', type=int, default=1,
                    help='molecules with more than MAX_SPECTRA spectra: up to this many prompts with disjoint spectrum '
                         'subsets, the samples split over them (1: the MAX_SPECTRA spectra with most peaks)')
    ap.add_argument('--vote', type=int, default=0,
                    help='two-stage formula: this many no-formula samples vote the first formula (the rest follow '
                         "formula.py's order); they are only used for the vote (fold 0 MRR@25 with 32: 0.166 -> 0.187, "
                         'real class-3-like molecules 0.087 -> 0.113)')
    ap.add_argument('--formula_fuse', type=float, default=0.0,
                    help='(11-17) > 0: prompt formulas = top --n_formulas of formula.py candidates UNION vote formulas, scored explained + '
                         '0.1 ln(1 + prior) + this weight x vote share (needs --vote; fuse_formulas); 0 = vote top 1 then formula.py (default)')
    ap.add_argument('--formula_source', default='fused', choices=['fused', 'model', 'mix'],   # (11-17 user "用这个公式更新分子式决定流程")
                    help='(11-17 user "只看模型能力，排除ln先验") model: prompt formulas = the top 3 vote formulas passing formula.py rules, no formula.py '
                         'candidates or prior; no vote formula -> prompts without a formula (needs --vote). mix = vote top 1 then formula.py (the flow before 11-17). '
                         'fused (default): formula.py candidates UNION vote formulas (rules), score = explained + 0.01 ln(1 + PubChem count) + 0.05 ln(1 + Kaggle '
                         'prior count) + 1.0 vote share, top --n_formulas (formula_dual_validate.py)')
    ap.add_argument('--fuse_prior', default='',
                    help='(11-17) PubChem formula counts for --formula_source fused (pc_formula_count.py); default: pubchem_formula_count.json next to '
                         '--prior, else under /kaggle/input, else the local casmi copy')
    ap.add_argument('--fuse_w_prior', type=float, default=0.01, help='(11-17) ln(1 + PubChem count) weight for --formula_source fused')
    ap.add_argument('--fuse_w_kaggle', type=float, default=0.05,
                    help='(11-17 user "能否通过调参使两边都有效") ln(1 + --prior count) weight (Kaggle formula_prior.json: COCONUT + train) for '
                         '--formula_source fused; 0 = PubChem only. formula_dual_validate.py (7 vote dumps, class-3 simulated): PubChem 0.01 + '
                         'Kaggle 0.05 weighted @1/@3 0.903/0.929 vs PubChem 0.03 only 0.893/0.920 vs mix 0.889/0.916 (COCONUT back to the mix level)')
    ap.add_argument('--extra_votes', default=None, help='(11-21 user "12层也采32条，但每条按0.7的权重算，统一决定3个候选分子式") jsonl {m, samples} of ANOTHER '
                    'model\'s no-formula vote samples (E2E_VOTE_DUMP of its run); with --formula_source fused their vote counts x --extra_vote_w are added')
    ap.add_argument('--extra_vote_w', type=float, default=0.7)
    ap.add_argument('--extra_votes2', default=None, help='(11-23 user "mix5 投票权重应该和mix4一样用1") a second extra-votes jsonl with its own weight --extra_vote_w2')
    ap.add_argument('--extra_vote_w2', type=float, default=1.0)
    ap.add_argument('--dump_plan', default=None, help='(12-04 dreams24 main + mix4 top-up) jsonl {m, fl, shares}: the prompt formulas and samples per formula '
                    'this run actually used (after vote / fusion / adaptive vote)')
    ap.add_argument('--plan_from', default=None, help='(12-04) jsonl of another run\'s --dump_plan: sample exactly its formulas, round(shares x --plan_scale) '
                    'each (no own formula decision; run without --vote); molecules missing from the plan are skipped (C)')
    ap.add_argument('--plan_scale', type=float, default=0.5)
    ap.add_argument('--extra_votes_w', action='append', default=[], metavar='PATH=W',
                    help='(12-04 user "改": any number of extra-votes files) repeatable PATH=WEIGHT, each file its own weight; '
                         'added after --extra_votes / --extra_votes2 (unchanged)')
    ap.add_argument('--vote_written', action='store_true',
                    help='(11-17) votes read the written formula line first (mass ±10 ppm), the SMILES formula only when there is none')
    ap.add_argument('--adaptive_vote', type=float, default=0.5, help='(11-20 adaptive_formula_eval.py) vote-32 share of prompt formula 1 >= this -> '
                    'sample formula 1 only (its --split share), formulas 2/3 not sampled (still in --debug_out); 0 = off. far60 / npex A+B at 0.5: '
                    '0 truths lost, +0.002 / +0.007, sampling -32 / -35 %%')
    ap.add_argument('--no_adduct_rule', action='store_true', help='(11-20) do not drop prompt formulas that violate the adduct element constraints')
    ap.add_argument('--vote_pool', action='store_true', help='(11-26 user "做1-3" -> "1,2") the vote-32 no-formula samples also enter the '
                    'candidate ranking (rank_samples) with the formula-prompt samples; A+B 800 offline: 4 truths recovered (class 3), ~8 new structures / molecule')
    ap.add_argument('--low_vote_tau', type=float, default=0.0, help='(11-26) > 0: when the top vote formula share (of the mass-matching votes; no '
                    'votes = 0) is below this, keep --low_vote_k fused formulas sampled with --low_vote_split (A+B offline: tau 0.3 -> 38 molecules, 4 truth '
                    'formulas at rank 4-5)')
    ap.add_argument('--low_vote_k', type=int, default=5)
    ap.add_argument('--low_vote_split', default='128,48,32,24,24', help='(11-26) samples per formula rank for the widened molecules (same total as 160,64,32)')
    ap.add_argument('--n_formulas', type=int, default=3, help='(11-17) prompt formulas with --formula_fuse (give --split as many shares)')
    ap.add_argument('--dual', action='store_true',
                    help='dual-mode models (canon_mix.py rows): each formula share is sampled half under the plain prompt, half '
                         'under the canonical one (fold 0: v7fp32 0.1925 vs 0.1453 plain only); the log-likelihoods and the '
                         'formula vote stay on the plain prompt')
    ap.add_argument('--temperature', type=float, default=0.8)
    ap.add_argument('--seed', type=int, default=-1, help='>= 0: reproducible sampling, seed = this * 100003 + crc32(prompt text) per request (vLLM gives the n children seed+i: seeds must be far apart) (user 11-12: remove run-to-run e2e noise)')
    ap.add_argument('--engine_seed', type=int, default=0, help='vllm engine (global) seed; vLLM default 0')
    ap.add_argument('--max_new', type=int, default=160)
    ap.add_argument('--dtype', default='auto', help='auto: bfloat16 if supported, else float32')
    ap.add_argument('--workers', type=int, default=max(1, min(8, os.cpu_count() or 1)))
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--debug_out', default=None)
    ap.add_argument('--shard', default='0/1', help='k/N: process every N-th molecule starting at k (no padding)')
    ap.add_argument('--deadline', type=float, default=0,
                    help='unix time: stop sampling after it and write the molecules done so far (rest: placeholder)')
    ap.add_argument('--engine', default='hf', choices=['hf', 'vllm'],
                    help='vllm: casmi_vllm port, ~2.4x faster on a T4 (one molecule per call, in-process engine)')
    ap.add_argument('--attention_backend', default='TRITON_ATTN', help='vllm only; FlashInfer does not build on sm75')
    ap.add_argument('--gpu_mem', type=float, default=0.85, help='vllm gpu_memory_utilization')
    ap.add_argument('--skip_mm_profiling', action='store_true', help='(11-23) vLLM: skip the max-size spectrum-encoder profiling run (381 of 462 s engine start on T4); lower --gpu_mem a little')
    ap.add_argument('--vote_formula_only', action='store_true', help='(11-23) vLLM: vote samples stop at the first newline (formula-first answers: only the formula line is generated)')
    ap.add_argument('--enforce_eager', action='store_true', help='vllm: no torch.compile / CUDA graphs (quick tests)')
    ap.add_argument('--rank_timeout', type=float, default=60, help='seconds per molecule for RDKit ranking')
    ap.add_argument('--fp_npz', default=None, help='F2 fingerprint predictions (fp_predict.py) for the reranking')
    ap.add_argument('--w_fp', type=float, default=10.0)
    ap.add_argument('--fpnet', default=None, help='comma-separated FPNet checkpoints (v3 casmi.fpnet) for the reranking')
    ap.add_argument('--fpnet_code', default=None, help='directory holding the v3 casmi package')
    ap.add_argument('--fpnet_bits', default=None, help='fp_bits.npy: the raw-fingerprint bits FPNet predicts')
    ap.add_argument('--w_fpnet', type=float, default=3.0)
    ap.add_argument('--union_csv', default=None,
                    help='vllm only: after sampling, wait for this public submission file and score every candidate of '
                         'its lists and ours with the model log-likelihood (-> <out>.lp.json, for the fusion merge)')
    ap.add_argument('--union_top', type=int, default=25, help='score this many public candidates per molecule (union ranker features: all sources)')
    ap.add_argument('--union_deadline', type=float, default=0, help='unix time: stop waiting / scoring for --union_csv')
    ap.add_argument('--union_ours', default=None, help='(11-15 fusion combo) csv molecule_id,smiles: the e2e lists scored with --union_csv '
                    'instead of this run\'s own (with --score_only: the pooled mix3 + mix4 lists)')
    ap.add_argument('--dump_all', default=None, help='jsonl: every distinct structure per molecule before the cut to 25 (db_rerank.py)')
    ap.add_argument('--ll_dump', default=None, help='jsonl (vllm): the top --ll_top distinct structures per molecule with '
                    'log P(SMILES | plain prompt), for offline reranking tests (user 11-12: rank without sampling noise)')
    ap.add_argument('--ll_top', type=int, default=60)
    ap.add_argument('--max_peaks', type=int, default=32, help='(11-15) peaks per prompt spectrum (build_data.MAX_PEAKS); 64 for the 12-layer DreaMS model')
    ap.add_argument('--floor', type=float, default=0.01, help='(11-15) prompt intensity floor (build_data.FLOOR); 0.001 for the 12-layer DreaMS model')
    ap.add_argument('--sqrt_int', action='store_true', help='(11-15) sqrt prompt intensities (12-layer DreaMS rows)')
    ap.add_argument('--prefilter', action='store_true', help='(11-14) drop tier-2 (mass off) and water-loss-impossible structures before scoring (rank_samples)')
    ap.add_argument('--formula_timeout', type=float, default=300,
                    help='seconds to wait for the formula workers once the model is loaded, then the rest in-process')
    ap.add_argument('--score_only', action='store_true', help='(11-13) skip sampling: build each molecule\'s top-formula prompt (with --vote if given) and only score the --union_csv candidates (vllm) -> <out>.lp.json')
    ap.add_argument('--prefix_cache', action='store_true', help='(11-18 user "测") vLLM prefix caching (default off as before)')
    ap.add_argument('--prompts_from', default='', help='(11-29 fusion sched2) json {molecule: prompt} of ANOTHER model (e.g. the main run): take its prompt formula, rebuild the prompt with THIS run\'s spectrum format (--max_peaks / --floor / --sqrt_int), write --dump_prompts and exit before loading any model (CPU only, seconds)')
    ap.add_argument('--dump_prompts', default='', help='(11-18 tt_mol_curve in-process scoring) json {molecule: score prompt} (the prompt_of used by union scoring)')
    ap.add_argument('--lora_dir', default='', help='(11-18 vLLM LoRA mount test) PEFT adapter dir served by vLLM on top of --model_dir (vllm engine only)')
    ap.add_argument('--ce_list', action='store_true', help='(11-12) merged collision energies as lists "20,40,60 eV (merged)" -- only for models trained so (mix4 on)')
    args = ap.parse_args()
    global SQRT_INT
    import build_data as _bd; _bd.MAX_PEAKS, _bd.FLOOR = args.max_peaks, args.floor; SQRT_INT = args.sqrt_int
    if (args.max_peaks, args.floor, args.sqrt_int) != (32, 0.01, False): print('prompt peaks:', args.max_peaks, 'floor', args.floor, 'sqrt', args.sqrt_int, flush=True)
    t0 = time.time()
    split = [int(x) for x in args.split.split(',')]
    _PLAN = None
    if args.plan_from:   # (12-04) top-up run on another model's formulas
        _PLAN = {}
        for _l in open(args.plan_from):
            _d = json.loads(_l); _PLAN[str(_d['m'])] = (_d['fl'], _d['shares'])
        print(f'plan_from: {len(_PLAN)} molecules from {args.plan_from}, scale {args.plan_scale}', flush=True)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    if args.dtype == 'auto':
        dtype = torch.bfloat16 if dev == 'cuda' and torch.cuda.is_bf16_supported() else torch.float32
    else:
        dtype = getattr(torch, args.dtype)

    # test spectra, preprocessed exactly as for training
    t = pq.read_table(args.test)
    meta = t.drop(['ms2_mzs', 'ms2_normalized_intensities']).to_pandas()
    meta['ce'] = meta.collision_energy_ev.map(lambda a: float(np.mean(a)) if a is not None and len(a) else np.nan)
    if args.ce_list:
        meta['ce_txt'] = [ce_text(a, c) for a, c in zip(meta.collision_energy_ev, meta.ce)]; print('ce_list: merged spectra', int(sum(x.endswith('(merged)') for x in meta.ce_txt)), 'of', len(meta), flush=True)
    meta['adduct'] = meta.adduct.fillna('unknown')
    meta['positive'] = meta.ionization_mode.eq('positive')
    nm = neutral_mass(meta.precursor_mz.values, meta.adduct.values)
    fallback = meta.precursor_mz.values - np.where(meta.positive, PROTON, -PROTON)
    meta['nmass'] = np.where(np.isnan(nm), fallback, nm)
    ip, mz, it = top_peaks(t['ms2_mzs'], t['ms2_normalized_intensities'], meta.precursor_mz.values.astype(np.float64))
    peaks = (ip, mz, it)
    mol_ids = list(dict.fromkeys(meta.molecule_id))
    if args.limit:
        mol_ids = mol_ids[:args.limit]
    k, n_shards = (int(x) for x in args.shard.split('/'))
    mol_ids = mol_ids[k::n_shards]  # one shard per GPU process; merge the outputs afterwards
    rows_of = meta.groupby('molecule_id').indices
    base = {m: molecule_prompts(meta, peaks, list(rows_of[m])) for m in mol_ids}
    if os.environ.get('E2E_VIEW2') == '1': base = {m: v for m, v in base.items() if v is not None}; mol_ids = [m for m in mol_ids if m in base]
    print(f'{len(meta):,} spectra, {len(mol_ids)} molecules | {dev} {dtype} | prompts {time.time() - t0:.0f}s', flush=True)
    if args.prompts_from:   # (11-29 user "开始": 12-layer / 24-layer DreaMS HF log P) same prompt as the union scoring of this model would build (texts[0]:
        import re as _re      # mass line + the formula line + Spectra + this model's spectrum lines), formula taken from the other model's prompt
        assert args.dump_prompts, '--prompts_from needs --dump_prompts'
        _src = json.load(open(args.prompts_from)); _out, _nf = {}, 0
        for m in mol_ids:
            if m not in _src: continue
            mass_line, parts, _ = base[m]; _fm = _re.search(r'Molecular formula: ([A-Za-z0-9]+)', _src[m]); _nf += _fm is None
            _out[m] = '\n'.join([mass_line] + ([f'Molecular formula: {formula_text(_fm.group(1))}.'] if _fm else []) + ['Spectra:'] + parts + ['SMILES of the molecule:'])
        json.dump(_out, open(args.dump_prompts, 'w'))
        print(f'prompts_from: {len(_out)} of {len(mol_ids)} molecules rebuilt from {args.prompts_from} ({_nf} without a formula line) -> {args.dump_prompts}', flush=True)
        return

    # molecular formulas
    FUSE = args.formula_source == 'fused' or (args.formula_source == 'mix' and args.formula_fuse > 0)
    FUSE_W = args.formula_fuse if args.formula_fuse > 0 else 1.0
    if args.formula_source == 'fused':
        import glob as _glob
        cand = [args.fuse_prior] if args.fuse_prior else ([os.path.join(os.path.dirname(args.prior), 'pubchem_formula_count.json')]
                                                          + sorted(_glob.glob('/kaggle/input/**/pubchem_formula_count.json', recursive=True))
                                                          + ['/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/pubchem_formula_count.json'])
        fp_path = next((c for c in cand if c and os.path.exists(c)), None)
        assert fp_path, f'--formula_source fused needs pubchem_formula_count.json (pc_formula_count.py); tried {cand}'
        _FP = FormulaPredictor(Counter(json.loads(Path(fp_path).read_text())), w_prior=args.fuse_w_prior)
        if args.fuse_w_kaggle > 0: _KP, _KW = Counter(json.loads(Path(args.prior).read_text())), args.fuse_w_kaggle
        print(f'formula decision: fused (explained + {args.fuse_w_prior} ln(1 + PubChem count) + {_KW} ln(1 + Kaggle prior count) + {FUSE_W} vote share), '
              f'PubChem {fp_path}, Kaggle {args.prior if _KW else "-"}', flush=True)
    else:
        _FP = FormulaPredictor(Counter(json.loads(Path(args.prior).read_text())), w_prior=args.w_prior)
    texts = ['\n'.join([b[0], 'Spectra:'] + b[1]) for b in base.values()]
    if os.environ.get('E2E_FORMS_TEXTS'):   # (11-17 user "做": offline formula fusion) formula.py's input text per molecule
        with open(os.environ['E2E_FORMS_TEXTS'], 'w') as f: json.dump(dict(zip(base.keys(), texts)), f)
    # CPU-only; runs in the background while the model / vLLM engine loads (both took ~9 min on a T4 machine)
    pool = Pool(args.workers)
    # (11-17 user "新建一个新的提交流程，不带formula。formula 只能限制上限") --formula_source model: no formula.py enumeration / scoring at all;
    # formulas come from the model's vote only, formula.py's rules (element maxima, RDBE, ratios, SENIOR) only filter them
    # (11-23 T4 profiling: formula.py enumeration ~13 CPU-s / molecule, redone by every infer_e2e run of a notebook (12-layer vote, mix4, log P) and it
    # starves the vLLM warm-up of CPU) E2E_FORMS_CACHE=file: results keyed by sha1(mode + formula.py input text), reused across runs; misses computed as before
    _FC_PATH = os.environ.get('E2E_FORMS_CACHE'); _FC = {}
    _fck = lambda t: hashlib.sha1((('fuse|' if FUSE else 'top|') + t).encode()).hexdigest()
    if _FC_PATH and os.path.exists(_FC_PATH):
        try: _FC = json.load(open(_FC_PATH))
        except Exception: _FC = {}
    form_jobs = [] if args.formula_source == 'model' else [None if _fck(t) in _FC else pool.apply_async(scored_formulas if FUSE else top_formulas, (t,)) for t in texts]
    if _FC_PATH and args.formula_source != 'model': print(f'formula cache {_FC_PATH}: {sum(j is None for j in form_jobs)} of {len(texts)} molecules cached', flush=True)
    form_text = dict(zip(mol_ids, texts))
    # ranking child process (spawn: by then vLLM holds a CUDA context and threads, unsafe to fork); started now so its
    # imports overlap with the model load
    ranker = [None]

    def new_ranker():
        if ranker[0] is not None:
            ranker[0].terminate()
        ranker[0] = mp.get_context('spawn').Pool(1)

    new_ranker()

    # FPNet logits for the reranking, before the engine takes the GPU memory (freed again afterwards)
    fz_of = {}
    if args.fpnet and args.fpnet_code and args.fpnet_bits and dev == 'cuda':
        try:
            fz_of = fpnet_logits(args.fpnet.split(','), args.fpnet_code, t, meta, rows_of, mol_ids)
        except Exception as e:  # the reranking then uses F2 only
            print(f'FPNET FAILED: {e!r}', flush=True)
        print(f'FPNet logits for {len(fz_of)}/{len(mol_ids)} molecules ({len(args.fpnet.split(","))} models, '
              f'{time.time() - t0:.0f}s)', flush=True)

    assert not args.vote_formula_only or args.engine == 'vllm', '--vote_formula_only needs --engine vllm'
    if args.engine == 'vllm':
        # in-process engine (no spawn); the registry inspection subprocess needs casmi_vllm on PYTHONPATH
        os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0')
        import casmi_vllm
        casmi_vllm.register()
        from vllm import LLM, SamplingParams
        if os.environ.get('E2E_FLA_TUNED'):   # (11-23) T4: pre-set the FLA autotune results (fla_t4_patch.py) -> no 380 s autotuning in the warm-up
            try:
                import fla_t4_patch; fla_t4_patch.apply(os.environ['E2E_FLA_TUNED'])
            except Exception as _e: print('fla_t4_patch failed (autotuning as before):', repr(_e)[:200], flush=True)
        llm = LLM(model=args.model_dir, seed=args.engine_seed, hf_overrides={'architectures': ['CasmiSpecQwen3_5']}, dtype=str(dtype).split('.')[-1],
                  max_model_len=2048, gpu_memory_utilization=args.gpu_mem, enforce_eager=args.enforce_eager,
                  enable_mm_embeds=True, enable_prefix_caching=args.prefix_cache,
                  limit_mm_per_prompt={'image': MAX_SPECTRA, 'video': 0}, attention_backend=args.attention_backend,
                  **(dict(enable_lora=True, max_lora_rank=64, max_loras=1) if args.lora_dir else {}),
                  **(dict(skip_mm_profiling=True) if args.skip_mm_profiling else {}))   # (11-23) the max-size encoder profiling run took 381 s of the 462 s T4 start
        _LORA = None
        if args.lora_dir:   # (11-18) adapter mounted, not merged
            from vllm.lora.request import LoRARequest
            _LORA = LoRARequest('tt', 1, args.lora_dir); print(f'vLLM LoRA mounted: {args.lora_dir}', flush=True)
        print(f'vLLM engine ready ({time.time() - t0:.0f}s)', flush=True)

        def sample(texts, shares, stop=None):
            outs = llm.generate([casmi_vllm.spectra_request(chat_text(t)) for t in texts],
                                [SamplingParams(n=ns, temperature=args.temperature, top_p=0.95, max_tokens=args.max_new, stop=stop,
                                                seed=None if args.seed < 0 else (args.seed * 100003 + zlib.crc32(t.encode())) % (2 ** 31))
                                 for t, ns in zip(texts, shares)], use_tqdm=False, lora_request=_LORA)
            return [c.text for o in outs for c in o.outputs]

        def loglik(text, smiles, end='<|im_end|>'):   # (12-02) end='\n': log P of the bare formula response line 'C21H24O4\\n' (E2E_FORMULA_LP_W); loglik appends `end` itself
            """log P(SMILES | prompt) by teacher forcing (prompt_logprobs over the appended SMILES + end token)"""
            tok = llm.get_tokenizer()
            base = casmi_vllm.spectra_request(chat_text(text))
            n_pre = len(tok(base['prompt'], add_special_tokens=False).input_ids)
            reqs, tails = [], []
            for s in smiles:
                reqs.append(dict(base, prompt=base['prompt'] + s + end))
                tails.append(len(tok(reqs[-1]['prompt'], add_special_tokens=False).input_ids) - n_pre)
            outs = llm.generate(reqs, SamplingParams(max_tokens=1, prompt_logprobs=0, temperature=0.0), use_tqdm=False, lora_request=_LORA)
            return [float(sum(d[t].logprob for d, t in zip(o.prompt_logprobs[-n:], o.prompt_token_ids[-n:])))
                    for o, n in zip(outs, tails)]
    else:
        # model: Qwen3.5 with SpectrumVisual as the vision tower
        from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
        tok = AutoTokenizer.from_pretrained(args.model_dir)
        model = Qwen3_5ForConditionalGeneration.from_pretrained(args.model_dir, dtype=dtype)
        print(f'from_pretrained done ({time.time() - t0:.0f}s)', flush=True)
        model = model.to(dev).eval()
        vc = getattr(model.config, 'vision_config', None)
        if vc is not None and hasattr(vc, 'spatial_merge_size'):
            vc.spatial_merge_size = 1
        inner = model.model
        visual = SpectrumVisual(int(model.config.text_config.hidden_size)).to(device=dev, dtype=dtype).dreams_fp32(dtype)   # (11-28) DreaMS encoder fp32
        n = load_encoder_weights(visual, args.model_dir)
        assert n > 0, 'no encoder weights in checkpoint'
        inner.visual = visual
        print(f'model loaded, {n} encoder tensors ({time.time() - t0:.0f}s)', flush=True)

        def sample(texts, shares):
            out = []
            for text, ns in zip(texts, shares):
                inputs = build_inputs(chat_text(text), tok, dev, dtype)
                if args.seed >= 0: torch.manual_seed((args.seed * 100003 + zlib.crc32(text.encode())) % (2 ** 31))
                with torch.inference_mode():
                    gen = model.generate(**inputs, do_sample=True, temperature=args.temperature, top_p=0.95,
                                         num_return_sequences=ns, max_new_tokens=args.max_new,
                                         pad_token_id=tok.pad_token_id or tok.eos_token_id)
                out += tok.batch_decode(gen[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
            return out

    # a worker that dies (Kaggle stress run: OOM-killed) leaves its task unanswered and the Pool forks a replacement from
    # this now multi-threaded process; never wait on it for ever: what is missing after the timeout is done in-process
    t_end, forms, n_inline = time.time() + args.formula_timeout, {}, 0
    if args.formula_source == 'model':
        forms = {m: [] for m in mol_ids}
    for m, job, text in zip(mol_ids, form_jobs, texts):
        if job is None:   # (11-23) formula cache hit
            forms[m] = _FC[_fck(text)]; continue
        try:
            forms[m] = job.get(timeout=max(1.0, t_end - time.time()))
        except mp.TimeoutError:
            forms[m] = (scored_formulas if FUSE else top_formulas)(text); n_inline += 1
    pool.terminate()
    if _FC_PATH and args.formula_source != 'model':   # (11-23) merge with what other runs wrote meanwhile, atomic replace
        try:
            _cur = json.load(open(_FC_PATH)) if os.path.exists(_FC_PATH) else {}
            _cur.update({_fck(t): forms[m] for m, t in zip(mol_ids, texts)})
            _tmp = f'{_FC_PATH}.{os.getpid()}.tmp'; json.dump(_cur, open(_tmp, 'w')); os.replace(_tmp, _FC_PATH)
        except Exception as _e: print('formula cache write failed', repr(_e)[:120], flush=True)
    fscored = {}
    if FUSE:   # keep the scored lists; forms[m] stays formula.py's top 3 as before
        fscored = forms; forms = {m: [x[0] for x in (fscored[m] or [])][:3] for m in mol_ids}
    print(f'formulas predicted ({time.time() - t0:.0f}s, {n_inline} in-process after the timeout)', flush=True)
    if os.environ.get('E2E_FORMS_DUMP'):   # (11-17 user "统计大分子formula.py 的正确率") formula.py's top 3 per molecule
        with open(os.environ['E2E_FORMS_DUMP'], 'w') as f: json.dump({m: forms.get(m) for m in mol_ids}, f)

    def write(n_done):
        """Molecules done so far (the rest are filled in by the merge); atomic, so a kill leaves a readable file."""
        sub = pd.DataFrame({'molecule_id': mol_ids[:n_done], 'smiles': out_smiles[:n_done]})
        if not args.limit and args.shard == '0/1':
            all_ids = list(dict.fromkeys(meta.molecule_id))
            sub = sub.set_index('molecule_id').reindex(all_ids).fillna('C').reset_index()
        sub.to_csv(args.out + '.tmp', index=False)
        os.replace(args.out + '.tmp', args.out)
        # (sample share, F2 cosine) per listed structure, for the fusion gate; kept out of the CSV (submission format)
        with open(args.out + '.scores.tmp', 'w') as f:
            json.dump(dict(zip(mol_ids[:n_done], out_scores[:n_done])), f)
        os.replace(args.out + '.scores.tmp', args.out + '.scores.json')
        return sub

    # Heartbeat (molecule, phase, time) for the notebook's stall detector, and an event log of guard triggers. Kaggle
    # reruns timed out at > 9 h while the same notebook needs ~1 h, so a few hidden-test molecules must stall a step.
    hb = open(args.out + '.hb', 'a')

    def beat(i, phase):
        hb.write(f'{i} {phase} {time.time():.0f}\n')
        hb.flush()

    def event(i, kind):
        with open(args.out + '.events', 'a') as f:
            f.write(f'{i} {kind} {time.time():.0f}\n')

    fp_of = {}
    if args.fp_npz:
        z = np.load(args.fp_npz)
        fp_of = dict(zip(z['molecule_id'].tolist(), z['prob'].astype(np.float32)))
        print(f'F2 fingerprints for {sum(m in fp_of for m in mol_ids)}/{len(mol_ids)} molecules', flush=True)
    out_smiles, out_ik, out_scores, prompt_of = [], [], [], {}
    final_fl = {}   # (11-17) the prompt formulas actually used (after the vote / fusion), for --debug_out
    n_voted = Counter()  # True: the vote agreed with formula.py's top 1
    for i, m in enumerate(mol_ids):
        _nx = 0.0   # (11-21) weighted count of --extra_votes samples for this molecule
        if args.deadline and time.time() > args.deadline:
            print(f'DEADLINE: stopped after {i}/{len(mol_ids)} molecules ({time.time() - t0:.0f}s)', flush=True)
            out_smiles += ['C'] * (len(mol_ids) - i)
            out_ik += [''] * (len(mol_ids) - i)
            break
        mass_line, parts, nmass = base[m]
        fl = forms[m] or []
        subsets = spectrum_subsets(meta, peaks, list(rows_of[m]), args.spec_subsets) if args.spec_subsets > 1 else [parts]
        subsets = subsets or [parts]
        if args.vote:
            beat(i, 'vote')
            nv = split_shares([args.vote], len(subsets))
            nof = sample(['\n'.join([mass_line, 'Spectra:'] + p + ['SMILES of the molecule:']) for p, n in zip(subsets, nv) if n[0]],
                         [n[0] for n in nv if n[0]], **(dict(stop=['\n']) if args.vote_formula_only else {}))   # (11-23) votes need only the formula line
            if os.environ.get('E2E_VOTE_DUMP'):   # (11-17 user "只看输出的分子式") raw no-formula samples, for the written-formula check
                with open(os.environ['E2E_VOTE_DUMP'], 'a') as f: f.write(json.dumps({'m': m, 'nmass': nmass, 'samples': nof}) + '\n')
            if args.formula_source == 'model':
                try:
                    vc = ranker[0].apply_async(vote_counts, (nof, nmass, 10.0, args.vote_written)).get(timeout=args.rank_timeout)
                except mp.TimeoutError:
                    print(f'VOTE TIMEOUT at molecule {i}, restarting the ranker', flush=True)
                    event(i, 'vote_timeout')
                    new_ranker()
                    vc = {}
                from formula import parse_formula
                fl = [f for f in sorted(vc, key=lambda f: -vc[f]) if _formula_rules_ok(parse_formula(f))][:3]
                n_voted[bool(fl)] += 1
            elif FUSE:
                try:
                    vc = ranker[0].apply_async(vote_counts, (nof, nmass, 10.0, args.vote_written)).get(timeout=args.rank_timeout)
                except mp.TimeoutError:
                    print(f'VOTE TIMEOUT at molecule {i}, restarting the ranker', flush=True)
                    event(i, 'vote_timeout')
                    new_ranker()
                    vc = {}
                for _xp, _xw in [(args.extra_votes, args.extra_vote_w), (args.extra_votes2, args.extra_vote_w2)] + \
                        [(_pw.rsplit('=', 1)[0], float(_pw.rsplit('=', 1)[1])) for _pw in args.extra_votes_w]:   # (11-23) two named files + (12-04) any number of PATH=W
                    _xs = _extra_votes(args, _xp, _xw).get(str(m)) if _xp else None
                    if _xs:   # (11-21) the other model's votes, weighted (vote shares are normalised by the weighted total in fuse_formulas)
                        try:
                            _xc = ranker[0].apply_async(vote_counts, (_xs, nmass, 10.0, args.vote_written)).get(timeout=args.rank_timeout)
                        except mp.TimeoutError:
                            new_ranker(); _xc = {}
                        vc = Counter(vc)
                        for _f, _n in _xc.items(): vc[_f] += _xw * _n
                        _nx += _xw * len(_xs); event(i, 'extra_votes')
                voted = max(vc, key=vc.get) if vc else None
                if voted:
                    n_voted[voted == fl[0] if fl else False] += 1
                _lo = False
                if args.low_vote_tau > 0:   # (11-26) low vote confidence -> more formulas (top share over the mass-matching votes, as recall_ab_offline.py)
                    _tv = sum(vc.values()); _lo = (max(vc.values()) / _tv if _tv else 0.0) < args.low_vote_tau
                _flw = float(os.environ.get('E2E_FORMULA_LP_W', '0') or 0)   # experimental formula-response log P term; target is the bare formula line
                _lpf = (lambda _fs: loglik('\n'.join([mass_line, 'Spectra:'] + parts + ['SMILES of the molecule:']), _fs, end='\n')) if (_flw and args.engine == 'vllm') else None   # bare formula + end '\n' = the trained response line
                fl = fuse_formulas(fscored.get(m) or [], vc, form_text[m], FUSE_W, args.low_vote_k if _lo else args.n_formulas, _lpf, _flw) or fl
                if _lo: event(i, 'low_vote_widened')
            else:
                try:
                    voted = ranker[0].apply_async(vote_formula, (nof, nmass)).get(timeout=args.rank_timeout)
                except mp.TimeoutError:
                    print(f'VOTE TIMEOUT at molecule {i}, restarting the ranker', flush=True)
                    event(i, 'vote_timeout')
                    new_ranker()
                    voted = None
                if voted:
                    n_voted[voted == fl[0] if fl else False] += 1
                    fl = list(dict.fromkeys([voted] + fl))[:3]
        if not args.no_adduct_rule and fl:   # (11-20) adduct-implied element constraints; keep all if none passes
            _ok = [f for f in fl if _adduct_formula_ok(f, set(meta.adduct.values[list(rows_of[m])]))]
            if _ok and len(_ok) < len(fl): event(i, 'adduct_rule'); fl = _ok
        if os.environ.get('E2E_FORCE_FORMULA'):   # (12-02 oracle experiments only, never in a submission) {molecule: [formulas]} replaces the prompt formulas
            _ff = json.load(open(os.environ['E2E_FORCE_FORMULA'])).get(str(m))
            if _ff: fl = list(_ff)
        final_fl[m] = list(fl)   # all prompt formulas stay in --debug_out (the PubChem post-pass uses them)
        _split = [int(x) for x in args.low_vote_split.split(',')] if (args.low_vote_tau > 0 and len(fl) > len(split)) else split   # (11-26) widened molecules
        shares = _split[:max(1, len(fl))]
        _vs = (vc.get(fl[0], 0) / max(1, len(nof) + _nx)) if (args.adaptive_vote > 0 and args.vote and fl and 'vc' in locals() and 'nof' in locals()) else 0.0
        if _vs >= args.adaptive_vote > 0 and len(fl) > 1:   # (11-20) confident vote: sample formula 1 only, its own share (no top-up)
            shares = [split[0]]; event(i, 'adaptive_vote')
        else:
            shares[0] += sum(_split) - sum(shares)
        if _PLAN is not None:   # (12-04) the other run's formulas and shares x plan_scale
            if str(m) not in _PLAN:
                event(i, 'plan_missing'); out_smiles.append('C'); out_ik.append(''); out_scores.append([]); continue
            fl = list(_PLAN[str(m)][0]); shares = [max(1, int(round(n * args.plan_scale))) for n in _PLAN[str(m)][1]]; final_fl[m] = list(fl)
        if args.dump_plan:
            with open(args.dump_plan, 'a') as f: f.write(json.dumps({'m': m, 'fl': list(fl), 'shares': [int(x) for x in shares]}) + '\n')
        texts, ns = [], []
        for p, sh in zip(subsets, split_shares(shares, len(subsets))):
            for k, n in enumerate(sh):
                if n:
                    text = '\n'.join([mass_line] + ([f'Molecular formula: {formula_text(fl[k])}.'] if fl else []) +
                                      ['Spectra:'] + p + ['SMILES of the molecule:'])
                    texts.append(text)
                    ns.append(n - n // 2 if args.dual else n)
                    if args.dual and n // 2:
                        texts.append(canonical_prompt(text))
                        ns.append(n // 2)
        prompt_of[m] = texts[0]   # log-likelihoods: plain prompt, also with --dual (fold-0 proxy: canonical -0.005 c12)
        if args.score_only:   # (11-13) no sampling: only the prompt for the --union_csv log-likelihoods
            out_smiles.append('C'); out_ik.append(''); out_scores.append([])
            if (i + 1) % 50 == 0: print(f'score_only: {i + 1}/{len(mol_ids)} prompts ({time.time() - t0:.0f}s)', flush=True)
            continue
        beat(i, 'gen')
        samples = sample(texts, ns)
        if args.vote_pool and args.vote and 'nof' in locals() and nof:   # (11-26) vote samples join the candidate ranking
            samples = samples + list(nof)
        beat(i, 'rank')
        # RDKit / InChI run in C++, where a signal cannot interrupt them: rank in a child process with a timeout
        try:
            res = ranker[0].apply_async(rank_samples, (samples, nmass, set(fl), 10.0, fp_of.get(m), args.w_fp,
                                                       True, fz_of.get(m), args.w_fpnet, args.fpnet_code,
                                                       args.fpnet_bits, bool(args.dump_all or args.ll_dump), args.prefilter,
                                                       tuple(sorted(set(meta.adduct.values[rows_of[m]]))))).get(timeout=args.rank_timeout)
            smi, iks, sc = res[:3]
            if args.dump_all:
                with open(args.dump_all, 'a') as f:
                    f.write(json.dumps({'m': m, 'rows': res[3]}) + '\n')
            if args.ll_dump and len(res) > 3:
                beat(i, 'll')
                top = sorted(res[3], key=lambda r: (r[2], -r[3]))[:args.ll_top]
                lls = loglik(prompt_of[m], [r[1] for r in top]) if top else []
                with open(args.ll_dump, 'a') as f:
                    f.write(json.dumps({'m': m, 'rows': [r + [round(x, 4)] for r, x in zip(top, lls)]}) + '\n')
        except mp.TimeoutError:
            print(f'RANK TIMEOUT at molecule {i} ({args.rank_timeout:.0f}s), restarting the ranker', flush=True)
            event(i, 'rank_timeout')
            new_ranker()
            smi, iks, sc = [], [], []
        out_smiles.append(';'.join(smi) if smi else 'C')
        out_ik.append(';'.join(iks))
        out_scores.append(sc)
        if i == 0 or (i + 1) % 10 == 0:
            write(i + 1)
            print(f'{i + 1}/{len(mol_ids)} molecules ({time.time() - t0:.0f}s)'
                  + ((f' | model formulas: molecules with a vote formula {n_voted[True]}, without (no-formula prompts) {n_voted[False]}' if args.formula_source == 'model'
                      else f' | votes agreeing with formula.py {n_voted[True]}, differing {n_voted[False]}') if args.vote else ''),
                  flush=True)

    sub = write(len(mol_ids))
    beat(len(mol_ids), 'done')
    ranker[0].terminate()
    if args.debug_out:
        pd.DataFrame({'molecule_id': mol_ids, 'ik': out_ik, 'formulas': [';'.join(final_fl.get(m, [])) for m in mol_ids],
                      'formulas_pre': [';'.join(forms[m] or []) for m in mol_ids]}).to_parquet(args.debug_out)   # formulas = prompt formulas; formulas_pre = before the vote
    print(f'wrote {args.out}: {len(sub)} molecules ({time.time() - t0:.0f}s)', flush=True)
    if args.dump_prompts:
        json.dump(prompt_of, open(args.dump_prompts, 'w'))
    if args.union_csv and args.engine == 'vllm':
        ours = (dict(pd.read_csv(args.union_ours, dtype=str, keep_default_na=False).values)
                if args.union_ours and os.path.exists(args.union_ours) else dict(zip(mol_ids, out_smiles)))
        union_scores(args, loglik, prompt_of, ours, t0)


def union_scores(args, loglik, prompt_of, ours, t0):
    """Fusion: once the public pipeline has written its lists, the log-likelihood of each public and e2e candidate
    under the top-formula prompt (canonical SMILES scored, keyed by the listed string) -> <out>.lp.json, rewritten
    every 20 molecules."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    while not os.path.exists(args.union_csv) and time.time() < args.union_deadline:
        time.sleep(10)
    if not os.path.exists(args.union_csv):
        print('union: no public lists before the deadline', flush=True)
        return
    public = dict(pd.read_csv(args.union_csv, dtype=str, keep_default_na=False).values)
    print(f'union: public lists read ({time.time() - t0:.0f}s)', flush=True)

    def canon(s):
        try:
            m = Chem.MolFromSmiles(s)
            return Chem.MolToSmiles(m) if m is not None else None
        except Exception:
            return None

    out = {}
    for i, m in enumerate(prompt_of):
        if time.time() > args.union_deadline:
            print(f'union: DEADLINE after {i}/{len(prompt_of)} molecules', flush=True)
            break
        listed = [s for s in public.get(m, '').split(';')[:args.union_top] + ours.get(m, '').split(';') if s and s != 'C']
        cs = {s: canon(s) for s in dict.fromkeys(listed)}
        cs = {s: c for s, c in cs.items() if c}
        if cs:
            out[m] = dict(zip(cs, (round(x, 4) for x in loglik(prompt_of[m], list(cs.values())))))
        if (i + 1) % 20 == 0 or i + 1 == len(prompt_of):
            with open(args.out + '.lp.tmp', 'w') as f:
                json.dump(out, f)
            os.replace(args.out + '.lp.tmp', args.out + '.lp.json')
    print(f'union: {len(out)} molecules scored ({time.time() - t0:.0f}s)', flush=True)


if __name__ == '__main__':
    main()
