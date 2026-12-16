"""Small-vocabulary model: our data uses a few hundred of Qwen3.5's 248k tokens, while the tied embedding / lm_head
(254M parameters, ~40% of the per-token compute) and the training logits are sized by the full vocabulary.

  python ms2smiles/small_vocab.py census --data A.jsonl B.jsonl ...   (arc26 venv: token ids used, spectra excluded)
  python ms2smiles/small_vocab.py tokenizer                          (reduced byte-level BPE -> OUT/tokenizer, new2old.json)
  python ms2smiles/small_vocab.py verify --data A.jsonl ...           (old and new tokenizers give the same token strings)
  python ms2smiles/small_vocab.py convert --ckpt DIR --out DIR         (embedding rows sliced, ids remapped in the configs)

Kept: the census ids, the 256 byte-level base symbols (any text still tokenizes), the added (special) tokens, and every
intermediate token the BPE merges need to build a kept token; merges are kept (in rank order) when both parts and the
result are kept. A BPE token string has a single producing merge, so on any text whose original tokens are all kept the
reduced tokenizer applies the same merges in the same order and returns the same tokens. New ids follow the old order.
"""
import argparse, json, os, re, sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

OUT = Path(os.environ.get('SMALL_VOCAB_OUT', '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/small_vocab'))
TOK = os.environ.get('SMALL_VOCAB_TOK', '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/eval_ckpts/q08b_v7ff_fold0_56397')   # (11-22) the original Qwen3.5 tokenizer; the old checkpoint dir is gone -> set SMALL_VOCAB_TOK=<Qwen snapshot>
SPEC = re.compile(r'<spec>.*?</spec>', re.S)   # spectra become encoder rows (<|image_pad|>), not text tokens
_tok = None


def _count(lines):
    global _tok
    if _tok is None:
        from transformers import AutoTokenizer
        _tok = AutoTokenizer.from_pretrained(TOK)
    c = Counter()
    for l in lines:
        for text in _texts(json.loads(l)['messages']):
            c.update(_tok(text, add_special_tokens=False)['input_ids'])
    return c


def _texts(msgs):
    """What the tokenizer actually sees: each message, the rendered conversation (chat template, so role names and the
    newlines around special tokens count), and the generation prompts with and without the thinking prefix."""
    msgs = [dict(m, content=SPEC.sub('<|vision_start|><|image_pad|><|vision_end|>', m['content'])) for m in msgs]
    out = [m['content'] for m in msgs]
    out.append(_tok.apply_chat_template(msgs, tokenize=False))
    head = [m for m in msgs if m['role'] != 'assistant']
    for think in (False, True):
        out.append(_tok.apply_chat_template(head, tokenize=False, add_generation_prompt=True, enable_thinking=think))
    return out


def census(a):
    total = Counter()
    for path in a.data:
        with open(path) as f, Pool(a.workers) as p:
            chunks, buf = [], []
            for l in f:
                buf.append(l)
                if len(buf) == 2000:
                    chunks.append(buf); buf = []
            if buf:
                chunks.append(buf)
            c = Counter()
            for x in p.imap_unordered(_count, chunks):
                c.update(x)
        print(f'{path}: {sum(c.values())} tokens, {len(c)} distinct', flush=True)
        total.update(c)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump({str(k): v for k, v in sorted(total.items())}, open(OUT / 'census.json', 'w'))
    print(f'all: {len(total)} distinct token ids -> {OUT}/census.json')


def tokenizer(a):
    import shutil
    src = json.load(open(Path(TOK) / 'tokenizer.json'))
    vocab, merges = src['model']['vocab'], [tuple(m) for m in src['model']['merges']]
    inv = {i: t for t, i in vocab.items()}
    census = {int(k) for k in json.load(open(OUT / 'census.json'))}
    added = {t['id'] for t in src['added_tokens']}
    from tokenizers.pre_tokenizers import ByteLevel
    base = set(ByteLevel.alphabet())
    producer = {a + b: (a, b) for a, b in merges}
    keep = set(base) | {inv[i] for i in census if i in inv}
    todo = list(keep)
    while todo:                                   # close over the merges that build the kept tokens
        t = todo.pop()
        if t in producer:
            for part in producer[t]:
                if part not in keep:
                    keep.add(part); todo.append(part)
    missing = [i for i in census if i not in inv and i not in added]
    assert not missing, f'census ids outside vocab and added tokens: {missing[:10]}'
    old_ids = sorted(vocab[t] for t in keep) + sorted(added)
    new_of = {o: n for n, o in enumerate(old_ids)}
    out = json.loads(json.dumps(src))
    out['model']['vocab'] = {inv[o]: new_of[o] for o in old_ids if o in inv}
    out['model']['merges'] = [[a, b] for a, b in merges if a in keep and b in keep and a + b in keep]
    for t in out['added_tokens']:
        t['id'] = new_of[t['id']]
    d = OUT / 'tokenizer'; d.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(d / 'tokenizer.json', 'w'), ensure_ascii=False)
    cfg = json.load(open(Path(TOK) / 'tokenizer_config.json'))
    if 'added_tokens_decoder' in cfg:
        cfg['added_tokens_decoder'] = {str(new_of[int(k)]): v for k, v in cfg['added_tokens_decoder'].items()}
    json.dump(cfg, open(d / 'tokenizer_config.json', 'w'), ensure_ascii=False, indent=2)
    for f in ('chat_template.jinja',):
        if (Path(TOK) / f).exists():
            shutil.copy(Path(TOK) / f, d / f)
    json.dump(old_ids, open(OUT / 'new2old.json', 'w'))
    print(f'kept {len(old_ids)} ids ({len(census)} used, {len(base)} byte symbols, {len(added)} added, '
          f'{len(keep) - len(base) - len([i for i in census if i in inv and inv[i] not in base])} merge intermediates); '
          f'merges {len(out["model"]["merges"])} of {len(merges)} -> {d}')


def _cmp(lines):
    global _tok, _new
    if _tok is None:
        from transformers import AutoTokenizer
        _tok = AutoTokenizer.from_pretrained(TOK); _new = AutoTokenizer.from_pretrained(str(OUT / 'tokenizer'))
    bad = n = 0
    for l in lines:
        for text in _texts(json.loads(l)['messages']):
            a = _tok.convert_ids_to_tokens(_tok(text, add_special_tokens=False)['input_ids'])
            b = _new.convert_ids_to_tokens(_new(text, add_special_tokens=False)['input_ids'])
            n += 1; bad += a != b
    return n, bad


_new = None


def verify(a):
    import itertools
    for path in a.data:
        with open(path) as f, Pool(a.workers) as p:
            lines = list(itertools.islice(f, 0, a.rows * a.stride, a.stride))
            res = p.map(_cmp, [lines[i:i + 1000] for i in range(0, len(lines), 1000)])
        n, bad = map(sum, zip(*res))
        print(f'{path}: {n} texts (messages, rendered conversations, generation prompts), {bad} tokenized differently', flush=True)
    from transformers import AutoTokenizer
    t, u = AutoTokenizer.from_pretrained(TOK), AutoTokenizer.from_pretrained(str(OUT / 'tokenizer'))
    sp = ['<|im_start|>', '<|im_end|>', '<think>', '</think>', '<|vision_start|>', '<|vision_end|>', '<|image_pad|>']
    print('special tokens old -> new id:', {s: (t.convert_tokens_to_ids(s), u.convert_tokens_to_ids(s)) for s in sp})
    print('eos / pad:', (t.eos_token, t.pad_token), (u.eos_token_id, u.pad_token_id), '| new vocab size', len(u))
    msg = [{'role': 'system', 'content': 'S'}, {'role': 'user', 'content': 'U'}]
    ct = lambda k: k.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    print('chat template identical:', ct(t) == ct(u))


def convert(a):
    import shutil, torch
    from safetensors.torch import load_file, save_file
    old_ids = json.load(open(OUT / 'new2old.json')); new_of = {o: n for n, o in enumerate(old_ids)}
    src, dst = Path(a.ckpt), Path(a.out)
    dst.mkdir(parents=True, exist_ok=True)
    shards = sorted(src.glob('*.safetensors'))   # (11-22) any shard naming (the HF Qwen snapshot: model.safetensors-00001-of-00001.safetensors)
    sd = {}
    for f_ in shards: sd.update(load_file(f_))
    k = 'model.language_model.embed_tokens.weight'      # tied with lm_head (tie_word_embeddings)
    assert k in sd, [x for x in sd if 'embed' in x][:5]
    sd[k] = sd[k][torch.tensor(old_ids)].contiguous()
    save_file(sd, dst / 'model.safetensors', metadata={'format': 'pt'})
    remap = lambda v: [new_of[x] for x in v] if isinstance(v, list) else (new_of[v] if isinstance(v, int) else v)
    cfg = json.load(open(src / 'config.json'))
    for d in (cfg, cfg.get('text_config', {})):
        for key in list(d):
            if key.endswith('token_id') or key.endswith('token_ids'):
                d[key] = remap(d[key])
    cfg['text_config']['vocab_size'] = len(old_ids)
    json.dump(cfg, open(dst / 'config.json', 'w'), indent=2)
    if (src / 'generation_config.json').exists():   # (11-22) the HF Qwen snapshot has none
        gen = json.load(open(src / 'generation_config.json'))
        for key in list(gen):
            if key.endswith('token_id'):
                gen[key] = remap(gen[key])
        json.dump(gen, open(dst / 'generation_config.json', 'w'), indent=2)
    for f in (OUT / 'tokenizer').iterdir():
        shutil.copy(f, dst / f.name)
    for f in src.iterdir():
        if not (dst / f.name).exists() and f.is_file() and f.suffix not in ('.pt', '.pth', '.bin') and not f.name.startswith('model.safetensors') and f.name not in ('vocab.json', 'merges.txt'):   # (11-22) no stale shard index / full-vocabulary slow-tokenizer files
            shutil.copy(f, dst / f.name)
    print(f'{src} -> {dst}: embedding {tuple(sd[k].shape)}; ids', {x: cfg[x] for x in cfg if x.endswith('token_id')})


def expand(a):
    """A checkpoint of a smaller reduced vocabulary (--src_new2old) -> this one (OUT, a superset): known rows from --ckpt, the
    new tokens' rows from the full-vocabulary checkpoint --full, ids remapped through the original ids."""
    import shutil, torch
    from safetensors.torch import load_file, save_file
    from safetensors import safe_open
    old_ids = json.load(open(OUT / 'new2old.json')); new_of = {o: n for n, o in enumerate(old_ids)}
    src_ids = json.load(open(a.src_new2old)); src_of = {o: n for n, o in enumerate(src_ids)}
    missing = [o for o in src_ids if o not in new_of]
    assert not missing, f'{len(missing)} tokens of the source vocabulary are not in the new one'
    src, dst = Path(a.ckpt), Path(a.out)
    dst.mkdir(parents=True, exist_ok=True)
    sd = load_file(src / 'model.safetensors')
    k = 'model.language_model.embed_tokens.weight'
    with safe_open(str(Path(a.full) / 'model.safetensors'), 'pt') as f:
        full = f.get_tensor(k)
    e = sd[k]
    out = torch.zeros((len(old_ids), e.shape[1]), dtype=e.dtype)
    n_new = 0
    for n, o in enumerate(old_ids):
        if o in src_of:
            out[n] = e[src_of[o]]
        else:
            out[n] = full[o].to(e.dtype)
            n_new += 1
    sd[k] = out
    save_file(sd, dst / 'model.safetensors', metadata={'format': 'pt'})
    remap = lambda v: [new_of[src_ids[x]] for x in v] if isinstance(v, list) else (new_of[src_ids[v]] if isinstance(v, int) else v)
    cfg = json.load(open(src / 'config.json'))
    for d in (cfg, cfg.get('text_config', {})):
        for key in list(d):
            if key.endswith('token_id') or key.endswith('token_ids'):
                d[key] = remap(d[key])
    cfg['text_config']['vocab_size'] = len(old_ids)
    json.dump(cfg, open(dst / 'config.json', 'w'), indent=2)
    gen = json.load(open(src / 'generation_config.json'))
    for key in list(gen):
        if key.endswith('token_id'):
            gen[key] = remap(gen[key])
    json.dump(gen, open(dst / 'generation_config.json', 'w'), indent=2)
    for f in (OUT / 'tokenizer').iterdir():
        shutil.copy(f, dst / f.name)
    for f in src.iterdir():
        if not (dst / f.name).exists() and f.is_file() and f.suffix not in ('.pt', '.pth', '.bin'):
            shutil.copy(f, dst / f.name)
    json.dump([new_of[o] for o in src_ids], open(dst / 'src_ids_in_new.json', 'w'))
    print(f'{src} -> {dst}: embedding {tuple(out.shape)}, {n_new} new rows from {a.full}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['census', 'tokenizer', 'verify', 'convert', 'expand'])
    ap.add_argument('--src_new2old', help='expand: new2old.json of the checkpoint vocabulary')
    ap.add_argument('--full', help='expand: full-vocabulary checkpoint for the new tokens')
    ap.add_argument('--data', nargs='+')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--ckpt')
    ap.add_argument('--out')
    ap.add_argument('--rows', type=int, default=20000, help='verify: rows per file')
    ap.add_argument('--stride', type=int, default=29, help='verify: every n-th row')
    a = ap.parse_args()
    {'census': census, 'tokenizer': tokenizer, 'verify': verify, 'convert': convert, 'expand': expand}[a.cmd](a)


if __name__ == '__main__':
    main()
