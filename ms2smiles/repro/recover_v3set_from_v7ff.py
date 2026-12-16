"""Recover the deleted stage-1 inputs (train_fold0_v2, train_fold0_v2b, aux_coconut_sim; 676,761 rows in total) from the
surviving $B/train_v7_ff.jsonl, which is formula_first_rows.py over exactly those three files.

formula_first_rows.py concatenates its inputs, shuffles with random.Random(29) and, only for rows whose prompt has no
'Molecular formula:' line, prefixes the answer with '<formula>\\n'. No row was dropped (676,761 out = 676,761 in), so:
  1. the inverse of the seed-29 permutation (it depends only on the row count) restores the concatenated input order;
  2. removing the formula prefix from the prompt-without-formula rows restores the answer.
Rows with a formula in the prompt were written verbatim; converted rows were re-serialised with json.dumps(ensure_ascii=False),
so they are content-identical to the originals but not guaranteed byte-identical.

Usage: python ms2smiles/repro/recover_v3set_from_v7ff.py <train_v7_ff.jsonl> <out_dir>
Writes <out_dir>/concat.jsonl (restored order) and prints the positions of simulated vs real rows so the three blocks can be split.
"""
import json, random, sys


def main():
    src, out = sys.argv[1], sys.argv[2]
    lines = open(src).read().split('\n')
    if lines and lines[-1] == '':
        lines.pop()
    n = len(lines)
    perm = list(range(n))
    random.Random(29).shuffle(perm)          # shuffled[i] = original[perm[i]]
    orig = [None] * n
    for i, j in enumerate(perm):
        orig[j] = lines[i]
    nconv = 0
    with open(f'{out}/concat.jsonl', 'w') as f:
        for k, l in enumerate(orig):
            d = json.loads(l)
            if 'Molecular formula:' not in d['messages'][1]['content']:
                a = d['messages'][-1]['content']
                head, sep, rest = a.partition('\n')
                assert sep, (k, a[:80])
                d['messages'][-1]['content'] = rest
                l = json.dumps(d, ensure_ascii=False); nconv += 1
            f.write(l + '\n')
    print(f'{n:,} rows restored, {nconv:,} formula prefixes removed -> {out}/concat.jsonl', flush=True)


if __name__ == '__main__':
    main()
