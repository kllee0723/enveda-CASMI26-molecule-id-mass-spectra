"""RECONSTRUCTED helper (written 2026-12-11 for REPRODUCE_DREAMS.md) -- not an original command of the training / submission runs.

Audit tool: decode the DreaMS-side Python modules that a shipped e2e notebook embeds (zlib + base64 literals inside the
run_e2e.py / run_e2e18.py driver string) and print their sha256 (CR stripped), so a reviewer can check which code the
submission really ran. The repository copies (ms2smiles/spec_encoder.py, infer_e2e.py, hf_prefix_score.py) have drifted
since the builds (comments, new opt-in switches); the notebook is the source of truth for inference.

Handles both layouts seen on 2026-12-11:
  * e2e-alone notebooks (e.g. kaggle_tt/nb_e2e_r18r_r5m4p): cell 2 writes /kaggle/working/run_e2e.py with a repr()'d string;
  * fusion notebooks (e.g. kaggle_tt/nb_fusion_d24m3pi_m0531vlv_smoke): cell 3 holds a base85 + lzma payload whose source
    writes /kaggle/working/e2e18/run_e2e18.py.
Inside the driver, the DreaMS modules are dict literals {'<file>': '<base64(zlib)>'} written to E2E12 (sampling: spec_encoder,
dreams_model, casmi_vllm/*) and E2E12H (HF log P: infer_e2e, spec_encoder, hf_prefix_score); the main infer_e2e.py is one
b64decode('...') literal.

Usage (CASMI venv, CPU only, reads one .ipynb, writes only into --out):
  python ms2smiles/repro/dreams/extract_nb_dreams_modules.py NOTEBOOK.ipynb --out DIR
"""
import argparse, ast, base64, hashlib, json, lzma, os, re, zlib

DRIVERS = ("open('/kaggle/working/run_e2e.py', 'w').write(", "open('/kaggle/working/e2e18/run_e2e18.py', 'w').write(")


def literal_after(s, i):
    """Python string literal that starts at s[i] (scan to the shortest parseable prefix ending in a quote)."""
    for j in range(i + 2, len(s) + 1):
        if s[j - 1] in "'\"":
            try:
                v = ast.literal_eval(s[i:j])
            except Exception:
                continue
            if isinstance(v, str):
                return v
    raise ValueError('no string literal at %d' % i)


def unpack_payloads(src):
    """Yield decoded texts of base85+lzma payloads (fusion cells) found in src."""
    for m in re.finditer(r"'([^'\s]{500,})'", src):
        try:
            yield lzma.decompress(base64.b85decode(m.group(1))).decode()
        except Exception:
            continue


def find_driver(nb):
    texts = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    for t in list(texts):
        texts.extend(unpack_payloads(t))
    for t in texts:
        for anchor in DRIVERS:
            k = t.find(anchor)
            if k >= 0:
                return literal_after(t, k + len(anchor)), anchor
    raise SystemExit('no e2e driver found in the notebook')


def module_dicts(driver):
    """{'<group>/<file>': text} for every {'x.py': '<b64 zlib>'} dict literal and the main b64decode('...') literal."""
    out = {}
    lines = driver.split('\n')
    for n, line in enumerate(lines, 1):
        ctx = line + '\n' + (lines[n] if n < len(lines) else '')   # the decode / target dir is often on the next line
        i = line.find("{'")
        if i >= 0 and ".py': '" in line and ('b64decode' in ctx or '_b6' in ctx):
            for j in range(len(line), i, -1):
                if line[j - 1] == '}':
                    try:
                        d = ast.literal_eval(line[i:j])
                        break
                    except Exception:
                        continue
            else:
                d = None
            if isinstance(d, dict):
                grp = 'E2E12H' if 'E2E12H' in ctx else ('E2E12' if 'E2E12' in ctx else f'line{n}')
                for k, v in d.items():
                    out[f'{grp}/{k}'] = zlib.decompress(base64.b64decode(v)).decode()
        m = re.search(r"open\('/kaggle/working/e2e/infer_e2e\.py', 'w'\)\.write\(_zl\.decompress\(_b6\.b64decode\('([^']+)'", line)
        if m:
            out['main/infer_e2e.py'] = zlib.decompress(base64.b64decode(m.group(1))).decode()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('notebook'); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    nb = json.load(open(a.notebook))
    driver, anchor = find_driver(nb)
    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, 'driver.py'), 'w').write(driver)
    print('driver', anchor.split("'")[1], len(driver), 'chars')
    for name, text in sorted(module_dicts(driver).items()):
        t = text.replace('\r', '')
        p = os.path.join(a.out, name.replace('/', '__'))
        open(p, 'w').write(t)
        print(f'{hashlib.sha256(t.encode()).hexdigest()[:12]}  {len(t):7d}  {name}')
    for pin in re.findall(r"hexdigest\(\) == '([0-9a-f]{64})', '([^']*)'", driver):
        print('sha pin', pin[0][:8], '|', pin[1][:80])


if __name__ == '__main__':
    main()
