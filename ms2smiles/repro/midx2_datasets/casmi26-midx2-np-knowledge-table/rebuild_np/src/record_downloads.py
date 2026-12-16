"""Record url / bytes / md5 / sha256 / UTC for the PubChem inputs downloaded into raw/."""
import hashlib
import os
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, 'raw')
FILES = [
    ('CID-InChI-Key.gz', 'https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-InChI-Key.gz'),
    ('CID-Patent.gz', 'https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-Patent.gz'),
    ('cid_literature.tsv.gz', 'https://ftp.ncbi.nlm.nih.gov/pubchem/Literature/cid_literature.tsv.gz'),
]


def digests(p):
    h = hashlib.sha256(); m = hashlib.md5()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 24), b''):
            h.update(b); m.update(b)
    return h.hexdigest(), m.hexdigest()


lines = ['# PubChem downloads into raw/ (streamed, never loaded whole)',
         '# url\tbytes\tmd5\tsha256\tutc']
lines.append('# pre-existing CID-SID.gz is read from ../pubchem_annot/raw; url '
             'https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-SID.gz')
for f, url in FILES:
    p = os.path.join(RAW, f)
    t = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(os.path.getmtime(p)))
    sha, md5 = digests(p)
    line = f'{url}\t{os.path.getsize(p)}\t{md5}\t{sha}\t{t}'
    print(line, flush=True)
    lines.append(line)
with open(os.path.join(RAW, 'DOWNLOADS.txt'), 'w') as fh:
    fh.write('\n'.join(lines) + '\n')
