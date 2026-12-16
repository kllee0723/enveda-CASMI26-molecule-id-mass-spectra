#!/usr/bin/env python3
"""Rebuild MassBank harmonized rows from public release records.

Target values are never used to fill reconstructed fields. An accession-only
order file may be supplied for matching the target's unpublished traversal order.
"""
import argparse, collections, csv, hashlib, json, math, pathlib, re, resource, zipfile
from functools import lru_cache
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
ROOT=pathlib.Path(__file__).resolve().parent
TARGET=pathlib.Path('/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/public_backup/datasets/samartalwar__massbankharmonized/spectra.parquet')
STRINGS='spectrum_id source source_institution name smiles inchikey formula adduct ion_mode ms_type instrument_type collision_energy resolution license authors publication copyright'.split()
COLUMNS='spectrum_id source source_institution name smiles inchikey formula exact_mass precursor_mz adduct ion_mode ms_type instrument_type collision_energy resolution retention_time_min num_peaks mzs intensities license authors publication copyright is_casmi_subset'.split()
SCHEMA=pa.schema([(c,pa.large_string() if c in STRINGS else pa.list_(pa.float64()) if c in ('mzs','intensities') else pa.int64() if c=='num_peaks' else pa.bool_() if c=='is_casmi_subset' else pa.float64()) for c in COLUMNS])
def fields(text):
 d=collections.defaultdict(list);peaks=[];in_peak=False
 for line in text.splitlines():
  if line.startswith('PK$PEAK:'):in_peak=True;continue
  if line.startswith('//'):in_peak=False;continue
  if in_peak:
   vals=line.split()
   if len(vals)>=2:
    try:peaks.append((float(vals[0]),float(vals[1])))
    except ValueError:pass
  elif ': ' in line:
   k,v=line.split(': ',1)
   if k in ('AC$MASS_SPECTROMETRY','AC$CHROMATOGRAPHY','MS$FOCUSED_ION','CH$LINK'):
    sub,_,v=v.partition(' ');k+=':'+sub
   d[k].append(v.strip())
 return d,peaks

def number(value):
 if value is None:return None
 match=re.search(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?',value)
 return float(match.group()) if match else None

@lru_cache(maxsize=100000)
def structure(smiles):
 mol=Chem.MolFromSmiles(smiles) if smiles else None
 return (Chem.MolToSmiles(mol), Chem.MolToInchiKey(mol)) if mol is not None else (smiles,None)

def transform(text, institution=None):
 d,peaks=fields(text)
 def get(k):return d.get(k,[None])[0]
 accession=get('ACCESSION')
 if not accession:return None
 smiles,inchikey=structure(get('CH$SMILES'))
 r=dict(spectrum_id=accession,source='MassBank',source_institution=institution or accession.split('-')[1],name=get('CH$NAME'),smiles=smiles,inchikey=inchikey,formula=get('CH$FORMULA'),exact_mass=number(get('CH$EXACT_MASS')),precursor_mz=number(get('MS$FOCUSED_ION:PRECURSOR_M/Z')),adduct=get('MS$FOCUSED_ION:PRECURSOR_TYPE'),ion_mode=get('AC$MASS_SPECTROMETRY:ION_MODE'),ms_type=get('AC$MASS_SPECTROMETRY:MS_TYPE'),instrument_type=get('AC$INSTRUMENT_TYPE'),collision_energy=get('AC$MASS_SPECTROMETRY:COLLISION_ENERGY'),resolution=get('AC$MASS_SPECTROMETRY:RESOLUTION'),retention_time_min=number(get('AC$CHROMATOGRAPHY:RETENTION_TIME')),num_peaks=len(peaks),mzs=[p[0] for p in peaks],intensities=[p[1] for p in peaks],license=get('LICENSE'),authors=get('AUTHORS'),publication=get('PUBLICATION'),copyright=get('COPYRIGHT'),is_casmi_subset=accession.split('-')[1].startswith('CASMI'))
 return r

def equal(a,b):
 return a==b or (isinstance(a,float) and isinstance(b,float) and math.isnan(a) and math.isnan(b))

def compare(rebuilt, target_path, output):
 target=pq.read_table(target_path)
 target_ids=target['spectrum_id'].to_pylist()
 if len(set(target_ids))!=len(target_ids):raise ValueError('Target has duplicate accessions')
 rows={r['spectrum_id']:r for b in rebuilt.to_batches(max_chunksize=2048) for r in b.to_pylist()}
 counts={c:[0,0] for c in COLUMNS};missing=[];full=0;peak_equal=0;matched=0
 with (output/'mismatches.jsonl').open('w') as f:
  for batch in target.to_batches(max_chunksize=2048):
   for t in batch.to_pylist():
    sid=t['spectrum_id'];r=rows.get(sid)
    if r is None:missing.append(sid);continue
    matched+=1;bad=[]
    for c in COLUMNS:
     ok=equal(t[c],r[c]);counts[c][not ok]+=1
     if not ok:bad.append(c)
    full+=not bad
    peak_equal+=equal(t['mzs'],r['mzs']) and equal(t['intensities'],r['intensities'])
    if bad:f.write(json.dumps(dict(spectrum_id=sid,columns=bad,values={c:dict(target=t[c],rebuilt=r[c]) for c in bad}),ensure_ascii=False)+'\n')
 summary=dict(target_rows=target.num_rows,rebuilt_rows=rebuilt.num_rows,matched_accessions=matched,missing_source=missing,fully_equal_rows=full,exact_peak_rows=peak_equal,row_order_equal=rebuilt['spectrum_id'].to_pylist()==target_ids,column_types_equal=all(rebuilt.schema.field(c).type==target.schema.field(c).type for c in COLUMNS),column_counts={c:dict(equal=v[0],unequal=v[1]) for c,v in counts.items()})
 (output/'comparison.json').write_text(json.dumps(summary,indent=2))
 with (output/'comparison.tsv').open('w') as f:
  f.write('column\tequal\tunequal\n')
  for c,(eq,neq) in counts.items():f.write(f'{c}\t{eq}\t{neq}\n')
 return summary

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--sources',nargs='+',type=pathlib.Path,default=[ROOT/'downloads/MassBank-data-2026.03.zip',ROOT/'downloads/MassBank-data-2026.11.zip'],help='Priority order, with first-source institution restriction; whole raw records only, no target-field overrides')
 p.add_argument('--first-source-institutions',nargs='*',default=['BAFG'],help='When multiple sources are given, restrict first source to these directories; default BAFG historical records')
 p.add_argument('--order',type=pathlib.Path,default=ROOT/'target_order.txt',help='Accession-only target membership and order manifest')
 p.add_argument('--target',type=pathlib.Path,default=TARGET,help='Read only for post-build comparison')
 p.add_argument('--no-compare',action='store_true',help='Build without reading the target parquet')
 p.add_argument('--out',type=pathlib.Path,default=ROOT/'out')
 args=p.parse_args();args.out=args.out.resolve()
 if not args.out.is_relative_to(ROOT):raise ValueError('Writes must remain inside the task directory')
 args.out.mkdir(parents=True,exist_ok=True)
 order=args.order.read_text().splitlines();wanted=set(order)
 if len(wanted)!=len(order):raise ValueError('Order manifest contains duplicate accessions')
 rows={};provenance=[];coverage=[]
 for source_index,archive in enumerate(args.sources):
  ids=set();used=0;extra=[]
  with zipfile.ZipFile(archive) as z:
   for n in z.namelist():
    if not n.endswith('.txt') or '/MSBNK-' not in n:continue
    sid=pathlib.PurePosixPath(n).stem;ids.add(sid)
    if len(args.sources)>1 and source_index==0 and pathlib.PurePosixPath(n).parent.name not in args.first_source_institutions:continue
    if sid not in wanted or sid in rows:continue
    raw=z.read(n);r=transform(raw.decode('utf-8'),pathlib.PurePosixPath(n).parent.name)
    if r is None or r['spectrum_id']!=sid:raise ValueError(f'Invalid record accession: {n}')
    rows[sid]=r;used+=1
    provenance.append(dict(spectrum_id=sid,archive=archive.name,member=n,raw_sha256=hashlib.sha256(raw).hexdigest()))
  coverage.append(dict(archive=archive.name,sha256=hashlib.file_digest(archive.open('rb'),'sha256').hexdigest(),source_records=len(ids),target_accessions_present=len(ids&wanted),missing_target=sorted(wanted-ids),source_not_target=sorted(ids-wanted),rows_used=used))
  print(f'{archive.name}: {len(ids)} records; {len(ids&wanted)} target IDs present; {used} rows selected',flush=True)
 missing=[sid for sid in order if sid not in rows]
 (args.out/'unmatched_target_rows.txt').write_text(''.join(sid+'\n' for sid in missing))
 rebuilt=pa.Table.from_pylist([rows[sid] for sid in order if sid in rows],schema=SCHEMA)
 pq.write_table(rebuilt,args.out/'spectra.parquet',compression='zstd')
 provenance={r['spectrum_id']:r for r in provenance}
 with (args.out/'row_provenance.tsv').open('w') as f:
  writer=csv.DictWriter(f,fieldnames=['spectrum_id','archive','member','raw_sha256'],delimiter='\t');writer.writeheader()
  writer.writerows(provenance[sid] for sid in order if sid in provenance)
 summary=compare(rebuilt,args.target,args.out) if not args.no_compare else dict(rebuilt_rows=rebuilt.num_rows,missing_source=missing)
 import rdkit,datetime,sys
 summary.update(first_source_institutions=args.first_source_institutions,sources=coverage,order_manifest_sha256=hashlib.file_digest(args.order.open('rb'),'sha256').hexdigest(),rdkit_version=rdkit.__version__,pyarrow_version=pa.__version__,python_version=sys.version,affinity=sorted(__import__('os').sched_getaffinity(0)),max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),output_sha256=hashlib.file_digest((args.out/'spectra.parquet').open('rb'),'sha256').hexdigest())
 (args.out/'build_summary.json').write_text(json.dumps(summary,indent=2))
 print(json.dumps({k:v for k,v in summary.items() if k!='sources'},indent=2),flush=True)
 if missing:raise SystemExit('Some target accessions lack source records; see unmatched_target_rows.txt')
if __name__=='__main__':main()
