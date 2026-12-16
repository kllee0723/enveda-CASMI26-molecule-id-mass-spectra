"""Identifier-guided partial reproduction. Never substitutes target values for source fields.
Run with the task's interpreter and taskset. Missing methods remain null, not guessed.
"""
import csv, hashlib, json, re, resource, tarfile, zipfile, io
from collections import defaultdict
from pathlib import Path
resource.setrlimit(resource.RLIMIT_AS,(10*1024**3,10*1024**3))
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from download_sources import TARGET, ROOT
from source_parsers import records, gnps, mona, instrument
OUT=ROOT/'rebuilt'; OUT.mkdir(exist_ok=True)
TAUT=rdMolStandardize.TautomerEnumerator()
CHEM_CACHE_PATH=ROOT/'rebuilt/chemistry_cache.json'
CHEM_CACHE=json.loads(CHEM_CACHE_PATH.read_text()) if CHEM_CACHE_PATH.exists() else {}
def chemistry(s):
 if s in CHEM_CACHE:return CHEM_CACHE[s]
 result=chemistry_uncached(s);CHEM_CACHE[s]=result;return result
def chemistry_uncached(s):
 m=Chem.MolFromSmiles(s) if not s.startswith('InChI=') else Chem.MolFromInchi(s)
 if m is None: raise ValueError('Invalid structure')
 Chem.RemoveStereochemistry(m); m=TAUT.Canonicalize(m)
 return dict(scorer_key=Chem.MolToInchiKey(m).split('-')[0],smiles=Chem.MolToSmiles(m),formula=rdMolDescriptors.CalcMolFormula(m),neutral_mono_mass=Descriptors.ExactMolWt(m),formal_charge=float(Chem.GetFormalCharge(m)),n_heavy=float(m.GetNumHeavyAtoms()))
def eq(a,b):
 if a is None or b is None:return a is None and b is None
 if isinstance(a,list):return isinstance(b,list) and len(a)==len(b) and all(eq(x,y) for x,y in zip(a,b))
 if isinstance(a,float) and isinstance(b,float) and np.isnan(a) and np.isnan(b):return True
 return a==b

def massbank(raw,collection,sha):
 d=defaultdict(list); peaks=[]; inpeaks=False
 for line in raw.splitlines():
  if line.startswith('PK$PEAK:'):inpeaks=True;continue
  if inpeaks:
   if line.startswith('//'):break
   v=line.split()
   if len(v)>=2:peaks.append((float(v[0]),float(v[1])))
  elif ': ' in line:
   k,v=line.split(': ',1);d[k].append(v)
 def get(k):return '; '.join(d[k])
 def sub(k,field):
  return next((s[len(field)+1:] for s in d[k] if s.startswith(field+' ')),'')
 lic=get('LICENSE'); norm=lic.upper().replace('-',' ')
 if not ('CC0' in norm or 'CC BY' in norm) or any(x in norm for x in [' NC',' SA']):return None
 if sub('AC$MASS_SPECTROMETRY','MS_TYPE')!='MS2':return None
 r=dict(record_id=get('ACCESSION'),source='MassBank',source_collection=collection,source_version='2026.03',source_url='https://massbank.eu/MassBank/RecordDisplay?id='+get('ACCESSION'),record_date=get('DATE'),download_sha256=sha,licence=lic,licence_basis='record LICENSE',authors=get('AUTHORS'),copyright=get('COPYRIGHT'),publication=get('PUBLICATION'),name=get('CH$NAME'),original_inchikey=sub('CH$LINK','INCHIKEY'),original_formula=get('CH$FORMULA'),structure_input=get('CH$SMILES'))
 r.update(chemistry(r['structure_input']))
 r['precursor_mz']=float(sub('MS$FOCUSED_ION','PRECURSOR_M/Z'))
 a=sub('MS$FOCUSED_ION','PRECURSOR_TYPE');r.update(adduct_orig=a,adduct=a if a.startswith('[M') else 'unknown',ionization_mode=sub('AC$MASS_SPECTROMETRY','ION_MODE').lower())
 ins=get('AC$INSTRUMENT_TYPE')+'; '+get('AC$INSTRUMENT'); r['instrument_orig']=ins
 r['instrument_type']='Orbitrap' if any(x in ins.upper() for x in ['ORBITRAP','QFT','EXACTIVE']) else ('QTOF' if any(x in ins.upper() for x in ['QTOF','Q-TOF']) else ('Triple quadrupole' if any(x in ins.upper() for x in ['QQQ','-QQ','TRIPLE']) else 'unknown'))
 ce=sub('AC$MASS_SPECTROMETRY','COLLISION_ENERGY'); nums=re.findall(r'\d+(?:\.\d+)?',ce); value=float(nums[0]) if len(nums)==1 else None
 unit='eV' if 'ev' in ce.lower() else ('NCE' if '%' in ce or 'nce' in ce.lower() else 'unspecified')
 r.update(collision_energy_orig=ce,collision_energy_value=value,collision_energy_units=unit,collision_energy_ev=value if unit=='eV' else None)
 peaks=sorted((m,i) for m,i in peaks if np.isfinite(m) and np.isfinite(i) and m>0 and i>0)
 maximum=max(i for _,i in peaks);mz=[m for m,i in peaks];it=[i/maximum for m,i in peaks]
 r.update(ms2_mzs=mz,ms2_normalized_intensities=it,n_search_peaks=min(512,sum(i>=.001 and m<=r['precursor_mz']+2 for m,i in zip(mz,it))),provenance_text=get('COMMENT')+'; ')
 # The documented prose does not specify the byte encoding used for spectrum hashes.
 return r

def main():
 target=pq.read_table(TARGET/'external_delta.parquet'); reference=target.to_pylist(); wanted={r['record_id']:i for i,r in enumerate(reference)}
 receipts=[json.loads(p.read_text()) for p in sorted((ROOT/'logs').glob('*.receipt.json'))]
 rows=[]; present=set();errors=[]
 archive=ROOT/'downloads/massbank-2026.03.tar.gz'
 if archive.exists():
  sha=next(r['actual_sha256'] for r in receipts if r['file']==archive.name)
  with tarfile.open(archive,'r|gz') as tf:
   for member in tf:
    if not member.isfile() or not member.name.endswith('.txt'):continue
    rid=Path(member.name).stem
    if rid not in wanted:continue
    present.add(rid)
    try:
     r=massbank(tf.extractfile(member).read().decode(),Path(member.name).parent.name,sha)
     if r: rows.append(r)
    except Exception as e:errors.append(dict(record_id=rid,error=str(e)))
 for receipt in receipts:
  if receipt['source']!='GNPS' or 'actual_sha256' not in receipt:continue
  with (ROOT/'downloads'/receipt['file']).open() as f:
   for raw in records(f):
    rid=raw.get('spectrum_id',raw.get('SpectrumID'))
    if rid not in wanted or rid in present or reference[wanted[rid]]['source']!='GNPS':continue
    present.add(rid)
    try:
     r=gnps(raw,receipt,chemistry)
     if r:rows.append(r)
     else:errors.append(dict(record_id=rid,error='source eligibility rejected'))
    except Exception as e:errors.append(dict(record_id=rid,error=str(e)))
 for receipt in receipts:
  if receipt['source']!='MoNA' or 'actual_sha256' not in receipt:continue
  cache=OUT/'mona_selected.jsonl';cache_meta=OUT/'mona_selected_receipt.json'
  if not cache_meta.exists() or json.loads(cache_meta.read_text())['sha256']!=receipt['actual_sha256']:
   count=0
   with cache.with_suffix('.part').open('w') as out, zipfile.ZipFile(ROOT/'downloads'/receipt['file']) as zf:
    for name in zf.namelist():
     if not name.endswith('.json'):continue
     with io.TextIOWrapper(zf.open(name)) as f:
      for raw in records(f):
       count+=1
       if count%100000==0:print('MoNA scanned',count,flush=True)
       rid=raw.get('id')
       if rid in wanted and reference[wanted[rid]]['source']=='MoNA':out.write(json.dumps(raw)+'\n')
   cache.with_suffix('.part').replace(cache);cache_meta.write_text(json.dumps(dict(sha256=receipt['actual_sha256'],records_scanned=count)))
  with cache.open() as f:
   for line in f:
    raw=json.loads(line);rid=raw['id']
    if rid in present:continue
    present.add(rid)
    try:
     r=mona(raw,receipt,chemistry)
     if r:rows.append(r)
     else:errors.append(dict(record_id=rid,error='source eligibility rejected'))
    except Exception as e:errors.append(dict(record_id=rid,error=str(e)))
 rows.sort(key=lambda r:wanted[r['record_id']])
 for r in rows:r['n_search_peaks']=None
 base=TARGET.parents[1]/'dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool'
 structs=pq.read_table(base/'train_structs.parquet').to_pylist(); reachable=set(pq.read_table(base/'pool_meta.parquet',columns=['train_sid'])['train_sid'].to_pylist())
 index=defaultdict(list)
 for s in structs:
  for key in {s['key'],s['rawkey'],s['inchikey14']}:index[key].append(s)
 links=[]; train_key_map={}
 for key in sorted({r['scorer_key'] for r in rows}):
  r=next(r for r in rows if r['scorer_key']==key); candidates=[]
  for s in (s for s in structs if abs(s['mass']-r['neutral_mono_mass'])<=1e-5 or s in index[key]):
   try:c=chemistry(s['smiles'])
   except ValueError:continue
   if c['scorer_key']==key and abs(c['neutral_mono_mass']-s['mass'])<=1e-5:
    candidates.append(s);train_key_map[s['inchikey14']]=key
  candidates.sort(key=lambda s:(s['key']!=key,s['sid']))
  eligible=[s for s in candidates if s['sid'] in reachable]
  if eligible:
   s=eligible[0];links.append(dict(scorer_key=key,sid=s['sid'],library_key=s['key'],mass=s['mass'],candidate_sid_count=len(candidates),link_status='linked_existing_sid'))
  else:links.append(dict(scorer_key=key,sid=None,library_key=None,mass=None,candidate_sid_count=0,link_status='new_to_training'))
 contexts=set()
 raw_keys=pa.array(list(train_key_map))
 for batch in pq.ParquetFile('/home/ri/Dev/CASMI/data/train.parquet').iter_batches(batch_size=65536,columns=['inchikey14','adduct','ionization_mode','instrument_type']):
  filtered=pa.Table.from_batches([batch]).filter(pc.is_in(batch.column(0),value_set=raw_keys))
  for t in filtered.to_pylist():contexts.add((train_key_map[t['inchikey14']],t['adduct'],t['ionization_mode'],instrument(t['instrument_type'] or '')))
 for r in rows:
  r['new_adduct_mode_instrument_context']=(r['scorer_key'],r['adduct'],r['ionization_mode'],r['instrument_type']) not in contexts
  r['in_train_structure']=bool(index[r['scorer_key']]);r['delta_kind']='new_spectrum_trained_structure' if r['in_train_structure'] else 'structure_without_train_spectrum'
 clean=[{c:r.get(c) for c in target.column_names} for r in rows]
 pq.write_table(pa.Table.from_pylist(clean,schema=target.schema),OUT/'external_delta.parquet')
 # Inferred engine constants and diagnostic threshold, validated against the supplied quality table.
 # max(0.02 Da,50 ppm) is consistent with all target statuses but is not uniquely identifiable.
 shifts={'[M+H]+':1.00727645217,'[M-H]-':-1.00727645217,'[M+Na]+':22.989220701,'[M+NH4]+':18.03382555318,'[M+K]+':38.9631581001,'[M]+':-0.0005485799,'[M-H2O+H]+':1.00727645217-18.01056468374,'[M-2H2O+H]+':1.00727645217-2*18.01056468374,'[M-H2O]+':-18.01056468374-0.0005485799,'[M+2Na-H]+':2*22.989220701-1.00727645217,'[M+Cl]-':34.9694012599}
 quality=[]
 for r in rows:
  q={k:r.get(k) for k in ['source','source_collection','record_id','scorer_key','spectrum_sha256','licence']};q['delta_row']=wanted[r['record_id']]
  a=r['adduct'];q['engine_adduct_recognised']=a in shifts
  if a in shifts:
   m=r['precursor_mz']-shifts[a];e=m-r['neutral_mono_mass'];q.update(derived_neutral_mass=m,neutral_mass_error_da=e,neutral_mass_error_ppm=e/r['neutral_mono_mass']*1e6)
  q['mass_check_status']='unrecognised_adduct' if a not in shifts else ('charged_input_not_checked' if r['formal_charge']!=0 else ('within_diagnostic_threshold' if abs(q['neutral_mass_error_da'])<=max(.02,r['neutral_mono_mass']*50e-6) else 'outside_diagnostic_threshold'))
  quality.append(q)
 for n,data in [('external_record_quality',quality),('external_scorer_sid_links',links)]:pq.write_table(pa.Table.from_pylist(data,schema=pq.read_schema(TARGET/(n+'.parquet'))),OUT/(n+'.parquet'))
 comparisons=[]
 for name,keys in [('external_delta',['source','record_id']),('external_record_quality',['source','record_id']),('external_scorer_sid_links',['scorer_key'])]:
  a=pq.read_table(TARGET/(name+'.parquet'));b=pq.read_table(OUT/(name+'.parquet'));lookup={tuple(r[k] for k in keys):r for r in a.to_pylist()}
  for c in a.column_names:
   pairs=[(r,lookup.get(tuple(r[k] for k in keys))) for r in b.to_pylist()];matched=[(r,t) for r,t in pairs if t]
   comparisons.append(dict(file=name,column=c,target_rows=len(a),rebuilt_rows=len(b),identifiers_matched=len(matched),equal=sum(eq(r[c],t[c]) for r,t in matched),rebuilt_null=sum(r[c] is None for r,t in matched)))
 with (OUT/'column_comparison.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(comparisons[0]));w.writeheader();w.writerows(comparisons)
 missing=[]
 rebuilt_ids={(r['source'],r['record_id']) for r in rows}
 for i,r in enumerate(reference):
  if r['source'] in {x['source'] for x in receipts if 'actual_sha256' in x}:status='present' if r['record_id'] in present else 'absent_from_downloaded_source'
  else:status='upstream_unavailable_not_testable'
  if status=='present' and (r['source'],r['record_id']) not in rebuilt_ids:status='present_but_not_rebuilt'
  if status!='present':missing.append(dict(delta_row=i,source=r['source'],source_collection=r['source_collection'],record_id=r['record_id'],status=status))
 with (OUT/'unmatched_rows.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=['delta_row','source','source_collection','record_id','status']);w.writeheader();w.writerows(missing)
 summary=dict(peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,rdkit=rdBase.rdkitVersion,rebuilt_rows=len(rows),source_ids_found=len(present),target_ids=len(wanted),errors=errors,limitations=['Identifier-guided reconstruction, not independent discovery/selection','Near-duplicate thresholds, peak matching and entropy definitions are not specified; training similarity scores not reconstructed for trained structures; context flags independently scanned from training metadata','Spectrum hash encoding unavailable; quality threshold max(0.02 Da,50 ppm) inferred, not documented or uniquely identifiable','SID candidates use mass within 1e-5 Da, verified scorer standardization and pool reachability','Only records from successfully downloaded sources can be tested'],base_sha256={p.name:hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in [base/'train_structs.parquet',base/'pool_meta.parquet']})
 CHEM_CACHE_PATH.write_text(json.dumps(CHEM_CACHE))
 (OUT/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
