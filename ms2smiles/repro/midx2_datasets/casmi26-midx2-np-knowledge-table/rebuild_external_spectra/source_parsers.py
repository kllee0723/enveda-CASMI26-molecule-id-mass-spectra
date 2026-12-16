"""Streaming JSON and independent field normalization for public source records."""
import json,re,math

def records(f):
 decoder=json.JSONDecoder();buf='';eof=False
 while True:
  buf=buf.lstrip(' \r\n\t,[]')
  if not buf and eof:return
  try:
   obj,end=decoder.raw_decode(buf)
  except json.JSONDecodeError:
   chunk=f.read(1024*1024)
   if not chunk:
    if buf.strip():raise
    return
   buf+=chunk;continue
  yield obj;buf=buf[end:]

def instrument(s):
 u=s.upper()
 if any(t in u for t in ['ORBITRAP','QFT','EXACTIVE']):return 'Orbitrap'
 if any(t in u for t in ['QTOF','Q-TOF','Q-TOF','Q TOF']):return 'QTOF'
 if any(t in u for t in ['QQQ','-QQ','TRIPLE']):return 'Triple quadrupole'
 if 'ION TRAP' in u or 'IONTRAP' in u or 'ITFT' in u:return 'Ion trap'
 if 'TOF' in u:return 'TOF'
 return 'unknown'
def collision(ce):
 ce=str(ce or '');nums=re.findall(r'\d+(?:\.\d+)?',ce);v=float(nums[0]) if len(nums)==1 else None
 unit='eV' if 'ev' in ce.lower() else ('NCE' if '%' in ce or 'nce' in ce.lower() else 'unspecified')
 return dict(collision_energy_orig=ce,collision_energy_value=v,collision_energy_units=unit,collision_energy_ev=v if unit=='eV' else None)
def peaks(p):
 p=sorted((float(m),float(i)) for m,i in p if math.isfinite(float(m)) and math.isfinite(float(i)) and float(m)>0 and float(i)>0);mx=max(i for m,i in p)
 return dict(ms2_mzs=[m for m,i in p],ms2_normalized_intensities=[i/mx for m,i in p])
def adduct(a,mode):
 a=a.strip().replace(' ','')
 if a in ('M+H','[M+H]+'):return '[M+H]+'
 if a in ('M-H','[M-H]-'):return '[M-H]-'
 if a in ('M+H-H2O','[M+H-H2O]+'):return '[M-H2O+H]+'
 if a in ('M+H-2H2O','[M+H-2H2O]+'):return '[M-2H2O+H]+'
 if a in ('M+K','M+Na','M+NH4'):return '['+a+']+'
 if a.startswith('['):return a
 if a.startswith('M'):return '['+a.rstrip('+-')+']'+('-' if mode=='negative' else '+')
 return a or 'unknown'
def gnps(d,receipt,chemistry):
 # Explicit direct collections only; reject suspect/propagated and known restricted imports.
 text=' '.join(str(d.get(k,'')) for k in ['Compound_Name','PI','Data_Collector','library_membership','Compound_Source'])
 if re.search(r'\b(NIST|METLIN|HMDB|suspect|propagated)\b',text,re.I):return None
 if str(d.get('ms_level','2'))!='2':return None
 s=d.get('Smiles','');s=s if s and s not in ['N/A','NA'] else d.get('INCHI','')
 rid=d.get('spectrum_id',d.get('SpectrumID'));mode=d.get('Ion_Mode','').lower();ins=d.get('Instrument','')+'; '+d.get('Ion_Source','')
 r=dict(record_id=rid,source='GNPS',source_collection=d.get('library_membership',receipt['collection']),source_version=receipt['source_version'] if receipt['status']=='match' else 'live-export-'+receipt['attempt_utc'][:10],source_url='https://gnps.ucsd.edu/ProteoSAFe/gnpslibraryspectrum.jsp?SpectrumID='+rid,record_date=d.get('create_time',''),download_sha256=receipt['actual_sha256'],licence='CC0 1.0',licence_basis='GNPS direct contribution default CC0',authors='; '.join(str(d.get(k,'')) for k in ['PI','Data_Collector','submit_user']),copyright='',publication=str(d.get('Pubmed_ID','')),name=d.get('Compound_Name',''),original_inchikey=d.get('InChIKey_smiles',d.get('InChIKey_inchi','')),original_formula=d.get('Formula_smiles',d.get('Formula_inchi','')),structure_input=s,precursor_mz=float(d['Precursor_MZ']),adduct_orig=d.get('Adduct',''),ionization_mode=mode,instrument_orig=ins,instrument_type=instrument(ins),provenance_text=json.dumps({k:v for k,v in d.items() if k!='peaks_json'},sort_keys=True))
 r['adduct']=adduct(r['adduct_orig'],mode);r.update(chemistry(s));r.update(collision(d.get('Collision_Energy','')));r.update(peaks(json.loads(d['peaks_json'])))
 return r

def mona(d,receipt,chemistry):
 def metadata(items):
  out={}
  for m in items:out[m['name'].lower()]=str(m.get('value',''))
  return out
 md=metadata(d.get('metaData',[]));c=d['compound'][0];cm=metadata(c.get('metaData',[]));lib=d.get('library',{});sub=d.get('submitter',{})
 lic=md.get('license',md.get('licence','CC BY 4.0'));norm=lic.upper().replace('-',' ')
 if not ('CC0' in norm or 'CC BY' in norm) or re.search(r'\b(NC|SA)\b',norm):return None
 if re.search(r'\b(NIST|METLIN|HMDB)\b',json.dumps(lib),re.I):return None
 if not (md.get('ms level','MS2').upper().startswith('MS2') or md.get('ms level')=='2'):return None
 rid=d['id'];s=cm.get('smiles') or c.get('inchi','');ins=md.get('instrument type','')+'; '+md.get('instrument','');mode=md.get('ionization mode','').lower()
 r=dict(record_id=rid,source='MoNA',source_collection=lib.get('library') or md.get('origin') or 'MoNA',source_version=receipt['source_version'],source_url='https://mona.fiehnlab.ucdavis.edu/spectra/display/'+rid,record_date=str(d.get('dateCreated','')),download_sha256=receipt['actual_sha256'],licence=lic,licence_basis='explicit record' if 'license' in md or 'licence' in md else 'MoNA content default CC BY 4.0',authors=md.get('author','')+'; '+' '.join(sub.get(k,'') for k in ['firstName','lastName','institution']),copyright=md.get('copyright',''),publication=md.get('publication',''),name='; '.join(n['name'] for n in c.get('names',[])),original_inchikey=c.get('inchiKey',cm.get('inchikey','')),original_formula=cm.get('molecular formula',''),structure_input=s,precursor_mz=float(md['precursor m/z']),adduct_orig=md.get('precursor type',''),ionization_mode=mode,instrument_orig=ins,instrument_type=instrument(ins),provenance_text=json.dumps(dict(library=lib,metadata=md,metadata_units={m['name'].lower():m['unit'] for m in d.get('metaData',[]) if m.get('unit')},submitter=sub,tags=d.get('tags',[])),sort_keys=True))
 r['adduct']=adduct(r['adduct_orig'],mode);r.update(chemistry(s));r.update(collision(md.get('collision energy','')));r.update(peaks([pair.split(':') for pair in d['spectrum'].split()]))
 return r
