"""Explain source-only rows and compare release record coverage (read-only inputs)."""
import collections,json,pathlib,zipfile
from build_massbank import ROOT,fields,structure

def main():
 target=set((ROOT/'target_order.txt').read_text().splitlines());reports=[]
 for archive in sorted((ROOT/'downloads').glob('MassBank-data-*.zip')):
  try:z=zipfile.ZipFile(archive)
  except zipfile.BadZipFile:continue
  counts=collections.Counter();extras=[];ids=set();dates=collections.Counter();declarations=[]
  for n in z.namelist():
   if not n.endswith('.txt') or '/MSBNK-' not in n:continue
   sid=pathlib.PurePosixPath(n).stem;ids.add(sid)
   if sid in target:continue
   raw=z.read(n).decode();d,peaks=fields(raw);get=lambda k:d.get(k,[None])[0]
   smi,key=structure(get('CH$SMILES'))
   if not key:reason='structure_cannot_generate_InChIKey'
   elif get('LICENSE')=='CC BY-NC-ND':reason='CC BY-NC-ND'
   else:reason='additional_valid_record_in_release'
   institution=pathlib.PurePosixPath(n).parent.name
   counts[(institution,reason)]+=1
   extras.append(dict(spectrum_id=sid,institution=institution,reason=reason,date=get('DATE'),smiles=get('CH$SMILES'),license=get('LICENSE')))
  reports.append(dict(archive=archive.name,records=len(ids),matched=len(ids&target),missing=sorted(target-ids),extra=len(ids-target),extra_categories=[dict(institution=i,reason=r,count=c) for (i,r),c in sorted(counts.items())],extra_rows=extras))
  print(archive.name,len(ids),len(ids&target),'missing',len(target-ids),'extras',len(ids-target),counts,flush=True)
 (ROOT/'out/source_audit.json').write_text(json.dumps(reports,indent=2))
if __name__=='__main__':main()
