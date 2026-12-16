import json,resource
from collections import Counter
from pathlib import Path
from download_sources import ROOT
resource.setrlimit(resource.RLIMIT_AS,(10*1024**3,10*1024**3))
out=[]
for p in sorted((ROOT/'downloads').glob('202*.json')):
 counts=Counter();merges=Counter()
 with p.open() as f:
  for line in f:
   if not line.strip():continue
   r=json.loads(line);counts['records']+=1;merges[str(r.get('merge_type'))]+=1
   if r.get('merge_type')=='ALL_MSN_TO_PSEUDO_MS2':counts['excluded_pseudo_ms2']+=1
   elif str(r.get('ms_level'))=='2':counts['explicit_ms2_before_other_screens']+=1
   else:counts['excluded_non_ms2']+=1
 out.append(dict(file=p.name,**counts,merge_types=dict(merges)))
(ROOT/'rebuilt/msnlib_audit.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
