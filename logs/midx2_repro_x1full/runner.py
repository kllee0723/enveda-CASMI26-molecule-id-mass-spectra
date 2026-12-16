import os,sys,time,json,pathlib,traceback
r=pathlib.Path.cwd();sys.path.insert(0,str(r/'kit'));start=time.monotonic();deadline=start+10800

def status(stage,**kw):
 (r/'status.json').write_text(json.dumps(dict(pid=os.getpid(),stage=stage,time=time.time(),elapsed=time.monotonic()-start,**kw)))
try:
 import torch, numpy as np, pandas as pd, rdkit
 torch.set_num_threads(4);torch.set_num_interop_threads(1)
 torch.cuda.set_per_process_memory_fraction(10_500_000_000/torch.cuda.get_device_properties(0).total_memory,0)
 (r/'environment.json').write_text(json.dumps(dict(python=sys.version,torch=torch.__version__,rdkit=rdkit.__version__,numpy=np.__version__,pandas=pd.__version__,affinity=sorted(os.sched_getaffinity(0))),indent=2))
 import prepare,train
 cfg=json.loads((r/'config.json').read_text());prepare.ALIASES['smiles'].append('normalized_smiles')
 status('prepare')
 if not (r/'cache/data_audit.json').exists():prepare.prepare(cfg)
 status('training');data=train.Data(cfg)
 result=train.train_stage(data,cfg,r/'run',torch.device('cuda:0'),refit=True,epochs=210,deadline=deadline)
 result.update(elapsed_seconds=time.monotonic()-start,max_reserved_bytes=torch.cuda.max_memory_reserved(),max_allocated_bytes=torch.cuda.max_memory_allocated())
 (r/'run/training_result.json').write_text(json.dumps(result,indent=2));status('training_done');(r/'TRAINING_DONE').touch()
except BaseException:
 traceback.print_exc();status('failed');(r/'WATCHDOG_NEEDS_ATTENTION').write_text('Worker failed; see training.log. No restart: optimizer/RNG state is not saved by public kit.');sys.exit(1)
