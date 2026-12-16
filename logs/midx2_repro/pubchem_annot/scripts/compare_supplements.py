from compare import *
if __name__=='__main__':
 r={name+'.npy':compare_one(name) for name in NAMES if name.startswith(('delta_','growth_'))}
 save(W/'supplement_early_comparison.json',r)
 for name,stat in r.items():log(name,stat)
 assert all(stat['rebuilt_shape']==stat['target_shape'] and stat['rebuilt_dtype']==stat['target_dtype'] for stat in r.values()),'supplement shape/schema mismatch'
