import json
import time
import cupy as cp
import warp as wp
import numpy as np
from cylinder import run

run(steps=1)
cp.cuda.runtime.deviceSynchronize()
rows=[]
for n,k in [(96,0),(96,1),(96,6),(96,12),(192,6)]:
    t=time.perf_counter()
    row=run(n=n,iters=k,steps=30*n//96)
    cp.cuda.runtime.deviceSynchronize()
    row['seconds']=time.perf_counter()-t
    print(n,k,row['final_slip'],row['max_div'],row['seconds'])
    rows.append(row)
assert abs(rows[0]['final_slip']-1)<1e-5
assert rows[0]['final_slip']>rows[1]['final_slip']>rows[2]['final_slip']>rows[3]['final_slip']
assert all(r['max_div']<1e-5 and r['mean_u']>0.05 for r in rows)
with open('results/smoke.json','w') as f:
    json.dump(dict(device=wp.get_device().name,warp=wp.__version__,cupy=cp.__version__,numpy=np.__version__,rows=rows),f,indent=2)
