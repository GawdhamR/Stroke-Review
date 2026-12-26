from pathlib import Path
import argparse,csv
import nibabel as nib,numpy as np
import review
ap=argparse.ArgumentParser()
for name in ['image','prediction','probability','reference','output']:ap.add_argument('--'+name,required=True)
ap.add_argument('--case',default='USER_CASE',help='Exact public case alias used for deterministic geometry fallback.')
a=ap.parse_args();ims=[nib.load(getattr(a,k)) for k in ['image','prediction','probability','reference']]
assert all(x.shape==ims[0].shape and np.allclose(x.affine,ims[0].affine,atol=1e-4) for x in ims),'Inputs must have matching grid/affine.'
assert len(ims[0].shape)==3
image,pred,prob,truth=[np.asarray(x.dataobj) for x in ims]
assert all(np.isfinite(x).all() for x in [image,pred,prob,truth])
assert set(np.unique(pred))<={0,1} and set(np.unique(truth))<={0,1}
assert prob.min()>=0 and prob.max()<=1
universe,orders=review.rank(ims[0],pred>0,prob,a.case);blocks=review.block_grid(image.shape);ml=abs(np.linalg.det(ims[0].affine[:3,:3]))/1000
rows=[{'policy':policy,**review.measure(pred>0,truth>0,order,blocks,ml,target,direct_check=True)} for policy,order in orders.items() for target in [5.12,10.24,20.48]]
with Path(a.output).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print('Six exact-volume oracle comparisons verified and saved.')
