"""Independent block-by-block replacement, generated synthetic input only."""
import nibabel as nib,numpy as np
import review
shape=(40,40,40);image=np.ones(shape,dtype=np.float32);pred=np.zeros(shape,dtype=bool);truth=pred.copy()
pred[8:24,8:24,8:24]=True;truth[12:28,8:24,8:24]=True;truth[30:34,30:34,30:34]=True
prob=np.where(pred,.8,.03).astype(np.float32);prob[24:32,8:24,8:24]=.45
im=nib.Nifti1Image(image,np.eye(4));universe,orders=review.rank(im,pred,prob,'SYNTHETIC');blocks=review.block_grid(shape);dims=tuple(s//8 for s in shape)
for policy,order in orders.items():
    for target in [5.12,10.24,20.48]:
        result=review.measure(pred,truth,order,blocks,.001,target,direct_check=True);budget=int(np.floor(target/.001));full,part=divmod(budget,512)
        mask=np.zeros(shape,dtype=bool)
        for ident in order[:full]:
            x,y,z=np.array(np.unravel_index(int(ident),dims))*8;mask[x:x+8,y:y+8,z:z+8]=True
        if part:
            start=np.array(np.unravel_index(int(order[full]),dims))*8;coords=np.indices((8,8,8)).reshape(3,-1).T+start
            for x,y,z in coords[:part]:mask[x,y,z]=True
        corrected=np.where(mask,truth,pred);den=int(corrected.sum()+truth.sum());score=2*int((corrected&truth).sum())/den if den else 1
        assert mask.sum()==budget and abs(score-result['dice'])<1e-12
print('PASS: six synthetic comparisons agree with independent rectangular replacement and exact physical budgets.')
