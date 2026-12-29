"""Original compact patch/tabular regressor and training-only preprocessing."""
import copy,hashlib,time
import numpy as np
import torch
from torch import nn
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

def soft_frequency_weights(y):
    bins=np.minimum((np.asarray(y)/50).astype(int),9)
    counts=np.bincount(bins,minlength=10)
    ref=np.median(counts[counts>0])
    w=np.clip(np.sqrt(ref/np.maximum(counts[bins],1)),.5,2.)
    return w/w.mean()

def cell_holdout(blocks,fraction=.12,seed=347):
    return np.array([int.from_bytes(hashlib.sha256(f'{seed}:{b}'.encode()).digest()[:8],'big')/2**64 < fraction for b in blocks])

class Residual(nn.Module):
    def __init__(self,width,dilation):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(width,width,3,padding=dilation,dilation=dilation,groups=width,bias=False),nn.GroupNorm(4,width),nn.SiLU(),nn.Conv2d(width,width,1),nn.GroupNorm(4,width))
    def forward(self,x):return torch.nn.functional.silu(x+self.net(x))

class PatchFusion(nn.Module):
    def __init__(self,channels,tabular,width=16):
        super().__init__()
        self.spatial=nn.Sequential(nn.Conv2d(channels,width,1),nn.GroupNorm(4,width),nn.SiLU(),Residual(width,1),Residual(width,2),Residual(width,3))
        self.tabular=nn.Sequential(nn.Linear(tabular,48),nn.SiLU(),nn.Dropout(.1))
        self.head=nn.Sequential(nn.Linear(width*2+48,64),nn.SiLU(),nn.Dropout(.1),nn.Linear(64,1))
    def forward(self,image,tab):
        x=self.spatial(image[:,:,5:20,5:20].contiguous(memory_format=torch.channels_last))
        central=x[:,:,6:9,6:9].mean(dim=(2,3))
        context=x.mean(dim=(2,3))
        return self.head(torch.cat([central,context,self.tabular(tab)],dim=1)).squeeze(1)

def image_statistics(images,indices):
    sums=np.zeros(images.shape[1]);squares=sums.copy();counts=sums.copy()
    for a in range(0,len(indices),128):
        x=np.asarray(images[indices[a:a+128]],dtype='float64')
        valid=np.isfinite(x);counts+=valid.sum(axis=(0,2,3))
        x=np.where(valid,x,0);sums+=x.sum(axis=(0,2,3));squares+=(x*x).sum(axis=(0,2,3))
    mu=sums/np.maximum(counts,1)
    sd=np.sqrt(np.maximum(squares/np.maximum(counts,1)-mu**2,1e-6))
    return mu.astype('float32'),sd.astype('float32')

def batch_images(images,ids,mu,sd,augment=False):
    x=np.asarray(images[ids],dtype='float32')
    x=(x-mu[None,:,None,None])/sd[None,:,None,None]
    x=np.clip(np.nan_to_num(x,nan=0.,posinf=0.,neginf=0.),-8,8)
    if augment:
        k=np.random.randint(4);x=np.rot90(x,k,axes=(2,3))
        if np.random.random()<.5:x=x[:,:,:,::-1]
    return torch.from_numpy(np.ascontiguousarray(x))

@torch.no_grad()
def predict(model,images,indices,tab,mu,sd,ymean):
    model.eval();out=[]
    for a in range(0,len(indices),256):
        ids=indices[a:a+256]
        pred=model(batch_images(images,ids,mu,sd),torch.as_tensor(tab[a:a+256],dtype=torch.float32))
        out.append(pred.numpy()*100+ymean)
    return np.maximum(0,np.concatenate(out))

def fit_cnn(frame,train_idx,predict_idx,images,features,epochs=24,seed=347,log=None,checkpoint_dir=None):
    torch.manual_seed(seed);np.random.seed(seed);torch.set_num_threads(4)
    # Inner stopping cells are excluded from gradient updates and preprocessing fits.
    inner=cell_holdout(frame.iloc[train_idx].block,.15,seed+19)
    tr=train_idx[~inner];stop=train_idx[inner]
    if min(len(tr),len(stop))<100:raise ValueError('Insufficient inner spatial holdout')
    imp=SimpleImputer(add_indicator=True);scale=StandardScaler()
    xt=scale.fit_transform(imp.fit_transform(frame.iloc[tr][features])).astype('float32')
    xs=scale.transform(imp.transform(frame.iloc[stop][features])).astype('float32')
    xp=scale.transform(imp.transform(frame.iloc[predict_idx][features])).astype('float32')
    image_ids=frame.cache_index.to_numpy()
    mu,sd=image_statistics(images,image_ids[tr]);ym=float(frame.iloc[tr].agb_mg_ha.mean())
    y=(frame.iloc[tr].agb_mg_ha.to_numpy()-ym)/100
    model=PatchFusion(images.shape[1],xt.shape[1]).to(memory_format=torch.channels_last)
    nn.init.zeros_(model.head[-1].weight);nn.init.zeros_(model.head[-1].bias)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    best=float('inf');state=None;best_epoch=0;history=[]
    for epoch in range(epochs):
        model.train();order=np.random.permutation(len(tr))
        for a in range(0,len(order),128):
            j=order[a:a+128]
            xx=batch_images(images,image_ids[tr[j]],mu,sd,True)
            target=torch.as_tensor(y[j],dtype=torch.float32)
            pred=model(xx,torch.as_tensor(xt[j]))
            loss=((pred-target)**2).mean()
            optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
        sp=predict(model,images,image_ids[stop],xs,mu,sd,ym)
        errors=[]
        for country in ['Austria','Greece']:
            m=frame.iloc[stop].region.to_numpy()==country
            if m.any():errors.append(np.sqrt(np.mean((sp[m]-frame.iloc[stop].agb_mg_ha.to_numpy()[m])**2)))
        score=float(np.mean(errors));history.append(score)
        if score<best:
            best=score;best_epoch=epoch+1;state=copy.deepcopy(model.state_dict())
        if log and ((epoch+1)%4==0):log(f'CNN epoch {epoch+1}: inner macro RMSE {score:.2f}, best {best:.2f}')
        if epoch+1-best_epoch>=7:break
    model.load_state_dict(state)
    ordinary=predict(model,images,image_ids[predict_idx],xp,mu,sd,ym)
    if checkpoint_dir is not None:
        from pathlib import Path
        import joblib
        dest=Path(checkpoint_dir);dest.mkdir(parents=True,exist_ok=True)
        torch.save(model.state_dict(),dest/"cnn_ordinary.pt")
        joblib.dump({"imputer":imp,"scaler":scale,"image_mean":mu,"image_std":sd,"target_mean":ym,"features":features,"tabular_dimensions":xt.shape[1],"channels":images.shape[1]},dest/"cnn_preprocessing.joblib")
    # Literature-inspired head-only balancing, kept as a separate candidate.
    for parameter in model.parameters():parameter.requires_grad=False
    for parameter in model.head.parameters():parameter.requires_grad=True
    optimizer=torch.optim.AdamW(model.head.parameters(),lr=.0003,weight_decay=.01)
    weights=soft_frequency_weights(frame.iloc[tr].agb_mg_ha)
    for epoch in range(4):
        model.train()
        order=np.random.permutation(len(tr))
        for a in range(0,len(tr),128):
            j=order[a:a+128]
            pred=model(batch_images(images,image_ids[tr[j]],mu,sd),torch.as_tensor(xt[j]))
            loss=(torch.as_tensor(weights[j],dtype=torch.float32)*(pred-torch.as_tensor(y[j],dtype=torch.float32))**2).mean()
            optimizer.zero_grad();loss.backward();optimizer.step()
    balanced=predict(model,images,image_ids[predict_idx],xp,mu,sd,ym)
    if checkpoint_dir is not None:
        torch.save(model.state_dict(),dest/"cnn_balanced.pt")
    info={'seed':seed,'inner_training_rows':len(tr),'inner_stopping_rows':len(stop),'best_epoch':best_epoch,'epochs_run':len(history),'inner_scores':history,'normalization_rows':len(tr),'architecture_parameters':sum(t.numel() for t in model.parameters())}
    return ordinary,balanced,info
