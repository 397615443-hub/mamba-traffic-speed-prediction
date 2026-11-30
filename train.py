import argparse, hashlib, json, platform, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

class SelectiveBlock(nn.Module):
    def __init__(self, d, s=4):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.in_proj = nn.Linear(d, 2*d)
        self.conv = nn.Conv1d(d, d, 3, padding=2, groups=d)
        self.condition = nn.Linear(d, 8+2*s, bias=False)
        self.dt = nn.Linear(8, d)
        nn.init.constant_(self.dt.bias, -2.5)
        self.log_A = nn.Parameter(torch.arange(1,s+1).float().log().repeat(d,1))
        self.D = nn.Parameter(torch.ones(d))
        self.out = nn.Linear(d,d)
        self.s = s

    def forward(self, x):
        u, z = self.in_proj(self.norm(x)).chunk(2, -1)
        u = F.silu(self.conv(u.transpose(1,2))[..., :x.shape[1]].transpose(1,2))
        r,b,c = self.condition(u).split((8,self.s,self.s), -1)
        dt = F.softplus(self.dt(r))
        decay = torch.exp(-dt[...,None] * self.log_A.exp())
        drive = (dt*u)[...,None] * b.unsqueeze(-2)
        h = torch.zeros_like(drive[:,0])
        trajectory = []
        for a_t, v_t in zip(decay.unbind(1), drive.unbind(1)):
            h = a_t*h+v_t
            trajectory.append(h)
        y = (torch.stack(trajectory,1)*c.unsqueeze(-2)).sum(-1) + self.D*u
        return x+self.out(y*F.silu(z))

class Forecast(nn.Module):
    def __init__(self, n, history, patch, width, depth, mode):
        super().__init__()
        self.n, self.patch, self.mode = n, patch, mode
        self.local = nn.Linear(history,12, bias=False)
        nn.init.zeros_(self.local.weight)
        if mode != 'linear':
            self.embed = nn.Linear(patch*n+4,width)
            self.blocks = nn.Sequential(*[SelectiveBlock(width) for _ in range(depth)])
            self.readout = nn.Linear(width,12*n)
            self.future = nn.Linear(4,n,bias=False)
            nn.init.zeros_(self.readout.bias)

    def forward(self, speed, hist_time, future_time):
        local = speed[:,-1:] + self.local((speed-speed[:,-1:]).transpose(1,2)).transpose(1,2)
        if self.mode == 'linear': return local
        speed = speed.reshape(speed.shape[0],-1,self.patch*self.n)
        t = hist_time[:,self.patch-1::self.patch]
        x = self.embed(torch.cat((speed,t),-1))
        h = self.blocks(x)[:,-1]
        return local + self.readout(h).reshape(-1,12,self.n) + self.future(future_time)

class Data:
    def __init__(self, path, history):
        df = pd.read_hdf(path)
        self.raw = df.to_numpy(dtype='float32',copy=True)
        idx = pd.DatetimeIndex(df.index)
        assert idx.is_monotonic_increasing and (np.diff(idx.asi8)==300*10**9).all()
        self.dates, self.sensors = idx.astype(str).tolist(), list(map(str,df.columns))
        n=self.raw.shape[0]; cut=int(.7*n); test=int(.8*n)
        self.mask = np.isfinite(self.raw)&(self.raw>0)
        observed = np.where(self.mask,self.raw,np.nan)
        med = np.nanmedian(observed[:cut],axis=0)
        self.std = np.maximum(np.nanstd(observed[:cut],axis=0),.01).astype('float32')
        self.mean = np.nanmean(observed[:cut],axis=0).astype('float32')
        assert np.isfinite(self.mean).all() and np.isfinite(med).all()
        filled = pd.DataFrame(observed).ffill().fillna(pd.Series(med)).to_numpy(dtype='float32')
        self.x = torch.from_numpy((filled-self.mean)/self.std)
        self.y = torch.from_numpy(np.where(self.mask,(self.raw-self.mean)/self.std,0))
        self.m = torch.from_numpy(self.mask)
        day=np.asarray(idx.hour*60+idx.minute)/1440
        week=(np.asarray(idx.dayofweek)+day)/7
        self.t=torch.tensor(np.stack([np.sin(2*np.pi*day),np.cos(2*np.pi*day),np.sin(2*np.pi*week),np.cos(2*np.pi*week)],-1),dtype=torch.float32)
        self.splits = [np.arange(history-1,cut-12),np.arange(cut-1,test-12),np.arange(test-1,n-12)]
        self.h, self.f = torch.arange(1-history,1), torch.arange(1,13)
        self.meta=dict(shape=list(self.raw.shape),first=self.dates[0],last=self.dates[-1],cuts=[cut,test],cut_dates=[self.dates[cut],self.dates[test]], origins=list(map(len,self.splits)),zero=int((self.raw==0).sum()),invalid=int((~self.mask).sum()),sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())

    def batch(self, origin, calendar=False):
        origin=torch.as_tensor(origin); h=origin[:,None]+self.h; f=origin[:,None]+self.f
        ht, ft = self.t[h], self.t[f]
        if not calendar: ht,ft=torch.zeros_like(ht),torch.zeros_like(ft)
        return self.x[h],ht,ft,self.y[f],self.m[f]

def batches(indices, size):
    for i in range(0,len(indices),size): yield indices[i:i+size]

@torch.no_grad()
def evaluate(data, model, mode, origins, size, trace=None):
    if model is not None: model.eval()
    ae=np.zeros(12); se=ae.copy(); counts=np.zeros(12,dtype=np.int64)
    for part in batches(origins,size):
        x,ht,ft,y,mask=data.batch(part,mode=='calendar')
        z=x[:,-1:].expand_as(y) if model is None else model(x,ht,ft)
        err=((z-y).numpy()*data.std).astype('float64'); valid=mask.numpy()
        ae+=(abs(err)*valid).sum((0,2)); se+=((err**2)*valid).sum((0,2)); counts+=valid.sum((0,2))
        if trace is not None:
            for j,o in enumerate(part):
                if int(o) in trace:
                    k=trace[int(o)]['sensor']; trace[int(o)]['pred']=(z[j,:,k].numpy()*data.std[k]+data.mean[k]).tolist()
    return dict(mae=(ae/counts).tolist(),rmse=np.sqrt(se/counts).tolist(),n=counts.tolist(),mean_mae=float(ae.sum()/counts.sum()),mean_rmse=float(np.sqrt(se.sum()/counts.sum())))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',required=True); parser.add_argument('--out',default='run')
    parser.add_argument('--history',type=int,default=72); parser.add_argument('--patch',type=int,default=12)
    parser.add_argument('--width',type=int,default=96); parser.add_argument('--depth',type=int,default=2)
    parser.add_argument('--batch',type=int,default=128); parser.add_argument('--epochs',type=int,default=8)
    parser.add_argument('--linear-epochs',type=int,default=15); parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--seed',type=int,default=2026); parser.add_argument('--lr',type=float,default=.001)
    parser.add_argument('--modes',nargs='+',choices=['persistence','linear','speed','calendar'],default=['persistence','linear','speed','calendar'])
    args=parser.parse_args(); assert args.history%args.patch==0
    torch.set_num_threads(args.threads); torch.set_num_interop_threads(1)
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    d=Data(args.data,args.history)
    config=vars(args).copy(); config.pop('data'); config.pop('out')
    report=dict(config=config,data=d.meta,environment=dict(python=platform.python_version(),torch=str(torch.__version__),platform=platform.system(),processor=platform.processor(),numpy=np.__version__,pandas=pd.__version__),models={})
    def save(): (out/'results.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    test=d.splits[2]
    # Fixed origin offsets; keep only fully observed histories of future targets for plotting.
    cases={}
    for offset in (120,600):
        o=int(test[offset]); candidates=np.flatnonzero(d.mask[o-11:o+13].all(0)); k=int(candidates[0])
        cases[o]=dict(sensor=k,id=d.sensors[k],origin=d.dates[o],history=d.raw[o-11:o+1,k].tolist(),actual=d.raw[o+1:o+13,k].tolist())
    for mode in args.modes:
        torch.manual_seed(args.seed); rng=np.random.default_rng(args.seed)
        model=None if mode=='persistence' else Forecast(d.raw.shape[1],args.history,args.patch,args.width,args.depth,mode)
        logs=[]; best=float('inf'); best_epoch=None
        if model is not None:
            opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.0001)
            epochs=args.linear_epochs if mode=='linear' else args.epochs
            for ep in range(1,epochs+1):
                now=time.perf_counter(); model.train(); total=0.; count=0
                for part in batches(rng.permutation(d.splits[0]),args.batch):
                    x,ht,ft,y,m=d.batch(part,mode=='calendar'); opt.zero_grad()
                    z=model(x,ht,ft); g=(z-y).abs().masked_select(m); loss=g.mean()
                    loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
                    total+=float(g.detach().sum()); count+=g.numel()
                val=evaluate(d,model,mode,d.splits[1],args.batch)['mean_mae']
                log=dict(epoch=ep,train_scaled_mae=total/count,val_mae=val,seconds=time.perf_counter()-now)
                logs.append(log); print(mode,log,flush=True)
                if val<best:
                    best,best_epoch=val,ep
                    torch.save(model.state_dict(),out/f'{mode}.pt')
            model.load_state_dict(torch.load(out/f'{mode}.pt',weights_only=True))
        traces={o:case.copy() for o,case in cases.items()}
        now=time.perf_counter(); metrics=evaluate(d,model,mode,test,args.batch,traces)
        report['models'][mode]=dict(**metrics,params=sum(p.numel() for p in model.parameters()) if model else 0,best_epoch=best_epoch,logs=logs,test_seconds=time.perf_counter()-now,traces=traces)
        save(); print(mode,'TEST',[metrics['mae'][i] for i in (2,5,11)],flush=True)

if __name__=='__main__': main()
