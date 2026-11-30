import argparse, csv, json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as p

LABEL = {'persistence':'Persistence','linear':'Linear','speed':'Mamba (speed)','calendar':'Mamba (speed + calendar)'}
COL = {'persistence':'#808080','linear':'#CF8200','speed':'#2364AA','calendar':'#087A50'}

def main():
    a=argparse.ArgumentParser(); a.add_argument('run'); a=a.parse_args()
    folder=Path(a.run); source=json.loads((folder/'results.json').read_text()); models=source['models']
    with (folder/'metrics.csv').open('w',newline='') as s:
        w=csv.writer(s); w.writerow(['model','lead_min','MAE','RMSE','valid_targets'])
        for key,r in models.items():
            for j in range(12): w.writerow([key,5*(j+1),r['mae'][j],r['rmse'][j],r['n'][j]])
    with (folder/'training.csv').open('w',newline='') as s:
        keys=['model','epoch','train_scaled_mae','val_mae','seconds']; w=csv.DictWriter(s,keys); w.writeheader()
        for key,r in models.items():
            for row in r['logs']: w.writerow(dict(model=key,**row))
    p.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.22})
    def finish(f,name): f.tight_layout(); f.savefig(folder/f'{name}.png',dpi=210,bbox_inches='tight',facecolor='white'); p.close(f)
    f, ax=p.subplots(figsize=(8,3.1)); x=list(range(5,61,5))
    for k,r in models.items(): ax.plot(x,r['mae'],marker='o',ms=3,color=COL[k],label=LABEL[k]);
    ax.set(xlabel='Forecast lead (minutes)',ylabel='Test MAE',xticks=[5,15,30,45,60]); ax.legend(ncol=2,frameon=False); finish(f,'horizons')
    f, ax=p.subplots(figsize=(8,3.1));
    for k,r in models.items():
        if r['logs']: ax.plot([v['epoch'] for v in r['logs']],[v['val_mae'] for v in r['logs']],marker='o',ms=4,color=COL[k],label=LABEL[k]);
    ax.set(xlabel='Epoch',ylabel='Validation MAE'); ax.legend(frameon=False); finish(f,'validation')
    first=next(iter(models.values()))['traces']; f, axes=p.subplots(1,len(first),figsize=(9,3.1),squeeze=False)
    for (origin,v),ax in zip(first.items(),axes[0]):
        ax.plot(list(range(-55,1,5)),v['history'],color='#909090',lw=1.5,label='Observed history'); ax.plot(x,v['actual'],color='#222222',lw=2,label='Actual');
        for k,r in models.items():
            ax.plot(x,r['traces'][origin]['pred'],color=COL[k],linestyle='--',lw=1.3,label=LABEL[k])
        ax.axvline(0,color='#CCCCCC'); ax.set(title=f"Sensor {v['id']} | {v['origin'][5:16]}",xlabel='Minutes from forecast origin');
    axes[0,0].set_ylabel('Speed (original units)'); h,l=axes[0,0].get_legend_handles_labels(); f.legend(h,l,ncol=3,loc='upper center',bbox_to_anchor=(.5,1.16),frameon=False); finish(f,'examples')
if __name__=='__main__': main()
