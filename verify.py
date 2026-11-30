import argparse, json
from pathlib import Path
import numpy as np
import torch
from train import Data, Forecast, evaluate

p=argparse.ArgumentParser(); p.add_argument('--data',required=True); p.add_argument('--run',default='run'); a=p.parse_args()
r=Path(a.run); report=json.loads((r/'results.json').read_text()); c=report['config']
torch.set_num_threads(c['threads']); torch.set_num_interop_threads(1)
d=Data(a.data,c['history']); assert d.meta==report['data'], 'Data fingerprint or splits differ'
for mode, reference in report['models'].items():
    m=None
    if mode!='persistence':
        m=Forecast(d.raw.shape[1],c['history'],c['patch'],c['width'],c['depth'],mode)
        m.load_state_dict(torch.load(r/f'{mode}.pt',weights_only=True,map_location='cpu'))
    metrics=evaluate(d,m,mode,d.splits[-1],c['batch'])
    assert metrics['n']==reference['n']
    for key in ['mae','rmse','mean_mae','mean_rmse']:
        np.testing.assert_allclose(metrics[key],reference[key],rtol=1e-5,atol=1e-6)
    print(mode, '12 step MAE/RMSE and target counts verified')
