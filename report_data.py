"""Collects every number the report needs from the experiment outputs into outputs/report_data.json."""
import os, sys, json, platform
import numpy as np, pandas as pd, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.argv = ['x']
import improve2 as I          # changes the working directory to the repository
OUT = I.OUT
T = pd.read_csv(f'{OUT}/table_versions.csv'); S = pd.read_csv(f'{OUT}/table_significance.csv')
PS = pd.read_csv(f'{OUT}/table_per_seed.csv'); PC = pd.read_csv(f'{OUT}/table_per_class_recall.csv', index_col=0)
TM = json.load(open(f'{OUT}/timing.json')); chosen = json.load(open(f'{OUT}/chosen.json')); PLAN = json.load(open(f'{OUT}/plan.json')); SEEDS = PLAN['final_seeds']
Xtr, Ytr, Xva, Yva, Xte, Yte = I.data()

# training vs test accuracy (capacity / over-fitting evidence)
fit = []
for key in ('cnn', 'kan'):
    for ver, v in [('Original', 'base'), ('Improved v1', 'v1'), ('Improved v2', chosen[key])]:
        arch = set(filter(None, I.resolve(v)['arch'].split(','))); tr, te = [], []
        for s in SEEDS:
            m = I.build(key, arch); m.load_state_dict(torch.load(f'{OUT}/ckpt/{v}_{key}_seed{s}.pt')); m.to(I.DEV)
            tr.append(100 * I.evaluate(m, Xtr.to(I.DEV), Ytr.to(I.DEV))[0]['acc']); te.append(100 * I.evaluate(m, Xte.to(I.DEV), Yte.to(I.DEV))[0]['acc'])
        fit.append(dict(key=key, version=ver, train_acc=float(np.mean(tr)), test_acc=float(np.mean(te)), gap=float(np.mean(tr) - np.mean(te))))

# KAN input range relative to the spline grid (original Conv & KAN, seeds 0-2)
kr = []
for s in SEEDS:
    m = I.build('kan', set()); m.load_state_dict(torch.load(f'{OUT}/ckpt/base_kan_seed{s}.pt')); m.eval()
    with torch.no_grad(): z = m.flatten(m.maxpool(torch.relu(m.conv2(m.maxpool(torch.relu(m.conv1(Xte)))))))
    hi = m.kan1.grid[0, -1].item()
    kr.append(dict(zero=100 * (z == 0).float().mean().item(), inside=100 * ((z > 0) & (z <= 1)).float().mean().item(),
                   above1=100 * (z > 1).float().mean().item(), above_support=100 * (z > hi).float().mean().item(), max=z.max().item(), support_hi=hi))
kan_range = {k: float(np.mean([r[k] for r in kr])) for k in kr[0]}

# confusion pairs of the original models (Shirt mistakes)
yte = Yte.numpy(); CLS = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
shirt_conf = {}
for key in ('cnn', 'kan'):
    c = np.zeros(10)
    for s in SEEDS:
        p = np.load(f'{OUT}/runs/base_{key}_seed{s}_pred.npy'); c += np.bincount(p[yte == 6], minlength=10)
    c /= len(SEEDS); shirt_conf[key] = {CLS[i]: float(c[i]) for i in np.argsort(-c) if i != 6 and c[i] > 0}

run0 = json.load(open(f'{OUT}/runs/base_cnn_seed0.json'))
data = dict(versions=T.to_dict('records'), significance=S.to_dict('records'), per_seed=PS.to_dict('records'),
            per_class={c: PC[c].to_dict() for c in PC.columns}, timing=TM, fit=fit, kan_range=kan_range, shirt_conf=shirt_conf,
            seeds=SEEDS, chosen=chosen, env=dict(torch=run0['torch'], python=run0['python'], device=run0['device'], cpu_cores=os.cpu_count()),
            authors_cfg={k: {kk: (float(vv) if isinstance(vv, (int, float, np.floating)) else vv) for kk, vv in I.authors_cfg(k).items()} for k in ('cnn', 'kan')})
json.dump(data, open(f'{OUT}/report_data.json', 'w'), indent=1, default=float)
print(json.dumps(dict(fit=fit, kan_range=kan_range, shirt_conf=shirt_conf), indent=1))
