"""Aggregate all runs: comparison tables (CSV), significance tests and figures."""
import os, json, glob, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import confusion_matrix
OUT = os.path.abspath(os.environ.get('OUT_DIR', 'outputs')); REPO = os.path.abspath(os.environ.get('REPO_DIR', 'Convolutional-KANs'))
os.makedirs(f'{OUT}/figs', exist_ok=True)
CLS = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
NAME = {'cnn': 'CNN (Medium, more convs)', 'kan': 'Conv & KAN (Medium, gs=10)'}
yte = np.fromfile(f'{REPO}/data/FashionMNIST/raw/t10k-labels-idx1-ubyte', dtype=np.uint8, offset=8)
cfg = json.load(open(f'{OUT}/plan.json')); chosen = json.load(open(f'{OUT}/chosen.json'))
SEEDS = cfg['final_seeds']
VERS = lambda key: [('Original', 'base'), ('Original, 30 epochs', 'base30'), ('Improved v1', 'v1'), ('Improved v2', chosen[key])]

def load(v, k, seeds):
    return [json.load(open(f'{OUT}/runs/{v}_{k}_seed{s}.json')) for s in seeds]

rows, pcs, per_seed, acc_by = [], {}, [], {}
for key in ('cnn', 'kan'):
    for ver, v in VERS(key):
        R = load(v, key, SEEDS)
        f = lambda g: np.array([g(r) for r in R]) * 100
        tb = lambda m: f(lambda r: r['test_at_best_val'][m])
        preds = [np.load(f'{OUT}/runs/{v}_{key}_seed{r["seed"]}_pred.npy') for r in R]
        rec = np.array([[((p == yte) & (yte == c)).sum() / (yte == c).sum() for c in range(10)] for p in preds]) * 100
        pcs[(key, ver)] = rec.mean(0); acc_by[(key, ver)] = tb('acc')
        rows.append(dict(key=key, Model=NAME[key], Version=ver, Variant=v, Params=R[0]['params'],
                         Acc=tb('acc').mean(), Acc_sd=tb('acc').std(ddof=1), Prec=tb('prec').mean(), Rec=tb('rec').mean(), F1=tb('f1').mean(), F1_sd=tb('f1').std(ddof=1),
                         Acc_last=f(lambda r: r['test_last_epoch']['acc']).mean(), Acc_last_sd=f(lambda r: r['test_last_epoch']['acc']).std(ddof=1),
                         Shirt_recall=rec[:, 6].mean(), Shirt_recall_sd=rec[:, 6].std(ddof=1), Val_acc=f(lambda r: r['best_val_acc']).mean(),
                         Epochs=R[0]['cfg']['epochs'], LR=R[0]['cfg']['lr'], Cosine=R[0]['cfg']['cosine'], Best_epoch=np.mean([r['best_val_epoch'] for r in R]),
                         Run_sec_epoch_median=np.mean([np.median(r['hist']['train_sec']) for r in R]),   # as run; median epoch is robust to pauses (system sleep)
                         Devices=' + '.join(sorted({r['device'].split(' (')[0] for r in R})),
                         Final_train_loss=np.mean([r['hist']['train_loss'][-1] for r in R])))
        for r in R:
            per_seed.append(dict(Model=NAME[key], Version=ver, Seed=r['seed'], Acc=100 * r['test_at_best_val']['acc'], F1=100 * r['test_at_best_val']['f1'],
                                 Last=100 * r['test_last_epoch']['acc'], BestEpoch=r['best_val_epoch']))
T = pd.DataFrame(rows); T.to_csv(f'{OUT}/table_versions.csv', index=False)
pd.DataFrame(per_seed).to_csv(f'{OUT}/table_per_seed.csv', index=False)
pd.DataFrame({f'{NAME[k]} | {v}': x for (k, v), x in pcs.items()}, index=CLS).round(2).to_csv(f'{OUT}/table_per_class_recall.csv')

# paired t-tests over the final seeds (same seed = same initialisation stream and data order)
S = []
for key in ('cnn', 'kan'):
    for a, b in [('Improved v2', 'Original'), ('Improved v2', 'Improved v1'), ('Improved v1', 'Original'), ('Improved v1', 'Original, 30 epochs'), ('Original, 30 epochs', 'Original')]:
        x, y = acc_by[(key, a)], acc_by[(key, b)]; t = stats.ttest_rel(x, y)
        S.append(dict(Model=NAME[key], Comparison=f'{a} vs {b}', Mean_diff=(x - y).mean(), Wins=f'{int((x > y).sum())}/{len(x)}', p_paired=t.pvalue))
pd.DataFrame(S).to_csv(f'{OUT}/table_significance.csv', index=False)

print(T.drop(columns=['key']).round(2).T.to_string()); print(); print(pd.DataFrame(S).round(4).to_string())

# ---------------------------------------------------------------- figures
COL = {'Original': '#8c96a3', 'Original, 30 epochs': '#c2b59b', 'Improved v1': '#7fb3e0', 'Improved v2': '#1f5fa8'}
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for a, key in zip(ax, ('cnn', 'kan')):
    for ver, v in [VERS(key)[0], VERS(key)[2], VERS(key)[3]]:
        for i, r in enumerate(load(v, key, SEEDS)):
            a.plot(range(1, len(r['hist']['val']) + 1), [100 * h['acc'] for h in r['hist']['val']], color=COL[ver], alpha=.75, lw=1.1, label=ver if i == 0 else None)
    a.set_title(NAME[key]); a.set_xlabel('epoch'); a.set_ylabel('validation accuracy (%)'); a.set_ylim(84, 96); a.grid(alpha=.3); a.legend()
plt.tight_layout(); plt.savefig(f'{OUT}/figs/val_curves.png', dpi=140); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(12, 4.2)); labs = ['Accuracy', 'Macro-F1', 'Last-epoch acc.']; x = np.arange(3); w = .2
for a, key in zip(ax, ('cnn', 'kan')):
    lo = 100
    for j, (ver, v) in enumerate(VERS(key)):
        r = T[(T.key == key) & (T.Version == ver)].iloc[0]; vals = [r.Acc, r.F1, r.Acc_last]; lo = min(lo, min(vals))
        a.bar(x + (j - 1.5) * w, vals, w, yerr=[r.Acc_sd, r.F1_sd, r.Acc_last_sd], capsize=3, color=COL[ver], label=ver)
    a.set_xticks(x); a.set_xticklabels(labs); a.set_ylim(np.floor(lo) - 1.5, np.ceil(T[T.key == key].Acc.max()) + 1); a.set_ylabel('% (mean ± sd over seeds)')
    a.set_title(NAME[key]); a.grid(axis='y', alpha=.3); a.legend(fontsize=8, loc='lower right')
plt.tight_layout(); plt.savefig(f'{OUT}/figs/versions_comparison.png', dpi=140); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(12, 3.9), sharey=True); x = np.arange(10); w = .38
for a, key in zip(ax, ('cnn', 'kan')):
    for j, ver in enumerate(['Original', 'Improved v2']):
        a.bar(x + (j - .5) * w, pcs[(key, ver)], w, color=COL[ver], label=ver)
    a.set_xticks(x); a.set_xticklabels(CLS, rotation=40, ha='right', fontsize=8); a.set_ylim(50, 100); a.set_title(NAME[key]); a.grid(axis='y', alpha=.3); a.legend(fontsize=8)
ax[0].set_ylabel('recall (%), mean over seeds')
plt.tight_layout(); plt.savefig(f'{OUT}/figs/per_class_recall.png', dpi=140); plt.close()

p = np.load(f'{OUT}/runs/{chosen["kan"]}_kan_seed{SEEDS[0]}_pred.npy'); cm = confusion_matrix(yte, p)
fig, ax = plt.subplots(figsize=(6.2, 5.4)); ax.imshow(cm, cmap='Blues')
for i in range(10):
    for j in range(10): ax.text(j, i, cm[i, j], ha='center', va='center', fontsize=7, color='white' if cm[i, j] > 500 else 'black')
ax.set_xticks(range(10)); ax.set_yticks(range(10)); ax.set_xticklabels(CLS, rotation=60, ha='right', fontsize=7); ax.set_yticklabels(CLS, fontsize=7)
ax.set_xlabel('predicted'); ax.set_ylabel('true'); ax.set_title(f'Improved v2 Conv & KAN, seed {SEEDS[0]}')
plt.tight_layout(); plt.savefig(f'{OUT}/figs/confusion_v2_kan.png', dpi=140); plt.close()
print('figures written')
