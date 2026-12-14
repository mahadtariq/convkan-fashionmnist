"""Figures for the Journal of Imaging manuscript, drawn from the saved experiment outputs (no retraining).
Run from the repository root:  python paper/paper_figs.py"""
import os, sys, json
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); FIG = os.path.join(LAB, 'paper', 'figs'); os.makedirs(FIG, exist_ok=True)
sys.path.insert(0, LAB); sys.argv = ['x']; os.environ.setdefault('OUT_DIR', os.path.join(LAB, 'outputs')); os.environ.setdefault('REPO_DIR', os.path.join(LAB, 'Convolutional-KANs'))
import torch, improve2 as I
OUT = I.OUT; D = json.load(open(f'{OUT}/report_data.json')); SEEDS = D['seeds']; V2 = D['chosen']['kan']
CLS = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
NAME = {'cnn': 'CNN (Medium, more convs)', 'kan': 'Conv & KAN (Medium, gs = 10)'}
VERS = [('Original', 'base'), ('Original, 30 epochs', 'base30'), ('Improved v1', 'v1'), ('Improved v2', V2)]
COL = {'Original': '#8a939e', 'Original, 30 epochs': '#c4b49a', 'Improved v1': '#7fb2e0', 'Improved v2': '#1f5fa8'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.titlesize': 10, 'axes.spines.top': False, 'axes.spines.right': False})
run = lambda v, k, s: json.load(open(f'{OUT}/runs/{v}_{k}_seed{s}.json'))
save = lambda f, n: (f.savefig(f'{FIG}/{n}.png', dpi=300, bbox_inches='tight'), plt.close(f), print('saved', n))

# Figure 1: architectures --------------------------------------------------------------------------------------------
def box(ax, x, y, w, h, text, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.08', fc=fc, ec='#333', lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=6.1, linespacing=1.15)
def row(ax, y, label, blocks):
    ax.text(0.05, y + 0.92, label, ha='left', va='bottom', fontsize=7.6, fontweight='bold')
    x = 0.05
    for i, (t, w, c) in enumerate(blocks):
        box(ax, x, y, w, 0.8, t, c)
        if i < len(blocks) - 1: ax.annotate('', (x + w + 0.22, y + 0.4), (x + w + 0.03, y + 0.4), arrowprops=dict(arrowstyle='-|>', lw=0.8, color='#333'))
        x += w + 0.25
conv, pool, head, norm = '#dbe8f6', '#eeeeee', '#f8e1c8', '#e3f1dc'
f, ax = plt.subplots(figsize=(7.2, 3.6)); ax.set_xlim(0, 13.2); ax.set_ylim(0, 5.9); ax.axis('off')
row(ax, 4.1, '(a) CNN (Medium, more convs) [1]: 6,930 parameters', [('Input\n1×28×28', 1.0, pool), ('Conv 3×3 (10)\nReLU + MaxPool', 2.0, conv), ('Conv 3×3 (20)\nReLU + MaxPool', 2.0, conv), ('Flatten\n500', 0.9, pool), ('Linear\n500→10', 1.1, head)])
row(ax, 2.15, '(b) Conv & KAN (Medium, gs = 10) [1]: 38,010 parameters', [('Input\n1×28×28', 1.0, pool), ('Conv 3×3 (5)\nReLU + MaxPool', 2.0, conv), ('Conv 3×3 (10)\nReLU + MaxPool', 2.0, conv), ('Flatten\n250', 0.9, pool), ('KANLinear\n250→10', 1.2, head)])
row(ax, 0.2, '(c) Improved v2 (this work): 288,170 (CNN) / 306,336 (Conv & KAN) parameters', [('Input\n1×28×28', 1.0, pool), ('2 × Conv 3×3 (32)\n+ BN + ReLU\n+ MaxPool', 1.95, conv), ('2 × Conv 3×3 (64)\n+ BN + ReLU\n+ MaxPool', 1.95, conv), ('2 × Conv 3×3 (128)\n+ BN + ReLU\n+ MaxPool', 2.05, conv),
                                                ('Global avg.\npool +\nDropout 0.3', 1.25, pool), ('CNN: Linear 128→10\nConv & KAN: BN1d\n+ sigmoid +\nKANLinear 128→10', 2.2, head)])
save(f, 'fig1_architectures')

# Figure 2: test accuracy of every version ---------------------------------------------------------------------------
f, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
for ax, k in zip(axs, ('cnn', 'kan')):
    for i, (lab, v) in enumerate(VERS):
        a = [100 * run(v, k, s)['test_at_best_val']['acc'] for s in SEEDS]
        ax.bar(i, np.mean(a), yerr=np.std(a, ddof=1), color=COL[lab], capsize=3, width=0.7, edgecolor='#333', lw=0.5)
        ax.scatter([i] * 3 + np.array([-0.12, 0, 0.12]), a, s=9, color='k', zorder=3)
        ax.text(i, np.mean(a) + np.std(a, ddof=1) + 0.25, f'{np.mean(a):.2f}', ha='center', fontsize=7.5)
    ax.set_xticks(range(4)); ax.set_xticklabels([l.replace(', ', ',\n').replace('Improved ', 'Improved\n') for l, _ in VERS], fontsize=7.5)
    ax.set_ylim(85, 96); ax.set_title(NAME[k]); ax.grid(axis='y', alpha=.3)
axs[0].set_ylabel('Test accuracy (%)')
save(f, 'fig2_accuracy_versions')

# Figure 3: validation accuracy per epoch ----------------------------------------------------------------------------
va = lambda h: [100 * (x['acc'] if isinstance(x, dict) else x) for x in h['val']]
f, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
for ax, k in zip(axs, ('cnn', 'kan')):
    for lab, v in VERS:
        for j, s in enumerate(SEEDS):
            y = va(run(v, k, s)['hist']); ax.plot(range(1, len(y) + 1), y, color=COL[lab], lw=0.9, alpha=.9, label=lab if j == 0 else None)
    ax.set_title(NAME[k]); ax.set_xlabel('Epoch'); ax.set_ylim(84, 96); ax.grid(alpha=.3)
axs[0].set_ylabel('Validation accuracy (%)'); axs[1].legend(fontsize=7, loc='lower right')
save(f, 'fig3_validation_curves')

# Figure 4: inputs of the KAN layer relative to the spline grid ------------------------------------------------------
Xtr, Ytr, Xva, Yva, Xte, Yte = I.data()
m = I.build('kan', set()); m.load_state_dict(torch.load(f'{OUT}/ckpt/base_kan_seed0.pt', map_location='cpu')); m.eval()
with torch.no_grad(): z0 = m.flatten(m.maxpool(torch.relu(m.conv2(m.maxpool(torch.relu(m.conv1(Xte))))))).flatten().numpy()
hi = m.kan1.grid[0, -1].item(); lo = m.kan1.grid[0, 0].item()
arch = set(filter(None, I.resolve(V2)['arch'].split(','))); m2 = I.build('kan', arch); m2.load_state_dict(torch.load(f'{OUT}/ckpt/{V2}_kan_seed0.pt', map_location='cpu')); m2.eval()
with torch.no_grad(): z2 = m2.head[0](m2.features(Xte[:5000])).flatten().numpy()
f, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
for ax, z, t in ((axs[0], z0, 'Original Conv & KAN (seed 0)'), (axs[1], z2, 'Improved v2 Conv & KAN (seed 0)')):
    ax.hist(z, bins=np.linspace(min(z.min(), lo) - .05, max(z.max(), hi) + .05, 90), color='#1f5fa8', alpha=.85, log=True)
    ax.axvspan(0, 1, color='#3a9d23', alpha=.12, label='grid range [0, 1]'); ax.axvline(hi, color='#c0392b', ls='--', lw=1, label=f'end of spline support ({hi:.1f})')
    ax.axvline(lo, color='#c0392b', ls='--', lw=1); ax.set_title(t); ax.set_xlabel('Input value of the KAN layer')
    ax.text(.97, .95, f'in (0, 1]: {100 * np.mean((z > 0) & (z <= 1)):.1f} %\nexactly 0: {100 * np.mean(z == 0):.1f} %\n> {hi:.1f}: {100 * np.mean(z > hi):.1f} %', transform=ax.transAxes, ha='right', va='top', fontsize=7.5,
            bbox=dict(fc='white', ec='#ccc'))
axs[0].set_ylabel('Count (log scale)')
for ax in axs: ax.set_ylim(top=ax.get_ylim()[1] * 60)
f.legend(*axs[0].get_legend_handles_labels(), fontsize=7.5, loc='lower center', bbox_to_anchor=(0.5, -0.08), ncol=2); f.subplots_adjust(bottom=0.25)
save(f, 'fig4_kan_input_range')
json.dump(dict(orig=dict(inside=float(100 * np.mean((z0 > 0) & (z0 <= 1))), zero=float(100 * np.mean(z0 == 0)), above=float(100 * np.mean(z0 > hi)), max=float(z0.max())),
               v2=dict(inside=float(100 * np.mean((z2 > 0) & (z2 <= 1))), min=float(z2.min()), max=float(z2.max())), grid=[lo, hi]), open(f'{FIG}/fig4_numbers.json', 'w'), indent=1)

# Figure 5: per-class recall -----------------------------------------------------------------------------------------
f, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True); w = 0.38
for ax, k in zip(axs, ('cnn', 'kan')):
    for j, (lab, v) in enumerate([('Original', 'base'), ('Improved v2', V2)]):
        r = D['per_class'][f'{NAME[k].replace(" = ", "=")} | {lab}']; ax.bar(np.arange(10) + (j - .5) * w, [r[c] for c in CLS], w, color=COL[lab], label=lab)
    ax.set_xticks(range(10)); ax.set_xticklabels(CLS, rotation=40, ha='right', fontsize=7.5); ax.set_ylim(50, 100); ax.set_title(NAME[k]); ax.grid(axis='y', alpha=.3)
axs[0].set_ylabel('Recall (%), mean of 3 seeds'); axs[1].legend(fontsize=7.5, loc='upper center', bbox_to_anchor=(-0.05, -0.32), ncol=2)
save(f, 'fig5_per_class_recall')

# Figure 6: confusion matrices of Conv & KAN, original vs improved (row-normalised, summed over seeds) -----------------
yte = Yte.numpy(); f, axs = plt.subplots(1, 2, figsize=(7.2, 3.5), sharey=True); f.subplots_adjust(wspace=0.08)
for ax, (lab, v) in zip(axs, [('Original', 'base'), ('Improved v2', V2)]):
    C = np.zeros((10, 10))
    for s in SEEDS: np.add.at(C, (yte, np.load(f'{OUT}/runs/{v}_kan_seed{s}_pred.npy')), 1)
    C = 100 * C / C.sum(1, keepdims=True); ax.imshow(C, cmap='Blues', vmin=0, vmax=100)
    for i in range(10):
        for j in range(10):
            if round(C[i, j]) >= 1: ax.text(j, i, f'{C[i, j]:.0f}', ha='center', va='center', fontsize=6, color='white' if C[i, j] > 55 else 'black')
    ax.set_xticks(range(10)); ax.set_yticks(range(10)); ax.tick_params(axis='y', labelleft=ax is axs[0]); ax.set_xticklabels(CLS, rotation=60, ha='right', fontsize=6.5); ax.set_yticklabels(CLS, fontsize=6.5)
    ax.set_title(f'Conv & KAN, {lab.lower()}'); ax.set_xlabel('Predicted class')
axs[0].set_ylabel('True class')
save(f, 'fig6_confusion_kan')
