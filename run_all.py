"""Runs every experiment of the lab project. All versions use the same data split, seeds and evaluation protocol.

Versions (both models: CNN (Medium, more convs) and Conv & KAN (Medium, gs = 10)):
  base   = Original model, authors' recipe (20 / 13 epochs, constant LR)
  base30 = Original model trained for 30 epochs (equal-budget control for v1)
  v1     = Improvement v1: BatchNorm after each convolution + cosine LR, 30 epochs (< 1 % more parameters)
  V2     = Improvement v2: deeper feature extractor (DeepConvNet) + shift / flip / erasing augmentation + cosine LR, 60 epochs.
           The recipe is fixed in advance from standard practice (no tuning on the test set); the Conv & KAN version keeps
           the authors' KAN classifier as its head.
Runs whose results already exist are loaded instead of retrained, and their results are printed.
"""
import os, sys, json, subprocess
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(os.environ.get('OUT_DIR', 'outputs')); os.makedirs(f'{OUT}/logs', exist_ok=True); os.makedirs(f'{OUT}/runs', exist_ok=True)
WORKERS = int(os.environ.get('WORKERS', '3'))
SEEDS, V2 = [0, 1, 2], 'v1_deep_aug2_flip_er_ep60'
json.dump(dict(final_seeds=SEEDS, v2=V2), open(f'{OUT}/plan.json', 'w')); json.dump({'cnn': V2, 'kan': V2}, open(f'{OUT}/chosen.json', 'w'))


def summary(tag, note):
    j = json.load(open(f'{OUT}/runs/{tag}.json')); h = j['hist']['train_sec']
    return f"val {100*j['best_val_acc']:.2f}  test {100*j['test_at_best_val']['acc']:.2f}  (best epoch {j['best_val_epoch']}/{len(h)}, {note})"


def run(job):
    variant, seed, key = job; tag = f'{variant}_{key}_seed{seed}'
    if os.path.exists(f'{OUT}/runs/{tag}.json'): return tag, summary(tag, 'trained earlier, loaded')
    with open(f'{OUT}/logs/{tag}.log', 'w') as log:
        p = subprocess.run([sys.executable, '-I', os.path.join(HERE, 'improve2.py'), variant, str(seed), key], stdout=log, stderr=subprocess.STDOUT, env=os.environ)
    if p.returncode: return tag, f'FAILED (see logs/{tag}.log)'
    return tag, summary(tag, 'trained now')


# deep runs first (longest), then the small models fill the remaining workers
jobs = [(V2, s, k) for s in SEEDS for k in ('cnn', 'kan')] + [(v, s, k) for v in ('base', 'base30', 'v1') for s in SEEDS for k in ('cnn', 'kan')]
with ThreadPoolExecutor(WORKERS) as ex:
    for tag, status in ex.map(run, jobs):
        print(f'{tag:42s} {status}', flush=True)
bad = [j for j in jobs if not os.path.exists(f'{OUT}/runs/{j[0]}_{j[2]}_seed{j[1]}.json')]
assert not bad, f'failed runs: {bad}'
print(f'all {len(jobs)} runs complete', flush=True)
