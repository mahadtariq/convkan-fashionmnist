"""Hardware-neutral timing on the CPU, 1 thread, one model at a time (same protocol as the first lab run):
inference over the 10,000 test images (batch 128, median of 7 passes) and one training epoch (5,000 images, scaled to 55,000)."""
import sys, os, json, time, statistics
os.environ['DEVICE'] = 'cpu'
sys.argv = [sys.argv[0]]
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import torch, torch.nn as nn, torch.optim as optim
import improve2 as I
torch.set_num_threads(1)
OUT = I.OUT
chosen = json.load(open(f'{OUT}/chosen.json'))
Xtr, Ytr, _, _, Xte, _ = I.data(); Xtr, Ytr = Xtr[:5000], Ytr[:5000]
rows = []
for key in ('cnn', 'kan'):
    for version, variant in [('Original', 'base'), ('Improved v1', 'v1'), ('Improved v2', chosen[key])]:
        arch = set(filter(None, I.resolve(variant)['arch'].split(',')))
        m = I.build(key, arch); m.load_state_dict(torch.load(f'{OUT}/ckpt/{variant}_{key}_seed0.pt')); m.eval()
        ts = []
        with torch.no_grad():
            for _ in range(7):
                t = time.perf_counter()
                for i in range(0, 10000, 128): m(Xte[i:i + 128])
                ts.append(time.perf_counter() - t)
        inf = statistics.median(ts)
        m.train(); opt = optim.AdamW(m.parameters(), lr=1e-3); crit = nn.CrossEntropyLoss(); bs = int(I.authors_cfg(key)['batch_size'])
        t = time.perf_counter()
        for i in range(0, 5000, bs): opt.zero_grad(); crit(m(Xtr[i:i + bs]), Ytr[i:i + bs]).backward(); opt.step()
        ep = (time.perf_counter() - t) * (55000 / 5000)
        rows.append(dict(key=key, version=version, variant=variant, inference_s_per_10k=inf, inference_ms_per_image=1000 * inf / 10000, cpu_train_s_per_epoch=ep))
        print(rows[-1], flush=True)
json.dump(rows, open(f'{OUT}/timing.json', 'w'), indent=1)
