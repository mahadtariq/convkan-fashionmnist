"""Lab project (v2): baseline vs improved training of the authors' CNN / Conv & KAN models on Fashion-MNIST.

Usage: improve2.py VARIANT SEED KEY [KEY ...]      KEY = cnn | kan
Every run uses the same 55,000 / 5,000 train / validation split (fixed seed 1234), keeps the epoch with the best
VALIDATION accuracy, and evaluates on the 10,000 official test images only for reporting.
"""
import sys, os, re, json, time, platform
OUT = os.path.abspath(os.environ.get('OUT_DIR', 'outputs')); REPO = os.path.abspath(os.environ.get('REPO_DIR', 'Convolutional-KANs'))
os.chdir(REPO); sys.path.insert(0, REPO)
import numpy as np, torch, torch.nn as nn, torch.optim as optim, torch.nn.functional as F
from sklearn.metrics import precision_recall_fscore_support
from architectures_28x28.conv_and_kan import NormalConvsKAN_Medium
from architectures_28x28.SimpleModels import CNN_more_convs
from evaluations import count_parameters
sys.path.insert(0, os.path.join(REPO, 'kan_convolutional'))
from kan_convolutional.KANLinear import KANLinear

DEV = torch.device(os.environ.get('DEVICE', 'cuda' if torch.cuda.is_available() else 'cpu'))
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
torch.set_num_threads(int(os.environ.get('NTHREADS', '1')))


# ---------------------------------------------------------------- improved model components
class SE(nn.Module):
    """Squeeze-and-Excitation channel attention (Hu et al., 2018): re-weights feature channels per image."""
    def __init__(self, c, hidden):
        super().__init__(); self.fc1 = nn.Linear(c, hidden); self.fc2 = nn.Linear(hidden, c)
    def forward(self, x):
        w = torch.sigmoid(self.fc2(F.relu(self.fc1(x.mean((2, 3))))))
        return x * w[:, :, None, None]


class KANInputNorm(nn.Module):
    """Maps every KAN input feature into the spline grid range [0, 1]: BatchNorm1d, then a sigmoid.
    The authors' KANLinear has grid_range=[0, 1]; inputs outside the (extended) grid only reach the SiLU base branch."""
    def __init__(self, n):
        super().__init__(); self.bn = nn.BatchNorm1d(n)
    def forward(self, x):
        return torch.sigmoid(self.bn(x))


class CNNv(CNN_more_convs):
    """Authors' CNN (Medium, more convs) with optional BatchNorm (bn) and SE attention (se) after each convolution,
    and an optional width multiplier w (w x 10 and w x 20 filters; same layer structure, kernel sizes and pooling)."""
    def __init__(self, bn=False, se=False, w=1):
        super().__init__(); self.use_bn, self.use_se = bn, se; c1, c2 = 10 * w, 20 * w
        if w != 1:
            self.conv1 = nn.Conv2d(1, c1, kernel_size=3, padding=(0, 0)); self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, padding=(0, 0))
            self.fc = nn.Linear(c2 * 25, 10)
        if bn: self.bn1, self.bn2 = nn.BatchNorm2d(c1), nn.BatchNorm2d(c2)
        if se: self.se1, self.se2 = SE(c1, max(c1 // 2, 2)), SE(c2, max(c2 // 4, 2))
    def block(self, x, conv, bn, se):
        x = conv(x)
        if self.use_bn: x = bn(x)
        x = F.relu(x)
        if self.use_se: x = se(x)
        return self.maxpool(x)
    def forward(self, x):
        x = self.block(x, self.conv1, getattr(self, 'bn1', None), getattr(self, 'se1', None))
        x = self.block(x, self.conv2, getattr(self, 'bn2', None), getattr(self, 'se2', None))
        return F.log_softmax(self.fc(self.flatten(x)), dim=1)


class KANv(NormalConvsKAN_Medium):
    """Authors' Conv & KAN (Medium) with optional BatchNorm (bn), SE attention (se), KAN-input normalisation (kn)
    and an optional width multiplier w (w x 5 and w x 10 filters; the KAN classifier keeps the authors' hyper-parameters)."""
    def __init__(self, grid_size=10, bn=False, se=False, kn=False, w=1):
        super().__init__(grid_size=grid_size); self.use_bn, self.use_se, self.use_kn = bn, se, kn; c1, c2 = 5 * w, 10 * w
        if w != 1:
            self.conv1 = nn.Conv2d(1, c1, kernel_size=3, padding=(0, 0)); self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, padding=(0, 0))
            self.kan1 = KANLinear(c2 * 25, 10, grid_size=grid_size, spline_order=3, scale_noise=0.01, scale_base=1, scale_spline=1,
                                  base_activation=nn.SiLU, grid_eps=0.02, grid_range=[0, 1])
        if bn: self.bn1, self.bn2 = nn.BatchNorm2d(c1), nn.BatchNorm2d(c2)
        if se: self.se1, self.se2 = SE(c1, max(c1 // 2, 2)), SE(c2, max(c2 // 4, 2))
        if kn: self.kn = KANInputNorm(c2 * 25)
    def block(self, x, conv, bn, se):
        x = conv(x)
        if self.use_bn: x = bn(x)
        x = F.relu(x)
        if self.use_se: x = se(x)
        return self.maxpool(x)
    def features(self, x):
        x = self.block(x, self.conv1, getattr(self, 'bn1', None), getattr(self, 'se1', None))
        x = self.block(x, self.conv2, getattr(self, 'bn2', None), getattr(self, 'se2', None))
        x = self.flatten(x)
        return self.kn(x) if self.use_kn else x
    def forward(self, x):
        return F.log_softmax(self.kan1(self.features(x)), dim=1)


class DeepConvNet(nn.Module):
    """Improvement v3: a deeper feature extractor for the same task. Three blocks of two padded 3x3 convolutions
    (32, 64, 128 filters) with BatchNorm + ReLU, 2x2 max pooling after each block, global average pooling and dropout 0.3.
    Classifier: a linear layer (CNN) or the authors' KANLinear (Conv & KAN, same grid hyper-parameters) fed through
    KANInputNorm so that its inputs lie inside the spline grid range [0, 1]."""
    def __init__(self, kan=False, grid_size=10, width=1.0):
        super().__init__()
        a, b, c = (int(round(n * width)) for n in (32, 64, 128))
        def blk(i, o): return [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]
        self.features = nn.Sequential(*blk(1, a), *blk(a, a), nn.MaxPool2d(2),
                                      *blk(a, b), *blk(b, b), nn.MaxPool2d(2),
                                      *blk(b, c), *blk(c, c), nn.MaxPool2d(2),
                                      nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3))
        if kan:
            self.head = nn.Sequential(KANInputNorm(c), KANLinear(c, 10, grid_size=grid_size, spline_order=3, scale_noise=0.01, scale_base=1,
                                                                scale_spline=1, base_activation=nn.SiLU, grid_eps=0.02, grid_range=[0, 1]))
        else:
            self.head = nn.Linear(c, 10)
    def forward(self, x):
        return F.log_softmax(self.head(self.features(x)), dim=1)


def build(key, arch):
    """key: cnn | kan; arch: set of flags among {'bn','se','kn','w<k>'}. Without flags the authors' class is used unchanged."""
    if not arch:
        return CNN_more_convs() if key == 'cnn' else NormalConvsKAN_Medium(grid_size=10)
    if 'deep' in arch:
        dw = [a for a in arch if a.startswith('dw')]
        return DeepConvNet(kan=(key == 'kan'), width=(int(dw[0][2:]) / 10 if dw else 1.0))
    w = max([int(a[1:]) for a in arch if a.startswith('w')] or [1])
    if key == 'cnn':
        assert 'kn' not in arch; return CNNv(bn='bn' in arch, se='se' in arch, w=w)
    return KANv(grid_size=10, bn='bn' in arch, se='se' in arch, kn='kn' in arch, w=w)


AUTHOR_NAME = {'cnn': 'CNN  (Medium, but with more convs)', 'kan': 'Conv & KAN (Medium) (gs = 10)'}
# variant -> architecture flags, epochs (None = authors' value), cosine LR, learning-rate multiplier
VAR = {
    'base':     dict(arch='',   epochs=None, cosine=False, lr_mult=1, aug=0, flip=False, erase=0.0, ls=0.0),   # original model, authors' recipe
    'base30':   dict(arch='',   epochs=30,   cosine=False, lr_mult=1, aug=0, flip=False, erase=0.0, ls=0.0),   # original model, 30-epoch budget
    'v1':       dict(arch='bn', epochs=30,   cosine=True,  lr_mult=1, aug=0, flip=False, erase=0.0, ls=0.0),   # improvement v1: BatchNorm + cosine LR
}
# candidates for improvement v2 are v1 plus extra parts joined by '_', e.g. 'v1_w3_aug1_ep50':
#   w<k> = k x wider convolutions, se = SE attention, kn = KAN-input normalisation, lr<m> = learning rate x m,
#   ep<n> = n epochs, aug<s> = random shifts of up to s pixels, flip = random horizontal flip, er = random erasing (p = 0.25),
#   ls<k> = label smoothing 0.k, deep = deeper feature extractor (DeepConvNet), dw<k> = its width x k/10 (dw15 = 1.5x). Augmentations act on training images only.
def resolve(variant):
    if variant in VAR: return VAR[variant]
    parts = variant.split('_'); assert parts[0] == 'v1', variant
    v = dict(VAR['v1']); arch = set(v['arch'].split(','))
    for p in parts[1:]:
        if p in ('se', 'kn', 'deep') or (p.startswith('w') and p[1:].isdigit()) or (p.startswith('dw') and p[2:].isdigit()): arch.add(p)
        elif p == 'flip': v['flip'] = True
        elif p == 'er': v['erase'] = 0.25
        elif p.startswith('ls'): v['ls'] = float('0.' + p[2:])
        elif p.startswith('aug'): v['aug'] = int(p[3:])
        elif p.startswith('lr'): v['lr_mult'] = float(p[2:])
        elif p.startswith('ep'): v['epochs'] = int(p[2:])
        else: raise ValueError(variant)
    v['arch'] = ','.join(sorted(arch)); return v


def shift(x, s):
    """Random integer translation by up to s pixels in each direction (background value -1), one offset per image."""
    B = x.shape[0]; ar = torch.arange(28, device=x.device)
    P = F.pad(x, (s,) * 4, value=-1.0)[:, 0]
    dy = torch.randint(0, 2 * s + 1, (B,), device=x.device); dx = torch.randint(0, 2 * s + 1, (B,), device=x.device)
    return P[torch.arange(B, device=x.device)[:, None, None], (dy[:, None] + ar)[:, :, None], (dx[:, None] + ar)[:, None, :]].unsqueeze(1)


def flip_erase(x, flip, erase):
    """Random horizontal flip (p = 0.5) and random erasing of a 4-10 px rectangle with noise (probability `erase`)."""
    B = x.shape[0]; d = x.device
    if flip: x = torch.where((torch.rand(B, device=d) < 0.5)[:, None, None, None], x.flip(3), x)
    if erase > 0:
        ar = torch.arange(28, device=d)
        h = torch.randint(4, 11, (B,), device=d); w = torch.randint(4, 11, (B,), device=d); y0 = torch.randint(0, 28, (B,), device=d); x0 = torch.randint(0, 28, (B,), device=d)
        m = ((ar[None, :, None] >= y0[:, None, None]) & (ar[None, :, None] < (y0 + h)[:, None, None]) & (ar[None, None, :] >= x0[:, None, None])
             & (ar[None, None, :] < (x0 + w)[:, None, None]) & (torch.rand(B, device=d) < erase)[:, None, None])
        x = torch.where(m[:, None], torch.rand_like(x) * 2 - 1, x)
    return x


@torch.no_grad()
def evaluate(model, X, Y, bs=1000):
    model.eval(); preds = []; loss = 0.0
    for i in range(0, len(X), bs):
        o = model(X[i:i + bs]); preds.append(o.argmax(1)); loss += F.cross_entropy(o, Y[i:i + bs], reduction='sum').item()
    p = torch.cat(preds).cpu().numpy(); y = Y.cpu().numpy()
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average='macro', zero_division=0)
    return dict(acc=float((p == y).mean()), prec=float(pr), rec=float(rc), f1=float(f1), loss=loss / len(X)), p


def load_idx(path, images):
    a = np.fromfile(path, dtype=np.uint8, offset=16 if images else 8)
    return torch.from_numpy(a.reshape(-1, 1, 28, 28).astype(np.float32) / 255.0 * 2 - 1) if images else torch.from_numpy(a.astype(np.int64))


def data():
    """Same tensors as torchvision ToTensor() + Normalize((0.5,), (0.5,)); fixed 55,000 / 5,000 split."""
    raw = 'data/FashionMNIST/raw'
    Xall, Yall = load_idx(f'{raw}/train-images-idx3-ubyte', True), load_idx(f'{raw}/train-labels-idx1-ubyte', False)
    Xte, Yte = load_idx(f'{raw}/t10k-images-idx3-ubyte', True), load_idx(f'{raw}/t10k-labels-idx1-ubyte', False)
    perm = torch.randperm(60000, generator=torch.Generator().manual_seed(1234)); vi, ti = perm[:5000], perm[5000:]
    return Xall[ti], Yall[ti], Xall[vi], Yall[vi], Xte, Yte


def authors_cfg(key):
    txt = open(f"results/FashionMNIST_torchlike/{AUTHOR_NAME[key]} final result.txt").read()
    return eval(re.search(r"Best trial config: (\{.*?\})", txt).group(1).replace('np.float64', ''))


if __name__ == '__main__':
    variant, seed, keys = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
    V = resolve(variant); arch = set(filter(None, V['arch'].split(',')))
    Xtr, Ytr, Xva, Yva, Xte, Yte = [t.to(DEV) for t in data()]
    os.makedirs(f'{OUT}/runs', exist_ok=True); os.makedirs(f'{OUT}/ckpt', exist_ok=True)
    for key in keys:
        torch.manual_seed(seed); np.random.seed(seed)
        model = build(key, arch).to(DEV); cfg = authors_cfg(key)
        epochs = V['epochs'] or int(cfg['epochs']); bs = int(cfg['batch_size']); lr = cfg['lr'] * V['lr_mult']
        opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg['weight_decay'])
        sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs) if V['cosine'] else None
        crit = nn.CrossEntropyLoss(label_smoothing=V['ls'])   # authors apply CrossEntropyLoss to the log-softmax output; kept as is
        print(f"=== {variant} {key} seed={seed} lr={lr} wd={cfg['weight_decay']} bs={bs} epochs={epochs} {V} device={DEV}", flush=True)
        hist = dict(train_loss=[], val=[], test=[], train_sec=[]); best_val, best_state, best_ep = -1, None, 0
        g = torch.Generator(device='cpu').manual_seed(seed)
        for ep in range(1, epochs + 1):
            model.train(); t0 = time.perf_counter(); tot = torch.zeros((), device=DEV); n = 0
            idx = torch.randperm(len(Xtr), generator=g).to(DEV)
            for i in range(0, len(idx), bs):
                b = idx[i:i + bs]; x, y = Xtr[b], Ytr[b]
                if V['aug']: x = shift(x, V['aug'])
                if V['flip'] or V['erase']: x = flip_erase(x, V['flip'], V['erase'])
                opt.zero_grad(); loss = crit(model(x), y); loss.backward(); opt.step(); tot += loss.detach() * len(b); n += len(b)
            if sch: sch.step()
            if DEV.type == 'cuda': torch.cuda.synchronize()
            hist['train_sec'].append(time.perf_counter() - t0); hist['train_loss'].append(tot.item() / n)
            mv, _ = evaluate(model, Xva, Yva); mt, _ = evaluate(model, Xte, Yte); hist['val'].append(mv); hist['test'].append(mt)
            if mv['acc'] > best_val: best_val, best_ep = mv['acc'], ep; best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            print(f"ep {ep:2d} loss {hist['train_loss'][-1]:.4f} val {100*mv['acc']:.2f} test {100*mt['acc']:.2f} ({hist['train_sec'][-1]:.1f}s)", flush=True)
        last_test = hist['test'][-1]
        model.load_state_dict(best_state); mt, pred = evaluate(model, Xte, Yte)
        tag = f"{variant}_{key}_seed{seed}"
        torch.save({k: v.cpu() for k, v in best_state.items()}, f"{OUT}/ckpt/{tag}.pt"); np.save(f"{OUT}/runs/{tag}_pred.npy", pred)
        bt = int(np.argmax([h['acc'] for h in hist['test']]))
        rec = dict(variant=variant, key=key, arch=sorted(arch), seed=seed, params=count_parameters(model),
                   cfg=dict(lr=lr, weight_decay=cfg['weight_decay'], batch_size=bs, epochs=epochs, cosine=V['cosine'], aug_shift=V['aug'], flip=V['flip'], erase=V['erase'], label_smoothing=V['ls']),
                   best_val_epoch=best_ep, best_val_acc=best_val, test_at_best_val=mt, test_last_epoch=last_test,
                   test_best_epoch_oracle=hist['test'][bt], train_seconds=sum(hist['train_sec']), sec_per_epoch=sum(hist['train_sec']) / epochs, hist=hist,
                   torch=torch.__version__, python=platform.python_version(), device=str(DEV) + (f" ({torch.cuda.get_device_name(0)})" if DEV.type == 'cuda' else ''))
        json.dump(rec, open(f"{OUT}/runs/{tag}.json", 'w'))
        print(f"DONE {tag}: params={rec['params']} val={100*best_val:.2f} test@bestval={100*mt['acc']:.2f} (ep {best_ep}) last={100*last_test['acc']:.2f} train {sum(hist['train_sec'])/60:.1f} min", flush=True)
