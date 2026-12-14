"""Builds Lab_Project_ConvKAN_Improvement.ipynb (code cells + structural markdown). Discussion cells are added after execution."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
src = lambda f: open(os.path.join(HERE, f), encoding='utf-8').read()

def md(t): return dict(cell_type='markdown', metadata={}, source=t.strip('\n').splitlines(keepends=True))
def code(t): return dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=t.strip('\n').splitlines(keepends=True))

cells = [
md("""
# Deep Learning (Fall-26) — Lab Project: Improving a Reproduced Research Model
**Paper:** A. D. Bodner, A. S. Tepsich, J. N. Spolski, S. Pourteau, *"Convolutional Kolmogorov-Arnold Networks,"* arXiv:2406.13155 — <https://arxiv.org/abs/2406.13155>
**Authors' code (baseline, used unchanged):** <https://github.com/AntonioTepsich/Convolutional-KANs> (commit 5b397c4)
**Dataset:** Fashion-MNIST, official 60,000 / 10,000 split — <https://github.com/zalandoresearch/fashion-mnist>

| Group member | Registration ID |
|---|---|
| Mahad Tariq | 233154 |
| Umar Ahmad | 233155 |
| Raza Aslam | 233153 |

**AI-tool disclosure:** Claude (Anthropic) was used to write the training / analysis scripts embedded below and to draft the report. All numbers in this notebook come from code executed in this notebook.

| Lab-project activity | Section |
|---|---|
| Setup of the Assignment-2 implementation | §1–§2 |
| Activity 4: implementation (baseline preserved + improvements) | §3 (code), §4 (runs) |
| Aggregation, significance tests, timing | §5 |
| Activity 1–2: analysis of the original model and its limitations (with evidence) | §6 |
| Activity 5: original vs improved | §7 |
| Activity 6: discussion | §8 |
"""),
md("## 1. Setup — authors' repository, dependencies, dataset"),
code("""
import os, sys, subprocess, platform, json, glob, re, time, hashlib, urllib.request, gzip, shutil
REPO_URL, COMMIT = "https://github.com/AntonioTepsich/Convolutional-KANs.git", "5b397c4"
REPO_DIR = os.path.abspath(os.environ.get("REPO_DIR", "repo")); OUT_DIR = os.path.abspath(os.environ.get("OUT_DIR", "outputs")); NB_DIR = os.path.abspath(".")
if not os.path.isdir(REPO_DIR):
    subprocess.run(["git", "clone", REPO_URL, REPO_DIR], check=True); subprocess.run(["git", "-C", REPO_DIR, "checkout", COMMIT], check=True)
os.environ["REPO_DIR"], os.environ["OUT_DIR"] = REPO_DIR, OUT_DIR
import torch, torchvision, numpy as np, pandas as pd, sklearn, matplotlib, scipy
print("Repository commit:", subprocess.run(["git", "-C", REPO_DIR, "log", "-1", "--format=%H  (%ad)"], capture_output=True, text=True).stdout.strip())
print("Python  :", platform.python_version(), "| PyTorch:", torch.__version__, "| torchvision:", torchvision.__version__)
print("GPU     :", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU only)", "| CPU cores:", os.cpu_count())
"""),
code("""
raw = f"{REPO_DIR}/data/FashionMNIST/raw"; os.makedirs(raw, exist_ok=True)
MD5 = {"train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d", "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
       "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79", "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310"}
for f in MD5:
    if not os.path.exists(f"{raw}/{f}"):
        urllib.request.urlretrieve(f"https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/{f}", f"{raw}/{f}")
    if not os.path.exists(f"{raw}/{f[:-3]}"):
        with gzip.open(f"{raw}/{f}", "rb") as s, open(f"{raw}/{f[:-3]}", "wb") as d: shutil.copyfileobj(s, d)
    print(f"{f:32s} md5 ok = {hashlib.md5(open(f'{raw}/{f}', 'rb').read()).hexdigest() == MD5[f]}")
yte = np.fromfile(f"{raw}/t10k-labels-idx1-ubyte", dtype=np.uint8, offset=8); ytr = np.fromfile(f"{raw}/train-labels-idx1-ubyte", dtype=np.uint8, offset=8)
print("train:", len(ytr), "test:", len(yte), "| test images per class:", np.bincount(yte).tolist())
"""),
md("""
## 2. The baseline (original model from Assignment-2)
The two representative models of Assignment-2 are used **unchanged** (classes imported from the authors' repository): `CNN (Medium, but with more convs)` (6,930 parameters, the paper's best model) and `Conv & KAN (Medium) (gs = 10)` (38,010 parameters; two classic convolutions + a KAN classifier). Their training recipe is the authors' stored tuning result:
"""),
code("""
rows = []
for name in ["CNN  (Medium, but with more convs)", "Conv & KAN (Medium) (gs = 10)"]:
    cfg = eval(re.search(r"Best trial config: (\\{.*?\\})", open(f"{REPO_DIR}/results/FashionMNIST_torchlike/{name} final result.txt").read()).group(1).replace("np.float64", ""))
    rows.append(dict(Model=name, lr=cfg["lr"], weight_decay=cfg["weight_decay"], batch_size=int(cfg["batch_size"]), epochs=int(cfg["epochs"])))
pd.DataFrame(rows)
"""),
md("""
## 3. Code — training harness, experiment runner, timing and analysis
The scripts are embedded with `%%writefile`, so this notebook is the only code file needed.
* `improve2.py` — the **baseline** (authors' unchanged classes, authors' recipe) and the **improved** models: `CNNv` / `KANv` are subclasses of the authors' classes that add BatchNorm, wider convolutions, SE attention or KAN-input normalisation; optional cosine LR, shift augmentation and longer training.
* `run_all.py` — runs the four versions (original, original with 30 epochs, improvement v1, improvement v2) for both models on seeds 0, 1, 2. The v2 recipe is fixed in advance from standard practice; nothing is tuned on the test set. Runs whose results already exist are loaded (and their results printed) instead of retrained.
* `timing2.py` — CPU inference / training time, 1 thread, one model at a time. `analyze2.py` — tables, paired t-tests, figures.

All runs use the same 55,000 / 5,000 train / validation split (fixed seed 1234), keep the epoch with the best **validation** accuracy and use the 10,000 test images only for reporting.
"""),
code("%%writefile improve2.py\n" + src('improve2.py')),
code("%%writefile run_all.py\n" + src('run_all.py')),
code("%%writefile timing2.py\n" + src('timing2.py')),
code("%%writefile analyze2.py\n" + src('analyze2.py')),
md("""
## 4. Execute all experiments
Set `FORCE = True` to delete earlier results and repeat everything. Runs are executed three at a time on the GPU; runs whose results already exist are loaded and their results printed.

*Execution note:* all runs were first launched from this notebook on the GPU (NVIDIA GTX 1650). The computer went to sleep during the run; after it woke, the laptop firmware limited the GPU to 20 W (about 6× slower), so the remaining small-model runs (original, original 30 epochs, v1) were executed with the same `improve2.py` partly on the CPU (1 thread per run) and partly on the power-limited GPU. The device of every run is stored in its JSON log and shown in the comparison tables. Training cost is therefore compared with the clean single-thread CPU timing of §5, which is unaffected by these events.
"""),
code("""
FORCE = False
if FORCE and os.path.isdir(OUT_DIR): shutil.rmtree(OUT_DIR)
t0 = time.time()
p = subprocess.run([sys.executable, "-I", os.path.join(NB_DIR, "run_all.py")], capture_output=True, text=True, env=os.environ)
print(p.stdout); print(p.stderr[-2000:] if p.returncode else ""); print(f"wall time: {(time.time() - t0) / 60:.1f} min")
"""),
md("## 5. Analysis — tables, significance tests, figures and CPU timing"),
code("""
chosen = json.load(open(f"{OUT_DIR}/chosen.json"))
cp = subprocess.run([sys.executable, "-I", os.path.join(NB_DIR, "analyze2.py")], capture_output=True, text=True, env=os.environ)
print(cp.stdout[-6000:]); print(cp.stderr[-1500:] if cp.returncode else "")
if not os.path.exists(f"{OUT_DIR}/timing.json"):
    tp = subprocess.run([sys.executable, "-I", os.path.join(NB_DIR, "timing2.py")], capture_output=True, text=True, env=os.environ); print(tp.stdout[-1500:], tp.stderr[-800:] if tp.returncode else "")
"""),
md("## 6. Activity 1–2 — evidence on the original model's limitations"),
code("""
os.chdir(REPO_DIR); sys.path.insert(0, NB_DIR); sys.argv = ["x"]
import improve2 as I
Xtr, Ytr, Xva, Yva, Xte, Yte = I.data()
T = pd.read_csv(f"{OUT_DIR}/table_versions.csv"); SEEDS = json.load(open(f"{OUT_DIR}/plan.json"))["final_seeds"]
rows = []
for key, name in [("cnn", "CNN (Medium, more convs)"), ("kan", "Conv & KAN (Medium, gs=10)")]:
    for ver, v in [("Original", "base"), ("Improved v2", chosen[key])]:
        arch = set(filter(None, I.resolve(v)["arch"].split(","))); tr_acc, te_acc = [], []
        for s in SEEDS:
            m = I.build(key, arch); m.load_state_dict(torch.load(f"{OUT_DIR}/ckpt/{v}_{key}_seed{s}.pt")); m.to(I.DEV)
            tr_acc.append(100 * I.evaluate(m, Xtr.to(I.DEV), Ytr.to(I.DEV))[0]["acc"]); te_acc.append(100 * I.evaluate(m, Xte.to(I.DEV), Yte.to(I.DEV))[0]["acc"])
        rows.append(dict(model=name, version=ver, variant=v, params=I.count_parameters(m), train_acc=np.mean(tr_acc), test_acc=np.mean(te_acc), gap=np.mean(tr_acc) - np.mean(te_acc)))
os.chdir(NB_DIR)
print("Training vs test accuracy (mean over seeds 0-2) — an over-fitted network would be near 100 % on the training images:")
display(pd.DataFrame(rows).round(2))
O = T[T.Version == "Original"].set_index("Model")
print("Original models (seeds 0-2): accuracy, epoch-to-epoch instability and weakest class:")
display(O[["Params", "Acc", "Acc_sd", "Acc_last", "Acc_last_sd", "Shirt_recall", "Final_train_loss"]].round(2))
pc = pd.read_csv(f"{OUT_DIR}/table_per_class_recall.csv", index_col=0); print("Per-class recall (%) of the original models:"); display(pc[[c for c in pc.columns if c.endswith("| Original")]].round(1))
"""),
code("""
# KAN-specific check: where do the inputs of the authors' KAN classifier fall relative to its spline grid?
os.chdir(REPO_DIR)
m = I.build("kan", set()); m.load_state_dict(torch.load(f"{OUT_DIR}/ckpt/base_kan_seed0.pt")); m.eval()
with torch.no_grad():
    z = m.flatten(m.maxpool(torch.relu(m.conv2(m.maxpool(torch.relu(m.conv1(Xte)))))))
os.chdir(NB_DIR)
k = m.kan1; lo, hi = k.grid[0, 0].item(), k.grid[0, -1].item()
print(f"KAN grid_range = [0, 1]; spline support incl. the {k.spline_order} extension intervals = [{lo:.2f}, {hi:.2f}]")
print(f"KAN inputs (10,000 test images x 250 features): exactly 0 (ReLU): {100*(z == 0).float().mean():.1f} %, inside [0, 1]: {100*((z > 0) & (z <= 1)).float().mean():.1f} %, "
      f"above 1: {100*(z > 1).float().mean():.1f} %, above the spline support ({hi:.2f}): {100*(z > hi).float().mean():.1f} %, max = {z.max():.2f}")
"""),
md("## 7. Activity 5 — original vs improved (seeds 0–2, mean ± sd; test metrics at the best-validation epoch)"),
code("""
TM = {(r["key"], r["version"]): r for r in json.load(open(f"{OUT_DIR}/timing.json"))}
def block(key):
    g = lambda ver: T[(T.key == key) & (T.Version == ver)].iloc[0]
    cols = ["Original", "Original, 30 epochs", "Improved v1", "Improved v2"]
    def arch(ver):
        if ver.startswith("Original"): return "authors' model"
        a = I.resolve(g(ver).Variant)
        if "deep" in a["arch"]:
            head = "KAN head" if key == "kan" else "linear head"
            dw = [x for x in a["arch"].split(",") if x.startswith("dw")]; m = int(dw[0][2:]) / 10 if dw else 1.0
            f = "/".join(str(int(round(n * m))) for n in (32, 64, 128))
            return f"deeper backbone (6 convs, {f} filters, BatchNorm, GAP, dropout) + {head}; shift ±{a['aug']} px, flip, erasing" + (f", label smoothing {a['ls']}" if a["ls"] else "")
        parts = ["BatchNorm"]
        w = [x for x in a["arch"].split(",") if x.startswith("w")]
        if w: parts.append(f"{w[0][1:]}x wider convs")
        if "se" in a["arch"]: parts.append("SE attention")
        if "kn" in a["arch"]: parts.append("KAN-input norm.")
        if a["aug"]: parts.append(f"shift aug. ±{a['aug']} px")
        return " + ".join(parts)
    rows = {"Architecture": [arch(c) for c in cols], "Dataset": ["Fashion-MNIST (same split)"] * len(cols), "Parameters": [f"{int(g(c).Params):,}" for c in cols],
            "Accuracy (%)": [f"{g(c).Acc:.2f} ± {g(c).Acc_sd:.2f}" for c in cols], "Precision, macro (%)": [f"{g(c).Prec:.2f}" for c in cols],
            "Recall, macro (%)": [f"{g(c).Rec:.2f}" for c in cols], "F1-score, macro (%)": [f"{g(c).F1:.2f} ± {g(c).F1_sd:.2f}" for c in cols],
            "Last-epoch accuracy (%)": [f"{g(c).Acc_last:.2f} ± {g(c).Acc_last_sd:.2f}" for c in cols], "Shirt-class recall (%)": [f"{g(c).Shirt_recall:.1f} ± {g(c).Shirt_recall_sd:.1f}" for c in cols],
            "Epochs / LR schedule": [f"{int(g(c).Epochs)} / {'cosine' if g(c).Cosine else 'constant'}" for c in cols],
            "Training time, CPU 1 thread (s / epoch)": [f"{TM[(key, c)]['cpu_train_s_per_epoch']:.1f}" if (key, c) in TM else "—" for c in cols],
            "Training time, CPU 1 thread (min, full schedule)": [f"{TM[(key, c)]['cpu_train_s_per_epoch'] * g(c).Epochs / 60:.1f}" if (key, c) in TM else "—" for c in cols],
            "Inference, CPU 1 thread (ms / image)": [f"{TM[(key, c)]['inference_ms_per_image']:.3f}" if (key, c) in TM else "—" for c in cols],
            "Runs executed on": [g(c).Devices for c in cols]}
    return pd.DataFrame(rows, index=cols).T
for key, name in [("cnn", "CNN (Medium, more convs)"), ("kan", "Conv & KAN (Medium, gs=10)")]:
    print(name); display(block(key))
print("Paired t-tests over seeds 0-2 (test accuracy at the best-validation epoch):"); display(pd.read_csv(f"{OUT_DIR}/table_significance.csv").round(4))
print("Per-seed test accuracy (%):"); display(pd.read_csv(f"{OUT_DIR}/table_per_seed.csv").pivot_table(index="Seed", columns=["Model", "Version"], values="Acc").round(2))
"""),
md("### 7.1 Training logs (seed 0) — per-epoch values of the original and the improved v2 models"),
code("""
def log_table(variant, key, seed=0):
    j = json.load(open(f"{OUT_DIR}/runs/{variant}_{key}_seed{seed}.json")); c = j["cfg"]; h = j["hist"]
    print(f"\\n=== {variant} | {key} | seed {seed} | {j['params']} params | {c} | best-val epoch {j['best_val_epoch']} | {j['device']}")
    print("epoch  train_loss  val_acc  test_acc  test_f1  sec")
    for e in range(len(h["val"])):
        print(f"{e+1:5d}  {h['train_loss'][e]:10.4f}  {100*h['val'][e]['acc']:7.2f}  {100*h['test'][e]['acc']:8.2f}  {100*h['test'][e]['f1']:7.2f}  {h['train_sec'][e]:4.1f}")
for key in ("cnn", "kan"): log_table("base", key); log_table(chosen[key], key)
"""),
md("### 7.2 Figures"),
code("""
from IPython.display import Image, display
for f in ["versions_comparison", "val_curves", "per_class_recall", "confusion_v2_kan"]:
    print(f); display(Image(f"{OUT_DIR}/figs/{f}.png", width=800 if f != "confusion_v2_kan" else 430))
"""),
md("## 8. Activity 6 — discussion\n*(written after execution — see below)*"),
]
nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"), language_info=dict(name="python")), nbformat=4, nbformat_minor=5)
for i, c in enumerate(nb['cells']): c['id'] = f'cell-{i:02d}'
json.dump(nb, open(os.path.join(HERE, 'Lab_Project_ConvKAN_Improvement.ipynb'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
print('notebook written with', len(cells), 'cells')
