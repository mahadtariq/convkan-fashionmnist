# Revisiting Convolutional KANs on Fashion-MNIST

Code, logs and results for the paper **"Revisiting Convolutional Kolmogorov–Arnold Networks on Fashion-MNIST: Multi-Seed Reproduction, Input-Range Analysis and Stronger Baselines"** by Mahad Tariq, Umar Ahmad and Raza Aslam (Department of Computer Science, Air University, Islamabad).

We reproduce two models from Bodner et al., *Convolutional Kolmogorov–Arnold Networks* (arXiv:2406.13155):
- the CNN (Medium, more convs);
- the Conv & KAN model (Medium, grid size 10).

We then diagnose why both stop near 88–90% accuracy and test two improved versions under one held-out validation protocol. Each configuration was run with three seeds and compared using paired t-tests.

## Main results (Fashion-MNIST test set, mean ± SD over 3 seeds)

| Model | Original | Improved v1 (BN + cosine LR) | Improved v2 (deep backbone + augmentation, 60 epochs) |
|---|---|---|---|
| CNN (Medium, more convs) | 89.07 ± 0.28 | 89.32 ± 0.49 | **94.18 ± 0.19** |
| Conv & KAN (Medium, gs = 10) | 87.44 ± 0.60 | 87.93 ± 0.19 | **93.00 ± 0.25** |

In the original Conv & KAN model, 39% of the inputs to the KAN head lie beyond the spline support. In v2 they are normalised with BatchNorm + sigmoid, so 100% of them fall inside the [0, 1] grid.

## Repository layout

| Path | Contents |
|---|---|
| `improve2.py` | Model definitions (original, v1, v2), data split (55,000 / 5,000, seed 1234) and training/evaluation of one run |
| `run_all.py` | Runs every version × model × seed (already-finished runs are loaded, not retrained) |
| `analyze2.py`, `report_data.py` | Tables, paired t-tests, per-class recall and confusion data |
| `timing2.py` | Single-thread CPU timing of inference and training |
| `build_nb.py` | Builds the lab notebook (also clones the authors' code and downloads Fashion-MNIST) |
| `notebooks/` | Executed lab notebook with all outputs |
| `outputs/runs/` | Per-run JSON results (history, metrics) and test-set predictions |
| `outputs/ckpt/` | Trained model checkpoints |
| `outputs/logs/` | Training logs |
| `outputs/*.csv`, `outputs/report_data.json` | Summary tables used in the paper |
| `paper/paper_figs.py`, `paper/figs/` | Script and output for the paper's figures |

## Reproducing

1. Install the requirements: `pip install -r requirements.txt` (we used Python 3.12, PyTorch 2.11 with CUDA 12.8).
2. Get the authors' code at the commit we used:
   ```bash
   git clone https://github.com/AntonioTepsich/Convolutional-KANs.git
   cd Convolutional-KANs && git checkout 5b397c4 && cd ..
   ```
3. Put the four Fashion-MNIST files (unzipped) in `Convolutional-KANs/data/FashionMNIST/raw/`. They are available from https://github.com/zalandoresearch/fashion-mnist.
4. Run all experiments: `python run_all.py`. Set `REPO_DIR` / `OUT_DIR` if your paths differ.
5. Build the tables and figures:
   ```bash
   python report_data.py
   python timing2.py
   python paper/paper_figs.py
   ```

The notebook in `notebooks/` performs steps 2–5 in one place.

## Credits

The baseline models and the KAN layer come from the authors' repository: https://github.com/AntonioTepsich/Convolutional-KANs. That code is not redistributed here.

Fashion-MNIST is by Xiao, Rasul and Vollgraf (Zalando Research).

Generative AI (Claude, Anthropic) helped write the scripts and figures. All results come from the logged runs in this repository.
