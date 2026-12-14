# -*- coding: utf-8 -*-
"""
Pure self-attention stack: rank / spectral / mixing collapse.

Companion code for the review "Transformer 自注意力机制的谱、频域与随机过程分析综述".

Two variants are simulated:
  * residual=False : the pure attention stack analysed by Dong et al. (ICML 2021);
                     rank collapses to ~1 within 2-3 layers.
  * residual=True  : same stack with a skip connection, which slows the collapse
                     down but does not remove it.

For every layer we record
  - effective rank of the token matrix X_l (normalised by layer 0)
  - high-frequency energy fraction along the token axis (normalised by layer 0)
  - attention entropy
and the normalised power spectrum of X_l.

Outputs CSV files under data/, consumed by plot_figure.py.
"""
import os
import numpy as np

N_TOKENS = 64
D_MODEL = 32
N_LAYERS = 24
SEED = 0
HF_CUT = 0.25          # upper half of the normalised frequency axis

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def effective_rank(x):
    s = np.linalg.svd(x, compute_uv=False)
    s = s[s > 1e-12]
    if s.size == 0:
        return 0.0
    p = s / s.sum()
    return float(np.exp(-(p * np.log(p)).sum()))


def high_freq_fraction(x, cut=HF_CUT):
    f = np.fft.rfft(x, axis=0)
    power = (np.abs(f) ** 2).sum(axis=1)
    k = np.fft.rfftfreq(x.shape[0])
    total = power.sum()
    return float(power[k >= cut].sum() / total) if total > 0 else 0.0


def power_spectrum(x):
    f = np.fft.rfft(x, axis=0)
    p = (np.abs(f) ** 2).sum(axis=1)
    return p / p.sum()


def simulate(residual):
    rng = np.random.default_rng(SEED)
    x = rng.standard_normal((N_TOKENS, D_MODEL))
    scale = 1.0 / np.sqrt(D_MODEL)

    er0 = effective_rank(x)
    hf0 = high_freq_fraction(x)

    rows = []
    for layer in range(N_LAYERS + 1):
        if layer > 0:
            wq = rng.standard_normal((D_MODEL, D_MODEL)) * scale
            wk = rng.standard_normal((D_MODEL, D_MODEL)) * scale
            wv = rng.standard_normal((D_MODEL, D_MODEL)) * scale
            logits = x @ wq @ (x @ wk).T / np.sqrt(D_MODEL)
            a = softmax(logits)
            update = a @ x @ wv
            x = x + update if residual else update
            ent = float(-(a * np.log(a + 1e-12)).sum(axis=1).mean() / np.log(N_TOKENS))
        else:
            ent = 1.0

        rows.append((layer, effective_rank(x) / er0,
                     high_freq_fraction(x) / hf0, ent, power_spectrum(x)))
    return rows


def main():
    os.makedirs(DATA, exist_ok=True)
    variants = [("pure", False), ("residual", True)]

    with open(os.path.join(DATA, "collapse_metrics.csv"), "w", encoding="utf-8") as fh:
        fh.write("variant,layer,eff_rank_rel,high_freq_rel,attn_entropy\n")
        for name, res in variants:
            for layer, er, hf, ent, _ in simulate(res):
                fh.write("%s,%d,%.8g,%.8g,%.8g\n" % (name, layer, er, hf, ent))

    snapshots = (0, 8, 16, 24)
    rows = simulate(residual=True)
    with open(os.path.join(DATA, "spectra.csv"), "w", encoding="utf-8") as fh:
        n_freq = len(rows[0][4])
        fh.write("layer,k,power\n")
        for layer, _, _, _, spec in rows:
            if layer not in snapshots:
                continue
            for k, v in enumerate(spec):
                fh.write("%d,%d,%.8g\n" % (layer, k, v))

    print("wrote", os.path.join(DATA, "collapse_metrics.csv"))
    print("wrote", os.path.join(DATA, "spectra.csv"))
    for name, res in variants:
        vals = simulate(res)
        print("%-9s rank %.4f -> %.5f | hf %.4f -> %.2e"
              % (name, vals[0][1], vals[-1][1], vals[0][2], vals[-1][2]))


if __name__ == "__main__":
    main()
