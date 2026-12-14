# attention-spectral-collapse

Companion code for the review **《Transformer 自注意力机制的谱、频域与随机过程分析综述》**.

It reproduces, in a minimal setting, the claim that three quantities collapse
together as a pure self-attention stack gets deeper:

| 度量 | 含义 | 对应视角 |
|---|---|---|
| 有效秩 effective rank | `exp(entropy(singular values))` of the token matrix | 矩阵论 |
| 高频能量占比 | token 轴频谱中上半频段的能量比例 | 傅立叶 |
| 累计频谱能量 | 各频率分量的累计占比 | 傅立叶 |

## What is simulated

Two variants of the same stack (no MLP, single head):

- `pure` — exactly the setting analysed by Dong et al., *Attention is not all you
  need* (ICML 2021): rank collapses to ~1 within 2–3 layers.
- `residual` — the same stack plus a skip connection, which slows the collapse
  down but does not remove it.

Configuration: `n = 64` tokens, `d = 32`, 24 layers, random initialisation, no
training. This is a **structural** demonstration, not an experiment on a trained
model.

## Layout

```
simulate.py     # runs the stack, writes data/*.csv
plot_figure.py  # draws figures/fig1_attention_collapse.{pdf,png}
data/           # generated metrics and spectra
figures/        # generated figure
```

## Run

```bash
python -m pip install -r requirements.txt
python simulate.py
python plot_figure.py
```

Requires Python 3.9+, NumPy and Matplotlib. The figure uses Times New Roman and
SimSun (to match the paper's Chinese typesetting); on other systems, edit the
`font.family` list in `plot_figure.py`.

## Reference

Dong Y, Cordonnier J-B, Loukas A. *Attention is not all you need: pure attention
loses rank doubly exponentially with depth.* ICML, 2021.
