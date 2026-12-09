<div align="center">

# Semantic-Drift-Prediction-with-Graph-Attention-GRU

### Predicting how a word's meaning moves across online communities

*RoBERTa embeddings · Graph Attention Network · GRU · Directional drift loss*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DGskywalker/Semantic-Drift-Prediction-with-Graph-Attention-GRU/blob/main/spatiotemporal_semantic_drift.ipynb)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![PyG](https://img.shields.io/badge/PyTorch_Geometric-3C2179?logo=pyg&logoColor=white)
![Hugging Face](https://img.shields.io/badge/🤗_Transformers-RoBERTa-FFD21E)
[![Paper](https://img.shields.io/badge/Paper-PDF-B31B1B?logo=adobeacrobatreader&logoColor=white)](paper/NNFL_Research_Paper.pdf)

<img src="results/figures/freedom_global.png" width="85%" alt="Predicted vs actual semantic drift of 'freedom' across subreddits"/>

<sub>Predicted (✕) vs actual (★) drift of <b>"freedom"</b> from t3 to t4 across five subreddits (PCA projection).</sub>

</div>

---

## 📌 Overview

Words don't change meaning at the same speed everywhere. *"Freedom"* in r/Libertarian and r/socialism can drift in very different directions, and slang like *"cap"* or *"rizz"* moves fast in some communities and not at all in others.

This project treats every community as a **node in a graph** and every time slice as a **step in a sequence**, and trains a spatiotemporal network to predict **where a word's meaning in each community will be next**. A model that anticipates drift could support content moderation, search and the monitoring of online language.

| | |
|---|---|
| 🧠 **Model** | Graph attention over communities + GRU over time + residual drift head |
| 📚 **Data** | Moral Foundations Reddit Corpus (political words) and a controlled slang corpus |
| 📏 **Baseline** | *No-change*: predict that the meaning at t4 equals t3 |
| 🏆 **Headline** | Beats the baseline in **20 / 20** political runs, with up to **8×** lower error |

---

## 🔁 Pipeline

```mermaid
flowchart LR
    A[("📚 Posts per<br/>community")] --> B["✂️ Split into<br/>t1 · t2 · t3 · t4"]
    B --> C["🤗 RoBERTa-base<br/>layers 8–10,<br/>sub-word average"]
    C --> D["📍 One 768-d meaning<br/>vector per<br/>community × step"]
    D --> E["🕸️ k-NN<br/>community graph"]
    E --> F["👁️ GAT layer<br/>(2 heads, per step)"]
    F --> G["🔄 GRU<br/>reads t1 → t3"]
    G --> H["➕ Residual drift head<br/>ŷ = LayerNorm(t3 + Δ)"]
    H --> I(["🎯 Predicted t4"])
    I -. "0.7·MSE + 0.3·cosine(direction)" .-> L{{"📉 Drift loss"}}

    style C fill:#FFF4CC,stroke:#E0A800
    style F fill:#DCFCE7,stroke:#16A34A
    style G fill:#FEF3C7,stroke:#D97706
    style H fill:#E0E7FF,stroke:#4F46E5
    style L fill:#FEE2E2,stroke:#DC2626
```

<details>
<summary><b>Step-by-step details</b></summary>

1. **Time slices.** For each community, posts containing the target word are split into four equal, ordered slices, t1 to t4.
2. **Contextual embeddings.** Each occurrence of the word is embedded with RoBERTa-base. The word's sub-word tokens (for example `r` + `izz`) and hidden layers 8–10 are averaged, then all occurrences in a slice are averaged into one **768-d centroid**.
3. **Graph.** A k-nearest-neighbour graph (k = 3 by default) links communities whose meanings are close at t1.
4. **Spatial mixing.** At every step a `GATConv` layer (2 heads) lets each community attend to its neighbours.
5. **Temporal modelling.** A GRU reads the three mixed steps.
6. **Residual drift head.** A linear layer predicts the *change* Δ, and the output is `LayerNorm(t3 + Δ)`.
7. **Loss.** `0.7 × MSE + 0.3 × cosine-embedding loss` on the drift direction (prediction − t3 vs actual − t3).
8. **Training.** Adam, lr 0.005, 150 epochs, seeds fixed for reproducibility.

</details>

---

## 📚 Data

| Experiment | Source | Communities | Words |
|:--|:--|:--|:--|
| 🏛️ **Political** | [Moral Foundations Reddit Corpus](https://huggingface.co/datasets/USC-MOLA-Lab/MFRC) (downloaded automatically) | Subreddits with ≥ 12 posts containing the word | `freedom` `tax` `government` `economy` |
| 🗣️ **Slang** | Controlled synthetic corpus built in the notebook | r/teenagers, r/GenZ, r/Millennials, r/GenX | `cap` `mid` `ohio` `rizz` |

In the slang corpus the younger communities shift from literal to slang usage halfway through, while the older ones keep the literal meaning, so the true drift is known.

---

## 📊 Results

### Model vs no-change baseline (mean over 5 seeds)

<div align="center">
<img src="results/figures/multiseed_model_vs_baseline.png" width="95%" alt="Model vs no-change baseline"/>
</div>

*Relative error* = model MSE ÷ no-change MSE. **Below 1 beats the baseline.**

| Dataset | Word | Model MSE | No-change MSE | Relative error | Direction cosine | Beat rate |
|:--|:--|--:|--:|--:|--:|:--:|
| 🏛️ Political | `freedom` | 0.0058 | 0.0483 | **0.12** | 0.93 | ✅ 5/5 |
| 🏛️ Political | `tax` | 0.0063 | 0.0221 | **0.28** | 0.87 | ✅ 5/5 |
| 🏛️ Political | `government` | 0.0044 | 0.0146 | **0.30** | 0.85 | ✅ 5/5 |
| 🏛️ Political | `economy` | 0.0107 | 0.0295 | **0.36** | 0.80 | ✅ 5/5 |
| 🗣️ Slang | `cap` | 0.0062 | 0.0126 | **0.49** | 0.75 | ✅ 5/5 |
| 🗣️ Slang | `rizz` | 0.0076 | 0.0070 | 1.09 | 0.74 | ⚠️ 3/5 |
| 🗣️ Slang | `mid` | 0.0276 | 0.0234 | 1.18 | 0.71 | ⚠️ 2/5 |
| 🗣️ Slang | `ohio` | 0.0226 | 0.0038 | 5.86 | 0.67 | ❌ 0/5 |

### 🧪 Ablation: does the graph help?

Averaged over words and seeds.

| Dataset | Variant | Relative error ↓ | Direction cosine ↑ | Beat rate |
|:--|:--|--:|--:|:--:|
| Political | GAT, k = 1 | 0.006 | 0.998 | 100% |
| Political | GAT, k = 3 (default) | 0.271 | 0.855 | 100% |
| Political | GAT, complete graph | 0.564 | 0.697 | 100% |
| Political | **GRU only (no GAT)** | 0.010 | 0.998 | 100% |
| Slang | GAT, k = 1 | 0.272 | 0.948 | 100% |
| Slang | GAT, k = 2 | 1.085 | 0.889 | 75% |
| Slang | GAT, k = 3 (complete, 4 nodes) | 2.073 | 0.731 | 55% |
| Slang | **GRU only (no GAT)** | 0.183 | 0.993 | 100% |

### 💡 Key findings

- ✅ On the political words the model beats the no-change baseline in **all 20 runs** and gets the drift direction right (cosine 0.80–0.93).
- ⚠️ On the slang corpus it often **predicts movement where little occurs**, most clearly for `ohio`.
- 🕸️ **Denser community graphs raise the error**, and removing the graph layer gives equal or lower error: neighbouring communities can blur each other's signal.
- 🔬 All scores are **in-sample fits**; out-of-sample forecasting is the natural next step.

---

## 🖼️ Drift maps

Each **global map** shows every community in one PCA plane: ● start (t3), ★ actual t4, ✕ predicted t4. Each **micro grid** zooms into one community per panel.

### 🏛️ Political words (Reddit)

| `freedom` | `tax` |
|:--:|:--:|
| <img src="results/figures/freedom_global.png" alt="freedom global"/> | <img src="results/figures/tax_global.png" alt="tax global"/> |
| **`government`** | **`economy`** |
| <img src="results/figures/government_global.png" alt="government global"/> | <img src="results/figures/economy_global.png" alt="economy global"/> |

<details>
<summary><b>Per-community micro-trajectories (political)</b></summary>

<img src="results/figures/freedom_micro.png" alt="freedom micro"/>
<img src="results/figures/tax_micro.png" alt="tax micro"/>
<img src="results/figures/government_micro.png" alt="government micro"/>
<img src="results/figures/economy_micro.png" alt="economy micro"/>

</details>

### 🗣️ Slang words (controlled corpus)

| `cap` | `mid` |
|:--:|:--:|
| <img src="results/figures/cap_global.png" alt="cap global"/> | <img src="results/figures/mid_global.png" alt="mid global"/> |
| **`ohio`** | **`rizz`** |
| <img src="results/figures/ohio_global.png" alt="ohio global"/> | <img src="results/figures/rizz_global.png" alt="rizz global"/> |

<details>
<summary><b>Per-community micro-trajectories (slang)</b></summary>

<img src="results/figures/cap_micro.png" alt="cap micro"/>
<img src="results/figures/mid_micro.png" alt="mid micro"/>
<img src="results/figures/ohio_micro.png" alt="ohio micro"/>
<img src="results/figures/rizz_micro.png" alt="rizz micro"/>

</details>

---

## 🚀 Getting started

**Option 1: Colab (recommended).** Click the *Open in Colab* badge, choose **Runtime → Change runtime type → T4 GPU**, then **Run all**.

**Option 2: Locally**

```bash
git clone https://github.com/DGskywalker/Semantic-Drift-Prediction-with-Graph-Attention-GRU.git
cd Semantic-Drift-Prediction-with-Graph-Attention-GRU
pip install -r requirements.txt
jupyter notebook spatiotemporal_semantic_drift.ipynb
```

A GPU is strongly recommended. Seeds are fixed, so runs are reproducible. The notebook writes figures to `figures/` and tables to `*.csv`; the copies used in the paper are in `results/`.

---

## 🗂️ Repository structure

```
📦 Semantic-Drift-Prediction-with-Graph-Attention-GRU
├── 📓 spatiotemporal_semantic_drift.ipynb   # full pipeline: data → model → experiments → figures
├── 📄 paper/
│   ├── NNFL_Research_Paper.pdf              # research paper
│   └── main.tex                             # LaTeX source (Elsevier elsarticle)
├── 📊 results/
│   ├── figures/                             # global + micro drift maps, summary plot
│   ├── political_results.csv                # single run, seed 42
│   ├── slang_results.csv                    # single run, seed 42
│   ├── political_post_counts.csv            # posts per word per subreddit
│   ├── multiseed_summary.csv                # 5-seed means
│   ├── multiseed_all_runs.csv
│   ├── ablation_summary.csv                 # graph ablation
│   └── ablation_all_runs.csv
├── requirements.txt
└── README.md
```

---

## 👥 Authors

**Divyansh Gupta · Kothapalli Sai Dhruv Shashank · Sarthak Tak · Nandan Hiren Panchal · Dhruv Joshi**

Department of Electrical and Electronics Engineering, BITS Pilani, Dubai Campus
*Course project for BITS F312 Neural Networks and Fuzzy Logic*

<div align="center">

⭐ If you found this useful, consider starring the repo!

</div>
