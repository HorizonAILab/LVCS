<h1 align="center">🔷 LVCS</h1>
<h3 align="center">Label-View Adaptive Classifier Synthesis with Discriminative Margin Learning for Multi-View Classification</h3>

<!-- <p align="center">Authors<br>Affiliations</p> -->

<p align="center"><a href="#-abstract">Abstract</a> &nbsp; · &nbsp; <a href="#-motivation">Motivation</a> &nbsp; · &nbsp; <a href="#-framework">Framework</a> &nbsp; · &nbsp; <a href="#-quick-start">Quick start</a> &nbsp; · &nbsp; <a href="#-file-tree">File Tree</a></p>

## 📖 Abstract

Multi-view classification (MVC) aims to exploit complementary and view-specific information across heterogeneous views to enhance classification performance. However, the discriminative capability of individual views varies across class labels, i.e., a view that is highly informative for one label may be less discriminative for another, showing the label–view dependency.  Existing methods predominantly rely on feature concatenation, shared representation learning or decision-level fusion to integrate heterogeneous views, exploiting shared information or modeling global view contributions. These methods not only overlook fine-grained label–view dependencies but also suffer from rigid label supervision, which limits their ability to adaptively refine inter-label separation. These limitations lead to insufficient exploitation of label-specific discriminative information and hinder the construction of clear decision boundaries under complex label distributions, thereby degrading the classification performance.

To address these limitations, we propose the <b>L</b>abel–<b>V</b>iew <b>A</b>daptive <b>C</b>lassifier <b>S</b>ynthesis (LVCS), a novel multi-view classification method incorporating discriminative margin learning that shifts the conventional fusion scheme from view- or sample-level integration to label-adaptive classifier synthesis. Specifically, LVCS constructs unique linear classifiers for each label–view pair to explicitly model label–view dependencies. The adaptive discriminative margin learning is incorporated into each classifier to enhance inter-class separation. Subsequently, a label–view fusion matrix is introduced to adaptively synthesize the learned classifiers, thereby exploiting complementary and view-specific discriminative information across views for individual labels.

To solve the resulting non-convex optimization problem, we develop an efficient alternating optimization algorithm and prove the convergence of its objective values and the convergence of the parameter sequence to a unique stationary point.  Furthermore, we derive a Rademacher complexity-based generalization error bound for LVCS, providing the generalization advantages of the proposed classifier synthesis mechanism.

Extensive experiments on synthetic and real-world datasets indicate the effectiveness, robustness, and superior classification performance of LVCS. Its application to multi-omics cancer subtype classification further validates its practical potential.

## 🔎 Motivation

![Motivation of LVCS](assets/motivation.png)

The key challenges addressed by our LVCS and its performance.

**(a)** Different labels exhibit unique degrees of dependency on different views for prediction, illustrating label-view dependency.

**(b)** Samples with weakly discriminative structures exhibit inter-label overlap and ambiguous inter-label boundaries in the original feature subspace, compared with ideal label distributions.

**(c)** $t$-SNE visualizations of original multi-view features and LVCS representations, together with the accuracy comparison on the simulated multi-view data.

## 📐 Framework

![Framework](assets/framework.png)

Overview of the proposed LVCS framework.

**(a)** Label-view Classifier Learning.

**(b)** Classifier Synthesis.

**(c)** Discriminative Margin Learning.

The three components are jointly optimized by minimizing the squared discrepancy between the synthesized score and the dragged target.

## ⚡ Quick start

Open `LVCS/` in MATLAB with Bioinformatics Toolbox and Statistics and Machine Learning Toolbox installed. Run

```matlab
run('demo/run_demo.m')
```

The demo reports accuracy and ROC AUC for [LVCS](src/LVCS.m) and [LVCS_Adam](src/LVCS_Adam.m).

### Datasets

**Default dataset** · `expert_views_data.mat` contains five 500 × 200 views (`X`, 1 × 5 cell array) and 500 labels (`gnd`, 500 × 1), with 100 samples per class.

**Other datasets** · Place the MAT file in `datasets/` and set `dataset` in [run_demo.m](demo/run_demo.m) to its filename without `.mat`. Each cell `X{v}` holds a samples × features matrix. Match the row order across views and the label vector `gnd` (class IDs 1 through C).

## 🗂️ File Tree

```text
LVCS/
├── assets/
│   ├── framework.png
│   └── motivation.png
├── datasets/
│   └── expert_views_data.mat
├── demo/
│   └── run_demo.m
├── src/
│   ├── LVCS.m                # Original version
│   ├── LVCS_Adam.m           # Adam-accelerated branch
│   ├── select_parameters.m   # Cross-validation
│   ├── predict_labels.m      # Prediction
│   ├── OnehotLabel.m
│   ├── my_MultiClassAUC.m
│   └── my_AUC.m
└── README.md
```
