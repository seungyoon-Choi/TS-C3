# When Context Matters: Addressing Contextual Heterogeneity in Time Series Classification

## Introduction
Implementation of **When Context Matters: Addressing Contextual Heterogeneity in Time Series Classification**.  
Context-aware time series classification framework designed to address decision boundary and class distribution heterogeneity. The key idea is to utilize contextual prompts and context-guided augmentation to establish robust, adaptive decision boundaries.

<p align="center">
  <img src="figures/architecture.png" alt="Overall framework of TS-C3" width="100%">
</p>

Real-world time series often come with categorical exogenous features (e.g., patient profiles, machine settings), and each combination of them defines a **context group**. TS-C3 targets two forms of heterogeneity induced by these contexts:
- **Decision boundary heterogeneity**: similar temporal patterns can belong to different classes depending on the context group.
- **Class distribution heterogeneity**: the head/tail class ratio varies widely across context groups, so global re-weighting or resampling over- or under-emphasizes tail classes in a given group.

Instead of jointly optimizing the context encoding with the downstream task, TS-C3 **decouples context learning from classification**:
- **Backbone encoder $E$**: a backbone-agnostic time series encoder (a self-supervised encoder or a pretrained foundation model) maps each series to a representation $\mathbf{z}$ and is kept frozen afterwards.
- **(a1) Contextual Prompt Construction**: each categorical feature is embedded by a look-up table $E_m$, and an MLP $\mathcal{F}$ aggregates them into a contextual prompt $\mathbf{p}$. A ranking loss aligns $\mathbf{p}$ with the representations of its own context group, so the prompt summarizes the group's distribution.
- **(a2) Context-guided Augmentation**: a tail generator (transition encoder T-ENC / decoder T-DEC) learns a context- and class-conditioned shift $\boldsymbol{\delta}$ from a head representation to a tail representation, using head samples as a reference and a separate canvas (cross-injection). At generation time, $\boldsymbol{\delta}$ is borrowed from prompt-similar context groups $\mathcal{S}$ and applied to head samples of the target group, which synthesizes context-specific tail representations even for groups with very few tail samples.
- **(b) Context-aware Classification**: the classifier $G$ takes the concatenation $[\mathbf{p} \,\|\, \mathbf{z}]$ and is trained on the real data plus the synthetic tail representations ($\mathcal{D}_{train} \cup \mathcal{D}_{aug}$), while all other modules stay frozen.

Since prompts and augmentation operate only on the encoder output, TS-C3 can be combined with various time series encoders without modifying their architectures.


## Basics
1. The overall training code for TS-C3 is in `TS-C3.py`.
2. The main framework code is in `models/framework.py`.
3. Various backbone architectures are in `utils/backbone_network.py`.


## Dataset
You can download the datasets (MIMIC-III, PTB-XL, Home Credit, Sleep-EDF, OpenPack) from the following links.
1. MIMIC-III
  https://physionet.org/content/mimiciii/1.4/
2. PTB-XL
  https://physionet.org/content/ptb-xl/1.0.3/
3. Home Credit
  https://www.kaggle.com/c/home-credit-default-risk
4. Sleep-EDF
  https://physionet.org/content/sleep-edfx/1.0.0/
5. OpenPack
  https://open-pack.github.io/

For comprehensive details regarding the preprocessing pipeline, please refer to the `preprocessing/` folder.

## Requirments
- Python version: 3.10.14
- Pytorch version: 2.2.2
- Numpy version: 1.26.4


## Arguments
- `--data:` Name of data.<br>
	- usage example :`--data mimic-iii`
- `--n_levels:` Number of categorical features.<br>
	- usage example : `--n_levels 5`
- `--d_model:`  Embedding dimension of the model.<br>
	- usage example :`--d_model 128`
- `--backbone network:` Backbone Network (i.e., \mathbf{E}(\cdot)).<br>
	- usage example :`--backbone_network tst`
- `--lr:` Learning rate.<br>
	- usage example : `--lr 0.0005`
- `--num_classes:` Number of classes.<br>
	- usage example : `--num_classes 2`
- `--batch_size:` A hyperparameter that controls the contribution of the backward knowledge transfer for Task 1.<br>
	- usage example : `--batch_size 128`



## Source code of the baseline
- The source code of the baseline is referenced from:
  - Tide: https://github.com/thuml/Time-Series-Library/blob/main/models/TiDE.py
  - TSMixer: https://github.com/ditschuk/pytorch-tsmixer
  - TimeXer: https://github.com/thuml/TimeXer
  - InstructTime: https://github.com/Mingyue-Cheng/InstructTime


## Citation
If you find this work useful, please cite our paper:
```bibtex
@inproceedings{choi2027tsc3,
  title     = {When Context Matters: Addressing Contextual Heterogeneity in Time Series Classification},
  author    = {Choi, Seungyoon and Kim, Hyunchul and Kim, Yerin and Lee, Sangheon and Park, Chanyoung},
  booktitle = {Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1},
  series    = {KDD '27},
  year      = {2027},
  address   = {San Jose, CA, USA},
  publisher = {Association for Computing Machinery},
  doi       = {10.1145/3862868.3871200}
}
```
