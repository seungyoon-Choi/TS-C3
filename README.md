# Beyond Time Series: Integrating Categorical Context for Robust Time Series Classification

## Introduction
Implementation of **Beyond Time Series: Integrating Categorical Context for Robust Time Series Classification**.  
Context-aware time series classification framework designed to address decision boundary and class distribution heterogeneity. The key idea is to utilize contextual prompts and context-guided augmentation to establish robust, adaptive decision boundaries.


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
