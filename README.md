<div align="center">

# RhythmFlow

### Bridging the Gap Between Functional Fluctuations and Neural Spikes Through Oscillatory Synchronization

**Tingting Dan** &nbsp;·&nbsp; **Guorong Wu**

University of North Carolina at Chapel Hill

[![Paper](https://img.shields.io/badge/paper-IEEE%20TMI%20(submitted)-1f6feb)](#citation)
[![Python](https://img.shields.io/badge/python-3.12-3776ab?logo=python&logoColor=white)](#installation)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4-ee4c2c?logo=pytorch&logoColor=white)](#installation)

[Overview](#overview) &nbsp;|&nbsp; [Results](#results) &nbsp;|&nbsp; [Installation](#installation) &nbsp;|&nbsp; [Data](#data) &nbsp;|&nbsp; [Training](#training) &nbsp;|&nbsp; [Evaluation](#evaluation) &nbsp;|&nbsp; [Citation](#citation)

</div>

<p align="center">
  <img src="assets/overview.png" width="90%" alt="RhythmFlow overview">
</p>
<p align="center"><sub>
  <b>(a)</b> RhythmFlow adds a static anatomy term, an EEG residual and an EEG-blind correction flow in the latent space of a frozen 3-D VAE.
  <b>(b)</b> The VibeSync rhythm-gated encoder. <b>(c)</b> The VibeSync correction flow.
</sub></p>

## Overview

RhythmFlow generates 4-D fMRI from EEG and structural MRI. A generator that is given both can lean on the anatomy and ignore the EEG, and whether it does so is rarely measured. We wanted a model in which this can be checked on the trained network. The fMRI latent is therefore split into three additive terms, each restricted to one job,

$$
\widehat{\mathbf Z}_1 = \mathbf A(\mathbf M) + \mathbf D(\mathbf E) + \mathbf C_\theta,
\qquad
\mathrm{mean}_T(\mathbf D) = \mathrm{mean}_T(\mathbf C_\theta) = \mathbf 0 .
$$

| Term | Input | Role |
| :-- | :-- | :-- |
| $\mathbf A(\mathbf M)$ &nbsp; anatomy | sMRI only | time-invariant baseline, broadcast over the $T$ frames |
| $\mathbf D(\mathbf E)$ &nbsp; EEG residual | EEG only | deterministic low-rank fluctuations driven by the VibeSync encoder |
| $\mathbf C_\theta$ &nbsp; correction flow | neither | stochastic flow-matching correction |

**VibeSync.** The EEG encoder and the correction flow share one mechanism, oscillatory synchronization. Oscillators sit on a learned electrode graph and couple their phases. A spiking integrator, gated by that rhythm, turns them into zero-referenced EEG tokens. The encoder is small (0.08 M parameters) and sparse: its spiking units fire in 0.7% to 2.5% of unit-steps.

**EEG-swap test.** Only $\mathbf D$ sees the EEG, so swapping the input EEG changes $\mathbf D$ and nothing else. We fix the noise, swap the EEG, and ask whether the matched EEG explains the observed fMRI better than time-shifted EEG of the same run or EEG of another subject. Significance comes from a permutation test (5,000 permutations) against within-run, task-matched and window-matched nulls. The model is not retrained for any of this.

## Results

<p align="center">
  <img src="assets/heldout.png" width="100%" alt="EEG specificity on held-out subjects">
</p>
<p align="center"><sub>
  EEG specificity on held-out subjects of ds002338. <b>(a)</b> Leave-one-subject-out. <b>(b)</b> Five-fold subject cross-validation against cross-subject nulls. <b>(c)</b> Regional BOLD decoded from the generated fMRI, driven by other windows of the run (hollow) or by the matched EEG (filled).
</sub></p>

| Cohort | Protocol | Held-out subjects where matched EEG wins |
| :-- | :-- | :--: |
| ds002338 | five-fold subject cross-validation | **14 / 17** |
| ds002338 | leave-one-subject-out | **15 / 17** |
| ds002336 | held-out test subjects | **9 / 10** |

The effect survives decoding. Regional BOLD decoded from the generated volumes follows the matched EEG more closely than other windows of the same run in 10 of 10 subjects of ds002336 and 16 of 17 of ds002338. NeuroBOLT, trained on the same folds, depends far less on the matched EEG.

A single conditional flow with the same backbone shows none of this (0 of 15 subject-seed tests over the two cohorts), so the specificity comes from the factorization.

On the Healthy Brain Network (1,152 subjects), RhythmFlow has the highest subject-generalization RSA-ROI and the lowest voxel error among the generators we compared.

<p align="center">
  <img src="assets/generation.png" width="100%" alt="Generated fMRI for an unseen HBN subject">
</p>
<p align="center"><sub>
  Generated fMRI for an unseen HBN subject. <b>(a)</b> Target, RhythmFlow and a single-flow baseline, with the voxel-wise absolute error. <b>(b)</b> Region-by-region similarity, target in the upper and model in the lower triangle. <b>(c)</b> Subject-generalization RSA-ROI of all 92 development subjects.
</sub></p>

## Installation

```bash
git clone https://github.com/Dandy5721/Rhythm_Flow.git
cd Rhythm_Flow
pip install -r requirements.txt
```

The code was tested with Python 3.12 and PyTorch 2.4 on NVIDIA GPUs. Run all commands from the repository root.

RhythmFlow works in the latent space of the pretrained 3-D VAE of the NEST benchmark. Set `NEST_ROOT` to a clone of that repository, or point `VAE_CHECKPOINT` to the VAE weights. [FSL](https://fsl.fmrib.ox.ac.uk/fsl/) is needed to register the sMRI of the simultaneous cohorts.

## Data

| Dataset | Source | Subjects |
| :-- | :-- | :-- |
| Healthy Brain Network (HBN) | EEG: OpenNeuro ds005505 to ds005510, ds005512, ds005514 to ds005516. MRI: HBN in BIDS layout | 1,152 (1,021 train, 39 validation, 92 development) |
| Simultaneous EEG-fMRI | OpenNeuro [ds002336](https://openneuro.org/datasets/ds002336) and [ds002338](https://openneuro.org/datasets/ds002338) | 10 and 17 |

The subject splits and cross-validation folds are in `splits/`. To build the latent caches:

```bash
# HBN
python -m rhythm_flow.data.hbn_preprocess --eeg_root <hbn_eeg> --bids_root <hbn_bids> \
    --out_dir <hbn_cache> --sources splits/hbn_sources.json

# Simultaneous EEG-fMRI
python -m rhythm_flow.data.simultaneous_targets --raw_root <openneuro> --out_dir <data_root>
python -m rhythm_flow.data.simultaneous_align --dataset ds002336 --raw_root <openneuro> --data_root <data_root> --with_smri
python -m rhythm_flow.data.simultaneous_align --dataset ds002338 --raw_root <openneuro> --data_root <data_root> --with_smri
```

## Training

```bash
# simultaneous EEG-fMRI (ds002336, ds002338, or multi for both)
python -m rhythm_flow.train.fit_anatomy simultaneous --data_root <data_root> --split splits/ds002336.json --output kernels/ds002336.pt
python -m rhythm_flow.train.train_simultaneous --cohort ds002336 --data_root <data_root> \
    --save_dir runs/ds002336_rhythm_flow/seed2027 --seed 2027

# HBN
python -m rhythm_flow.train.train_hbn --cache_dir <hbn_cache> --save_dir runs/hbn_rhythm_flow/seed0 --seed 0
```

The defaults are the settings of the paper, which averages three seeds. `--split splits/ds002338_cv_fold0.json` trains one cross-validation fold. `--variant` trains the ablations and baselines of the paper:

| `--variant` | Model |
| :-- | :-- |
| `full` | RhythmFlow (default) |
| `smri_only` | anatomy and correction flow, no EEG |
| `conditional_flow` | single conditional flow with the same backbone |
| `kuramoto`, `cnn`, `transformer` | other EEG encoders in place of VibeSync |
| `no_rhythm_gate`, `no_zero_ref`, `no_stopgrad`, `no_encoder_coupling`, `no_leeg` | component ablations |
| `learnable_hrf` | learnable hemodynamic response |

`train_simultaneous` also runs under `torchrun` for multi-GPU training.

## Evaluation

```bash
# generation metrics under each EEG condition
python -m rhythm_flow.eval.evaluate_simultaneous --run_dir runs/ds002336_rhythm_flow/seed2027 --data_root <data_root> \
    --split splits/ds002336.json --kernel kernels/ds002336.pt --output results/simultaneous/rsa/ds002336_s2027.json

# EEG-swap permutation test
python -m rhythm_flow.eval.permutation --run_dir runs/ds002336_rhythm_flow/seed2027 --data_root <data_root> \
    --split splits/ds002336.json --output results/simultaneous/perm/ds002336_s2027.json

# HBN generation (temporal, subject and joint generalization)
python -m rhythm_flow.eval.evaluate_hbn --run_dir runs/hbn_rhythm_flow/seed0 --cache_dir <hbn_cache> \
    --kernel kernels/hbn_old.pt --output results/hbn/rhythm_flow_seed0.json
```

Add `--eval_split test` with a cross-validation split to evaluate held-out subjects.

## Reproducing the paper

The scripts in `scripts/` run every model, seed and analysis of the paper and skip what is already done.

```bash
export SIMULT_RAW=<openneuro> SIMULT_DATA=<data_root> HBN_CACHE=<hbn_cache>

scripts/train_anatomy.sh                  # closed-form anatomy term of every split (CPU)
scripts/train_simultaneous.sh             # Table I and the ablations of Fig. 3
scripts/train_heldout.sh                  # cross-validation and leave-one-subject-out models of Fig. 2
scripts/train_hbn.sh                      # RhythmFlow on HBN
scripts/train_hbn_baselines.sh            # single-flow generators, ROI predictor, NeuroBOLT

scripts/prepare_simultaneous.sh           # lag-sweep windows and confound regressors (needs FSL)
scripts/eval_simultaneous_validation.sh   # Table I, Fig. 3, effect size
scripts/eval_simultaneous_heldout.sh      # Fig. 2
scripts/eval_hbn.sh                       # Table II

python -m rhythm_flow.eval.summary --results results/simultaneous   # prints Table I and the statistics
scripts/figures.sh                        # Figs. 2 to 4
```

The NeuroBOLT baselines need `NEUROBOLT_ROOT`, a clone of its official repository. `scripts/prepare_hbn.sh` builds the optional aligned sMRI inputs of the last rows of Table II. The regional BOLD of Fig. 2(c) was decoded on a GPU, and CPU decoding gives slightly different values. `python -m pytest tests` runs the unit tests.

## Citation

If you find this work useful, please cite

```bibtex
@misc{dan2027rhythmflow,
  title  = {{RhythmFlow}: Bridging the Gap Between Functional Fluctuations and Neural Spikes
            Through Oscillatory Synchronization},
  author = {Dan, Tingting and Wu, Guorong},
  note   = {Manuscript submitted to IEEE Transactions on Medical Imaging},
  year   = {2027}
}
```

## Acknowledgments

This work was supported by the National Institutes of Health (AG091653, AG068399, AG084375, AG101633) and the Foundation of Hope. We thank the authors of the NEST benchmark for the pretrained 3-D VAE, the authors of NeuroBOLT for their official implementation, and the Healthy Brain Network and OpenNeuro for sharing the data.
