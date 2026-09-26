# Rhythm Flow

Code for *Rhythm Flow: Bridging the Gap Between Functional Fluctuations and
Neural Spikes Through Oscillatory Synchronization* (anonymous submission).

Rhythm Flow generates a 16-frame fMRI latent from EEG and the subject's sMRI
as three additive terms:

    Z_hat = A(sMRI) (x) 1_T + P0( D(EEG) + C_theta )

* **A**: a time-invariant anatomy branch that sees only the sMRI.
* **D**: a deterministic low-rank EEG residual that sees only the EEG,
  through the **VibeSync** encoder (spherical phase coupling + rhythm-gated
  spiking integrator).
* **C_theta**: a correction flow that sees neither modality. It has the same
  VibeSync backbone and is trained on a stop-gradient correction coordinate.

Because C_theta never sees the EEG, correct-versus-control EEG differences of
a trained model are differences of D. This is the paired EEG-conditioning
evaluation of the paper.

**Please read [DISCREPANCIES.md](DISCREPANCIES.md).** The release reproduces
the code behind the paper's numbers exactly, including behaviour that differs
from the paper text. Every such difference is listed there, and the code
comments point to it (`D-xx`). [CHECKPOINT_RULES.md](CHECKPOINT_RULES.md)
explains which checkpoint each table uses and the `--checkpoint_rule` flag.

## Repository layout and mapping to the paper

| Paper | Code |
|---|---|
| Eq. 4 (RSPC), Eq. 5 (rhythm-gated LIF), App. C.3 | `rhythm_flow/models/vibesync.py` (`RSPCOscillator`, `RhythmGatedSpikingRNN`, `SpikingReadout`, `VibeSyncEEGEncoder`) |
| Zero-referencing F_E(E) - F_E(0) | `rhythm_flow/models/rhythm_flow.py::RhythmFlow.encode_eeg` |
| Eq. 7, EEG residual D, L_orth, L_smooth | `rhythm_flow/models/eeg_residual.py` |
| Static anatomy branch A | `rhythm_flow/models/anatomy.py` |
| P0, noise endpoint | `rhythm_flow/models/ops.py` |
| Correction flow C_theta (Sec. 2.3, App. C.4) | `rhythm_flow/models/correction_flow.py` |
| Correction coordinate (Eq. 8), composition (Eq. 9), sampler (Eq. 13), paired identity (Eq. 11) | `rhythm_flow/models/rhythm_flow.py` (`decompose_prediction`, `compose`, `integrate_correction`, `paired_predictions`) |
| Losses (Eqs. 10, 12, 14; App. C.5: L_fc, L_gap) | `rhythm_flow/train/losses.py` |
| Training (simultaneous / HBN) | `rhythm_flow/train/train_simultaneous.py`, `rhythm_flow/train/train_hbn.py` |
| rho (Sec. 2.4) | `rhythm_flow/metrics/scores.py` |
| Benchmark metrics (MSE, PSNR, SSIM, RSA-ROI with the 64-block partition and the 1e-8 zero rule) | `rhythm_flow/metrics/benchmark.py` |
| Table 1 RSA-ROI, CV tables (a) | `rhythm_flow/eval/evaluate_simultaneous.py` |
| Permutation test (App. D; Table 1 advantages, Table 5, Fig. 2, CV (b)(c)) | `rhythm_flow/eval/permutation.py`, `rhythm_flow/metrics/permutation.py` |
| Table 2 Rhythm Flow row, checkpoint-rule table | `rhythm_flow/eval/evaluate_hbn.py` |
| Table 2 single-flow generators | `rhythm_flow/models/single_flow.py`, `rhythm_flow/train/train_single_flow.py`, `rhythm_flow/eval/evaluate_single_flow.py` |
| Table 2 mean template | `rhythm_flow/eval/template_baseline.py` |
| Table 2 ROI predictor | `rhythm_flow/models/roi_predictor.py`, `rhythm_flow/models/kuramoto.py`, `rhythm_flow/train/train_roi_predictor.py`, `rhythm_flow/eval/evaluate_roi_predictor.py` |
| Table 2 NeuroBOLT (official code fine-tuned from LaBraM on the ROI targets) | `baselines/neurobolt_hbn.py` |
| Tables 1, 2, 5, CV tables, checkpoint-rule table (aggregation, Wilcoxon / sign tests) | `rhythm_flow/eval/tables.py` |
| Fig. 2 | `rhythm_flow/figures/fig2_permutation.py` |
| Fig. 3 | `rhythm_flow/figures/fig3_select_subject.py`, `fig3_generation_data.py`, `fig3_generation_plot.py` |
| App. A figures | `rhythm_flow/figures/appendix_cohort.py` |
| HBN cohort, split, preprocessing | `rhythm_flow/data/hbn_discovery.py`, `hbn_preprocess.py`, `hbn_dataset.py`, `splits.py`, `splits/hbn_v2_cohort.json`, `splits/hbn_v2_sources.json` |
| Simultaneous cohorts: fMRI targets, R128 alignment, FLIRT sMRI, loader with within-run / cross-subject controls | `rhythm_flow/data/simultaneous_targets.py`, `simultaneous_align.py`, `simultaneous_dataset.py`, `splits/ds00233*_vibe_*.json` |
| ROI-level cache (ROI predictor) | `rhythm_flow/data/roi_cache.py`, `roi_dataset.py` |
| Hyperparameters of every run (Table 6) | `configs/experiments/*.yaml` |
| Checkpoint rules | `rhythm_flow/checkpoints.py`, `CHECKPOINT_RULES.md` |

## Installation

Python 3.12 with a CUDA GPU (the paper runs used 48-GB GPUs).

    pip install -r requirements.txt

Install PyTorch 2.4 for your CUDA version first if pip does not select the
right build (the paper runs used `torch==2.4.0+cu121`). FSL (`flirt`,
`fslmaths`) is needed only to prepare the simultaneous cohorts; version
6.0.7 was used.

The frozen 3-D VAE and the attention/convolution blocks of the single-flow
baselines come from the tri-modal HBN benchmark repository
[link withheld for anonymous review]. Clone it and set `benchmark_root`
(`lib/latent_diffusion/{vae,ldm_utils,denoiser}.py` and the weights
`lib/latent_diffusion/parameters/vae_brats.pth`, 55,636,938 bytes,
sha256 `152246063677c8abc8c1b47c97c33bb59c830378611afdbac08a0d2c5d9d8c23`).

The NeuroBOLT row of Table 2 needs the official NeuroBOLT repository (commit
`b51b966`), its Python requirements (e.g. `timm`) and the released LaBraM-base
weights. None of them are redistributed. `baselines/neurobolt_hbn.py` adapts
NeuroBOLT to the HBN task (channel mapping, amplitude scaling, 16-s crops,
joint 16x64 head; see its docstring and the paper appendix).

## Configuration

    cp configs/paths.example.yaml configs/paths.yaml    # then edit

All data locations come from this file, or from the file named by
`RHYTHM_FLOW_PATHS`. Experiment files in `configs/experiments/` hold the
hyperparameters of each paper run and refer to the path keys as `${key}`.
Command-line flags override both. Run commands from the repository root with
the repository on `PYTHONPATH` (the scripts do this).

## Data

**HBN.**
- Resting-state EEG: the OpenNeuro HBN EEG releases ds005505-ds005510,
  ds005512 and ds005514-ds005516 (`*RestingState_eeg.set`, 129 channels,
  500 Hz). Release 7 (ds005511) was not used.
- T1w and resting-state BOLD: the BIDS-curated HBN MRI
  (`sub-*/ses-*/{anat,func}`, with `study-HBN_desc-participants.tsv`).
- `splits/hbn_v2_cohort.json` lists the 1152 subjects and their split: 1021
  training, 39 validation and 92 development subjects. These are the
  benchmark's validation and test lists intersected with the subjects that
  have all three modalities.
- `splits/hbn_v2_sources.json` pins the source file of every subject.

**Simultaneous cohorts.**
- OpenNeuro ds002336 (v2.0.2) and ds002338 (v2.0.1), including
  `derivatives/sub-*/eeg_pp` (artifact-corrected EEG), the raw BOLD and the T1w.
- Split manifests: `splits/ds002336_vibe_residual.json` (6/2/2 subjects),
  `splits/ds002338_vibe_residual.json` (11/3/3), and the five CV folds of each cohort.

**Preparation** (`scripts/prepare_data.sh`; GPU for the VAE, FSL for the sMRI):

    python -m rhythm_flow.data.hbn_preprocess --sources splits/hbn_v2_sources.json --resume
    python -m rhythm_flow.data.simultaneous_targets --datasets ds002336 ds002338
    python -m rhythm_flow.data.simultaneous_align --dataset ds002336 --with-smri
    python -m rhythm_flow.data.simultaneous_align --dataset ds002338 --with-smri
    python -m rhythm_flow.data.roi_cache --stage extract  --out_dir <hbn_roi_cache_dir>
    python -m rhythm_flow.data.roi_cache --stage finalize --out_dir <hbn_roi_cache_dir>

Preprocessing details that the paper does not state are listed in
DISCREPANCIES.md (D-23, D-24).

## Reproducing the paper

Every script reads `configs/paths.yaml`, trains unless `TRAIN=0` is set, and
then evaluates and aggregates.

| Result | Script | Compute (one 48-GB GPU unless noted) |
|---|---|---|
| Table 1 (RSA-ROI) | `scripts/reproduce_table1.sh` | 15 training runs: ~4 h (ds002336), ~7 h (ds002338), ~9 h (multi) each; evaluation ~15-60 min per checkpoint |
| Table 1 (advantages), Table 5 | `scripts/reproduce_permutation.sh` | ~2-15 min per checkpoint |
| Fig. 2 | `scripts/reproduce_fig2.sh` | seconds (CPU) |
| CV appendix (both cohorts) | `scripts/reproduce_cv.sh` | 25 training runs + test-set evaluations |
| Table 2, checkpoint-rule table | `scripts/reproduce_table2.sh` | Rhythm Flow: 3 runs of ~10 h (early stop at epochs 55-60); single-flow: 4 GPUs per variant (~9 h for `smri_only`, several days for the EEG variants at 300 epochs); ROI predictor: 2 GPUs, ~5 h; NeuroBOLT: 3 seeds x 20 epochs |
| Fig. 3 | `scripts/reproduce_fig3.sh` | minutes |
| App. A figures | `scripts/reproduce_appendix_figures.sh` | minutes (CPU) |

Individual steps, for example:

    python -m rhythm_flow.train.train_simultaneous --config configs/experiments/ds002336_full.yaml --seed 2027 --save_dir runs/ds002336_full/seed2027
    python -m rhythm_flow.eval.evaluate_simultaneous --run_dir runs/ds002336_full/seed2027 --checkpoint_rule conditioning_gap \
        --fmri_cache_dir <simult_cache_root>/ds002336 --aligned_dir <simult_cache_root>/ds002336_aligned \
        --split_manifest splits/ds002336_vibe_residual.json --output results/simultaneous/voxel_full_seed0_on_ds002336.json
    python -m rhythm_flow.train.train_hbn --config configs/experiments/hbn_rhythm_flow.yaml --seed 0 --save_dir runs/hbn_rhythm_flow/seed0
    python -m rhythm_flow.eval.evaluate_hbn --run_dir runs/hbn_rhythm_flow/seed0 --checkpoint_rule last --out_json results/hbn/rhythm_flow_seed0_last.json

Seeds: Table 1 uses training seeds 2027, 1 and 2 (reported as seeds 0/1/2),
the CV runs seed 2027, and HBN seeds 0, 1 and 2. The voxel evaluator uses
generation seeds 17, 29 and 43, and the permutation test uses generation
seed 17 with 5000 permutations.

**Expected variation.**
- Training is not bitwise reproducible on GPU.
- The simultaneous evaluators do not seed the global RNG, so the random
  oscillator phases differ between runs (DISCREPANCIES.md D-27). Pass
  `--torch_seed` for repeatable evaluations. The paper runs did not.
- The HBN evaluators are seeded per condition.

## How the release was checked

- **Models.** For a given seed the random initialisation is identical to the
  original research code, and so are all outputs of Rhythm Flow, the
  single-flow variants and the ROI predictor (bitwise, GPU). Every paper
  checkpoint loads with `strict=True`.
- **Training.** Losses and gradients of the simultaneous and HBN objectives
  are bitwise identical on real batches.
- **Evaluators.**
  - The simultaneous evaluator and the permutation test give bitwise-identical
    JSON outputs to the original scripts under the same RNG seed.
  - The HBN evaluator reproduces the paper's per-subject values of the
    reported checkpoints (6 decimals).
  - The single-flow evaluator reproduces the `kuramoto` per-subject values.
  - The NeuroBOLT adaptation script was run for one epoch on a small cache
    (smoke test). The NeuroBOLT row of Table 2 is reproduced from the
    original result files.
- **Tables and figures.**
  - `python -m rhythm_flow.eval.tables {table1,perm,cv,table2,rules} --legacy`
    reproduces every table from the original result files, except the
    labelling issue D-15.
  - Figs. 2 and 3 and the App. A figures re-drawn from those files give PNG
    files identical to the originals. The PDFs differ only in the creation
    date (Figs. 2 and 3, cohort figure) or in the raster encoding of the
    embedded images (multimodal-samples figure).
- **Not verified.** No full training run was repeated with the release.
  The data-preparation scripts are faithful copies with configurable paths,
  and the original versions were verified against the caches.

## License

MIT (see LICENSE).
