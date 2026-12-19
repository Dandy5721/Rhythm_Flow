# RhythmFlow

Code for *RhythmFlow: Bridging the Gap Between Functional Fluctuations and Neural Spikes Through Oscillatory Synchronization*, by Tingting Dan and Guorong Wu (University of North Carolina at Chapel Hill).

## Setup

```
pip install -r requirements.txt
```

RhythmFlow works in the latent space of the pretrained 3-D VAE of the NEST benchmark. Set `NEST_ROOT` to a clone of that repository (`VAE_CHECKPOINT` can point to the VAE weights elsewhere). FSL is needed to register the sMRI of the simultaneous cohorts.

## Data

- **HBN**: EEG from OpenNeuro ds005505-ds005510, ds005512 and ds005514-ds005516, and the HBN MRI in BIDS layout. `splits/hbn_cohort.json` gives the split (1021 train, 39 val, 92 dev).
- **Simultaneous EEG-fMRI**: OpenNeuro ds002336 and ds002338. The splits and cross-validation folds are in `splits/`.

```
python -m rhythm_flow.data.hbn_preprocess --eeg_root <hbn_eeg> --bids_root <hbn_bids> --out_dir <hbn_cache> --sources splits/hbn_sources.json
python -m rhythm_flow.data.simultaneous_targets --raw_root <openneuro> --out_dir <data_root>
python -m rhythm_flow.data.simultaneous_align --dataset ds002336 --raw_root <openneuro> --data_root <data_root> --with_smri
```

Run the last command again with `--dataset ds002338`.

## Training

```
python -m rhythm_flow.train.train_hbn --cache_dir <hbn_cache> --seed 0 --save_dir runs/hbn
python -m rhythm_flow.train.train_simultaneous --cohort ds002336 --data_root <data_root> --save_dir runs/ds002336
```

The defaults are the settings of the paper, which averages three seeds. `--cohort` can also be `ds002338` or `multi`, and `--variant no_flow` or `--variant no_eeg` trains the ablations (evaluate `no_eeg` with `--checkpoint_rule val_loss`).

## Evaluation

```
python -m rhythm_flow.eval.evaluate_hbn --run_dir runs/hbn --cache_dir <hbn_cache> --output hbn.json
python -m rhythm_flow.eval.evaluate_simultaneous --run_dir runs/ds002336 --dataset ds002336 --data_root <data_root> --output ds002336.json
python -m rhythm_flow.eval.permutation --run_dir runs/ds002336 --dataset ds002336 --data_root <data_root> --output ds002336_perm.json
```

Add `--eval_split test` to evaluate the held-out subjects of the simultaneous cohorts.
