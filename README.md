# LDI-MSA: Evaluating Latent Diffusion Imputation for Frozen Multimodal Sentiment Classifiers

Code for the paper *LDI-MSA: Evaluating Latent Diffusion Imputation for Frozen Multimodal Sentiment Classifiers*.

LDI-MSA fills in lost modalities or lost frames in the latent space of a frozen autoencoder, in front of a frozen sentiment classifier. The repository contains the imputer, the baselines, the evaluation protocol and the scripts that produce every table and figure of the paper.

![Overview of LDI-MSA and the evaluation protocol](figures/fig_pipeline.png)

## Method in brief

1. A frozen autoencoder (encoder E, decoder D) maps the features of each stream (text, audio, vision) to a latent.
2. A binary loss mask M marks the lost frames. The stream flags tau in {0, 1}^3 mark the streams that are missing.
3. A mask-conditioned transformer denoiser completes the masked latent with DDIM sampling. After every step the observed entries are written back (RePaint-style). K samples can be averaged, and a one-step read-out of the denoiser is also evaluated.
4. Six baseline fills produce the same kind of completed latent: zero, mean, kNN, a cross-modal MLP, interpolation and the observed-frame mean (obs-mean).
5. Two frozen classifiers read the decoded features. C1 is a compact fusion regressor (class `MVCF` in `models.py`) and C2 is an early-fusion transformer (`EarlyFusionTransformer` in `scripts/run_experiments.py`).
6. The protocol reports binary accuracy (Acc-2), balanced accuracy (BAcc), the share of non-negative predictions, MAE and the latent R2 of the lost entries. It includes a leakage test, and the statistics use a paired bootstrap with Holm correction.

## Repository layout

```
ldi/
  autoencoder.py            per-stream autoencoder (E, D)
  normalize.py              feature normalization
  diffusion.py              mask-conditioned denoiser and noise schedule
  dataset_robust.py         dataset wrapper and stream flags
  inference.py              DDIM sampler with write-back, decoding and prediction
  train_ae.py               autoencoder training
  train_diffusion.py        Stage 1: denoiser training on complete latents
  train_diffusion_robust.py Stage 2: mask-conditioned fine-tuning
models.py, rdc.py           classifier C1
train.py, configs.py,       training of C1
dataset.py, losses.py, metrics.py
scripts/
  run_experiments.py        every experiment of the paper in one run
  frameloss_r2.py           latent R2 of the 50-step frame-loss samples (Table IV)
  reference_levels.py       complete-input rows of Table I
  make_figures.py           Fig. 2, Table III, the numbers in the text and their check
  verify_repo.py            checks that this code reproduces the saved predictions
figures/
  fig_pipeline.drawio       editable source of Fig. 1 (draw.io)
  make_fig_pipeline.py      script that generates it
  fig_pipeline.pdf, fig_pipeline.png, fig_frameloss_mosei.pdf
results/                    result tables of the paper run (CSV)
```

## Requirements

* Python 3.10 or newer and one GPU with 16 GB of memory (the paper used one RTX A4000)
* `pip install -r requirements.txt`

## Data

The experiments use the aligned features (50 frames per utterance) of CMU-MOSI and CMU-MOSEI from the MMSA toolkit (https://github.com/thuiar/MMSA). `run_experiments.py` checks the SHA-256 hash of each feature file against the public release.

| Dataset | Train | Validation | Test |
|---|---|---|---|
| CMU-MOSI | 1,284 | 229 | 686 |
| CMU-MOSEI | 16,326 | 1,871 | 4,659 |

## Paths

`scripts/run_experiments.py` reads the data and checkpoints from a folder given by the environment variable `LDI_DRIVE`, in the layout of its `DATASETS` block, and writes all outputs to `$LDI_DRIVE/ldi_workspace/journal_runs/`. Edit the `DATASETS` block if your files are elsewhere.

## Training

The autoencoder, the Stage 1 denoiser and C1 are trained once per dataset:

```
python -m ldi.train_ae --dataset mosei
python -m ldi.train_diffusion --dataset mosei
python train.py --dataset mosei --pkl <features.pkl>
```

Stage 2 starts from the Stage 1 checkpoint. Each stream is masked and flagged as missing with probability 0.3, and samples with a missing stream draw t >= 200:

```
python -m ldi.train_diffusion_robust --dataset mosei --pkl-path <features.pkl> \
    --ae-path <ae.pt> --norm-path <norm.pt> --init-from <stage1.pt> \
    --p-missing 0.3 --t-min-corrupted 200 --epochs 30 --lr 1e-4 --warmup-epochs 3 \
    --patience 15 --seed 42 --amp-dtype bfloat16
```

CMU-MOSI uses 50 epochs, learning rate 5e-4, 5 warm-up epochs and patience 10. `run_experiments.py` trains the denoiser seeds 43 and 44 itself with these settings.

## Reproducing the paper

From the `scripts/` folder:

```
export LDI_DRIVE=/path/to/drive
python run_experiments.py            # all experiments (Tables I to IV, Fig. 2, statistics)
python frameloss_r2.py               # latent R2 of the 50-step frame-loss rows of Table IV
python reference_levels.py           # complete-input rows of Table I
python make_figures.py --paper out   # Fig. 2, Table III, numbers in the text and their check
```

`make_figures.py` checks every number typed in the paper against the result files and writes the result to `out/generated/report.md`.

To check that this repository reproduces the saved results of the paper run, run `python verify_repo.py`. It recomputes the predictions of C1 and C2 for a set of settings and compares them with the saved ones.

## Notes

* The denoiser's flag embedding has one row more than the two flag values used here. The row is never used, and it is kept so that the trained checkpoints load unchanged.
* `results/` holds the CSV files of the paper run.

## License

MIT, see `LICENSE`.
