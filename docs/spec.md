# Spec: Bone Age From Hand X-Rays

Status: 2026-11-25. Baselines and the full 25-epoch run done (Docker, no restarts).

## Goal

Predict a child's bone age in months from a left-hand X-ray. Doctors compare bone age with the real age
to spot growth disorders. The model is a pretrained ResNet-50 with the child's sex as a second input.

The baselines to beat are the training mean, and the training mean for each sex.

## Data

| Item | Value |
|---|---|
| Source | RSNA Pediatric Bone Age (Kaggle `kmader/rsna-bone-age`, 9.3 GB) → `data/` (`./download.sh`) |
| Labels | `boneage-training-dataset.csv`: `id`, `boneage` (months), `male` (bool). Reviewed by pediatric radiologists |
| Images | 12,611 left-hand PNGs, different sizes up to 2080×1600 |
| Kaggle test set | 200 images **without** bone ages, so it isn't used |
| License | Research use. Images are never committed (`.gitignore` blocks `*.png`) |

## Protocol

1. **Split.** Train/val/test is 80/10/10 of the labelled set, stratified by sex × 5 bone-age bins, seed
   42. There is one X-ray per child, so a row split is a patient split. Test is scored once, at the end of
   `train.py`.
2. **Preprocessing.** Pad each image to a square, then resize to 512 with `INTER_AREA`, so the hand isn't
   stretched. These are cached once in `data/hands_512/`.
3. **Target.** The model trains on `(boneage − mean) / std`, with mean and std from the **train** split
   only. Results are converted back to months.
4. **Augmentation.** Rotation ±10°, scale 0.95–1.05, shift ±5%, and brightness/contrast jitter. There's
   no horizontal flip, because every image is a left hand.

## Pipeline (`src/`)

| File | Role |
|---|---|
| `data.py` | Labels and split, `load_hand` (pad, resize), cache builder, `Hands` dataset. Self-check: `python src/data.py` |
| `baseline.py` | Mean and per-sex-mean baselines. MAE for all, boys and girls, on val and test |
| `train.py` | `BoneAgeNet`: ResNet-50 features (2048) ⊕ ReLU(Linear(sex → 32)) → 256 → 1. L1 loss on the normalised target, AdamW with one-cycle (3e-4), bf16, batch 16, 25 epochs. Best checkpoint by val MAE; per-epoch `last.pt` with auto-resume (`--run-dir`) |

## Metrics

- **Headline:** MAE in months on test, reported for all, boys and girls.
- **Context:** the RSNA 2017 challenge winner reached 4.2 months. Individual radiologists scored 4.8–7.0
  months against the reference panel, though that isn't measured in exactly the same way.

## Results

| Model | Split | MAE all | MAE boys | MAE girls |
|---|---|---|---|---|
| Train mean | test | 33.68 | 35.81 | 31.17 |
| Train mean per sex | test | 32.34 | 33.51 | 30.97 |
| ResNet-50 + sex (runs/full, best val 6.09) | test | 6.69 | 6.55 | 6.85 |

Test MAE by true bone age: ≤2 y 9.1 · 2–5 y 6.6 · 5–10 y 8.3 · 10–14 y 5.8 · 14+ y 5.5 months. Mean bias
is +0.6 months. The largest errors are id 2531 (204 → 160.8), id 4243 (90 → 129.9) and id 9098 (96 → 133.8),
the first cases to review for image quality or label issues.

Next steps that the challenge winners used: higher resolution (more than 512), test-time augmentation,
and an ensemble.

## Done criteria

- [x] Data downloaded. Self-check covers padding geometry and a disjoint, complete split.
- [x] Baselines and model in `runs/results.csv`.
- [x] Error plot: predicted vs true by sex (`docs/img/pred_vs_true.png`).
- [ ] Review the worst 10 test cases.

## Risks

- **No challenge test set.** Our test set is a held-out 10% of the labelled set, so the numbers aren't
  directly comparable with the challenge's 200-case test.
