# Bone Age From Hand X-Rays

A ResNet-50 reads a child's left-hand X-ray, plus the child's sex, and predicts bone age in months.
Pediatricians compare bone age with real age to spot growth disorders. Data: RSNA Pediatric Bone Age.

Full spec, protocol and the reasoning behind each choice are in [docs/spec.md](docs/spec.md).

## Results

| Model | Test MAE (months) | Boys | Girls |
|---|---|---|---|
| Train mean (baseline) | _TBD_ | | |
| Train mean per sex (baseline) | _TBD_ | | |
| ResNet-50 + sex | _TBD_ | | |
| RSNA 2017 challenge winner (different test set) | 4.2 | | |

Every run appends its rows to `runs/results.csv`.

## Quickstart

```bash
pip install -r requirements.txt
./download.sh                       # Kaggle kmader/rsna-bone-age (~9.3 GB) + 512 px cache
python src/data.py                  # self-check
python src/baseline.py              # mean / per-sex mean baselines
python src/train.py --run-dir runs/full
```

### Train in Docker

Needs the NVIDIA container toolkit. Code, `data/` and `runs/` are bind-mounted; the container restarts
on failure and resumes from `runs/full/last.pt`.

```bash
HOST_UID=$(id -u) HOST_GID=$(id -g) docker compose up -d --build   # baseline + training in the background
docker compose logs -f                                             # watch progress
```

## Layout

```
src/data.py      labels, 80/10/10 split, pad-to-square cache, Dataset + augmentation
src/baseline.py  mean and per-sex mean baselines, MAE by sex
src/train.py     ResNet-50 + sex input, normalized target, L1 loss
docs/spec.md     spec
data/  runs/     gitignored (research data is never committed)
```

## Limitations

- **Not the challenge test set.** The test set is a held-out 10% of the labelled training set, because
  Kaggle's 200-case test set has no bone ages.
- **One dataset.** Images come from two US children's hospitals, so other scanners and populations are
  untested.
