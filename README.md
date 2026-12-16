# Cross-Domain HAR

Official code release for:

> **Cross-Domain HAR: Few-Shot Transfer Learning for Human Activity Recognition.**
> Megha Thukral, Harish Haresamudram, Thomas Plötz. *ACM Transactions on Intelligent Systems and Technology*, 16(1), 2025.
> [\[paper\]](https://doi.org/10.1145/3704921)
>
>Cross-Domain HAR (CDH) is a **self-training based semi-supervised method** for adapting a wearable activity-recognition model trained on one labelled source dataset to a target dataset where only a few seconds of labelled data per activity are available and where the on-body sensor position and the activity set can both differ from the source. The pipeline has four stages:
>
>1. **Teacher training** — supervised cross-entropy on the labelled source dataset (with eight on-body augmentations applied at the input level).
>2. **Pseudo-label generation** — the trained teacher is run on weakly augmented unlabelled target windows; only high-confidence predictions are kept (default threshold 0.3).
>3. **Student training** — jointly minimises (a) cross-entropy on augmented source, (b) Kullback-Leibler divergence between teacher's pseudo-labels (on weakly augmented target) and student's predictions on strongly augmented target, and (c) a SimCLR contrastive loss on unlabelled target.
>4. **Few-shot fine-tuning** — the student encoder is frozen and a new classifier head is fine-tuned with `K` labelled windows per target activity (`K ∈ {2, 5, 10, 50, 100}`).
>
>The method achieves gains over self-supervised, end-to-end supervised, and naive-transfer baselines across seven HAR datasets covering wrist / waist / ankle sensor placements; see Figure 2 of the paper for the headline numbers.

---

## Setup

```bash
git clone https://github.com/meghathukral/CrossDomainHAR.git
cd CrossDomainHAR

# Recommended: a fresh conda env with the pinned versions
conda env create -f environment.yml
conda activate cdfsl
```

Required dependencies (also listed in `environment.yml`): PyTorch, NumPy, SciPy, scikit-learn, joblib, omegaconf, typer, matplotlib.

Note that `environment.yml` pins `numpy==1.26.3`. The code also runs on NumPy 2.x.

### Path configuration

[`paths.py`](paths.py) holds the data / checkpoint roots used by the pseudo-label stage and by [`cba/har/dataset_locs.py`](cba/har/dataset_locs.py). The other three stages take their paths directly from their stage YAML, so moving the data means updating those configs too (the `scripts/` wrappers do this for you). Defaults assume `data_preparation/` and `trained_models/` live alongside the source tree. Override via environment variables:

```bash
export CDH_DATA_ROOT=/path/to/data_preparation       # processed .joblib files
export CDH_MODEL_ROOT=/path/to/trained_models        # teacher / student checkpoints
```

---

## Data

Every run has two datasets: a **source**, which is fully labelled and trains the
teacher, and a **target**, the dataset you transfer to, of which only a few
labelled windows per activity are ever used.

Each plays a different role, so each is stored differently:

```
data_preparation/
├── <source>/all_data/as_source/
│     <source>.joblib                      one file, a single train/val/test split
└── <target>/all_data/<source>_scaler/
      <target>_fold_0.joblib  …  _fold_4.joblib      five user-disjoint folds
```

The target has to be normalised with the `StandardScaler` fitted on the source's
training split, so the teacher sees it on the scale it was trained on — and the
folder records which source that was.

For the Mobiact → HHAR quickstart, that is exactly:

```
data_preparation/
├── mobiact/all_data/as_source/mobiactv2_3_sr_50.joblib
└── hhar/all_data/mobiact_scaler/hhar_watch_sr_50_fold_{0..4}.joblib
```

Each is a `joblib` dump of:

```python
{
  "train": {"data": ndarray, "labels": ndarray},
  "val":   {"data": ndarray, "labels": ndarray},
  "test":  {"data": ndarray, "labels": ndarray},
  "fold":  int,
}
```

`data` is `(T, 3)` — one continuous **un-windowed** 50 Hz tri-axial stream;
`labels` is `(T,)`, one activity id per timestep. `cba/har/dataset.py` does the
windowing, 50 samples at step 25, taking each window's label from its last
timestep.

Any dataset in this shape works. Point the scripts at it without editing them:

```bash
CDH_NUM_CLASSES=7 CDH_SOURCE_FILE=path/to/source.joblib \
CDH_NUM_CLASSES_TARGET=5 CDH_TARGET_FILE=path/to/target_fold_0.joblib \
  bash scripts/02_train_teacher.sh mydata
```

---

## Quickstart

The repo ships with pipeline scripts under [`scripts/`](scripts/). Once your joblib files are in place, the simplest end-to-end run is:

```bash
bash scripts/00_download_data.sh                          # checks your joblib files are where the stages expect
bash scripts/quickstart.sh                                # Mobiact → HHAR fold 0, runs all four stages
```

To run a different fold:

```bash
bash scripts/quickstart.sh mobiact hhar 3                # fold 3 instead of fold 0
```

Each stage is also available as a standalone script if you want finer control:

```bash
bash scripts/02_train_teacher.sh     mobiact
bash scripts/03_pseudolabel.sh       mobiact hhar 0
bash scripts/04_train_student.sh     mobiact hhar 0
bash scripts/05_fewshot_eval.sh      mobiact hhar 0
```

## Hyperparameters

Hyperparameters used to produce the paper's headline numbers live in [`cfg/hyperparameters.yaml`](cfg/hyperparameters.yaml). They were chosen by the random-search procedure described in Appendix A.3 of the paper (50 samples for the student stage, 15 samples for few-shot fine-tuning) and are heterogeneous per (source, target) pair. The table covers the full 7 × 6 grid of source/target pairs.

---

## Running CDH end-to-end (Mobiact → HHAR example)

Each of the four stages reads a YAML config; templates live in [`cfg/`](cfg/). The scripts under `scripts/` are thin wrappers that fill in the source / target / fold and the tuned hyperparameters before calling `python -m cba.har.<stage>`.

### 1. Teacher (supervised CE on source)
```bash
python -m cba.har.supervised \
    --config-filepath cfg/teacher_training.yaml
```
By default this trains a CONV encoder on Mobiact with 11 activity classes. Edit `cfg/teacher_training.yaml` to change source dataset / number of classes / encoder type / number of epochs.

### 2. Pseudo-label generation
```bash
python -m cba.har.pseudolabel_generation \
    --config-filepath cfg/pseudolabel_generation.yaml
```
Runs the trained teacher on each target dataset's unlabelled stream, applies a confidence filter (default threshold 0.3), and stores the kept pseudo-labels alongside the data.

### 3. Student self-training
```bash
python -m cba.har.self_training \
    --config-filepath cfg/student_training.yaml
```
Joint loss `λ_1·CE(source) + λ_2·KL(teacher‖student) + λ_3·SimCLR(target)` with default weights `λ_1=1, λ_2=0.7, λ_3=0.8` matching the paper.

### 4. Few-shot fine-tuning
```bash
python -m cba.har.few_shot_finetuning \
    --config-filepath cfg/few_shot_finetuning.yaml
```
Freezes the student encoder; fine-tunes a fresh MLP head with `K ∈ {2, 5, 10, 50, 100}` labelled windows per target activity. Reports macro-F1 on the held-out test split, averaged over 5 folds and 5 random seeds (CDH Section 5.1 protocol).

---

## Reproducing the paper's Table 1 / Figure 2

The headline numbers in the paper come from sweeping every source × target × shot count × seed combination through Stages 1–4. We provide one YAML template per stage:

```
cfg/
├── teacher_training.yaml           # Stage 1, Mobiact default — edit for other sources
├── pseudolabel_generation.yaml     # Stage 2
├── student_training.yaml           # Stage 3
└── few_shot_finetuning.yaml        # Stage 4
```

To switch pairs, edit the `base_data_filepath` / `target_data_filepath` and class-count fields (`num_of_classes` for Stages 1 and 4, `num_of_base_classes` for Stage 3) in each template — or pass the source / target / fold to the `scripts/` wrappers, which rewrite those fields for you. The random search itself is not part of this release; the chosen values are shipped in `cfg/hyperparameters.yaml`, so reproduction does not require re-running it.

---

## Citation

```bibtex
@article{thukral2025cdh,
  title={Cross-Domain {HAR}: Few-shot Transfer Learning for Human Activity Recognition},
  author={Thukral, Megha and Haresamudram, Harish and Pl{\"o}tz, Thomas},
  journal={ACM Transactions on Intelligent Systems and Technology},
  volume={16},
  number={1},
  pages={1--35},
  year={2025},
  publisher={Association for Computing Machinery},
  doi={10.1145/3704921}
}
```

## License

GPL-3.0 — see [LICENSE](LICENSE).

See [NOTICE](NOTICE) for the full third-party attribution.
