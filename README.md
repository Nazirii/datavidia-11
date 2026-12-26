# Datavidia 11.0

Two data science tasks from the Datavidia 11.0 competition: classifying shipment problems from relational logistics data, and naming the type of disaster from aerial photo pairs without any training labels.

Team project.

| Task | Problem | Data | Method |
|---|---|---|---|
| [1. Shipment status](#task-1-shipment-status) | 7-class classification, macro F1 | 1.24 million training shipments across 9 tables | Feature engineering, XGBoost, CatBoost, MLP |
| [2. Disaster type](#task-2-disaster-type) | 6-class classification, macro F1 | 3,180 pre/post aerial pairs, no labels | Image registration, DINOv3, weak supervision |

## Task 1: shipment status

Predict how a parcel ends up: normal, address confirmation, operational delay, failed first delivery, returned by sender, damaged, or lost. The classes are imbalanced, from 38% normal to 3% lost.

The data is relational: shipments, three one-to-many log tables (scans with 6.8 million rows, route segments, invoices) and five master tables.

```mermaid
flowchart LR
    T["9 CSV tables"] --> F["196 features<br/>log aggregates, entity history,<br/>out-of-fold target encoding"]
    F --> X["XGBoost"]
    F --> C["CatBoost"]
    F --> M["MLP"]
    X --> B["Geometric blend"]
    C --> B
    M --> B
    B --> W["Class weights tuned<br/>for macro F1"]
```

### Result

| Model | 5-fold macro F1 |
|---|---:|
| XGBoost, first feature set (130 features) | 0.6147 |
| Final blend (196 features) | **0.6238** |

Public leaderboard: 0.596.

### What mattered

- **History of the same courier, customer and hub.** A courier's scan gaps on *other* parcels predict a delay far better (AUC 0.88) than the parcel's own gaps (0.73).
- **Class weights after training.** Tuning them for macro F1 added about 0.012.
- **A different model type in the blend.** The MLP was about as strong as XGBoost and made different errors.
- **Checking the validation.** Holding one fold out as a fake test set gave 0.6160 against 0.6159 in cross-validation, so the score does not come from target leakage.

Entity aggregates and customer neighbour features also use the unlabelled test rows. That fits a competition, not a live system.

## Task 2: disaster type

![Illustration of pre and post disaster aerial pairs for the six classes](docs/images/disaster.jpg)

*Illustration. Competition images are not included.*

Each sample is a photo before and after an event, with random rotation, zoom, colour shifts, noise and clouds added to each side separately. There are no labels, and the rules did not allow prompted models such as CLIP or SAM, vision-language models, or outside labelled data.

```mermaid
flowchart LR
    P["Pre and post<br/>photos"] --> R["Register post onto pre<br/>ALIKED + LightGlue"]
    R --> E["DINOv3 embeddings<br/>and land cover"]
    E --> G["Group pairs<br/>from the same site"]
    S["Synthetic disaster effects<br/>painted on pre photos"] --> PR["Class prototypes"]
    G --> L["Pseudo-labels<br/>per group"]
    PR --> L
    L --> ST["Self-training<br/>Siamese DINOv3"]
```

### What was measured

Without labels, each part was checked on its own.

| Check | Result |
|---|---|
| Pairs registered successfully | 70.2% |
| Finding the matching post photo from the pre photo (held-out pairs, R@1) | 0.42 before, **0.68** after a contrastive projection |
| Hand-written class rules on synthetic groups | 51% accuracy |
| Prototype matching on synthetic groups | about 100%, on the same kind of synthetic data it was built from |

The last number does not show that the method transfers to real photos. With no labelled data, the final predictions cannot be validated locally.

## Run

Competition data is not included.

**Task 1.** Two self-contained notebooks: [`datavidia_task1_model.ipynb`](task1-shipment-status/datavidia_task1_model.ipynb) trains and saves the models, [`datavidia_task1_submission.ipynb`](task1-shipment-status/datavidia_task1_submission.ipynb) loads them and writes the predictions. Set `DATAVIDIA_DATA` to the folder that holds `train/` and `test/`, or add the dataset on Kaggle. Training took about 43 minutes on an RTX 5080.

**Task 2.** Scripts in `task2-disaster-type/src`, with the images in `task2-disaster-type/data/fenomena/Task-2/`. The DINOv3 weights need access approval on Hugging Face.

```bash
cd task2-disaster-type
python -m venv .venv && .venv/bin/pip install -r requirements.txt
mkdir -p logs artifacts submissions
.venv/bin/python src/run_registration.py     # align the photo pairs
bash run_features.sh > logs/chain.log        # embeddings, land cover, features
bash run_model_v1.sh                         # first model version
```

Later versions add contrastive grouping and prototypes (`src/run_v2.py`) and fine-tuning (`src/finetune.py`).

## Tech stack

Python, pandas, scikit-learn, XGBoost, CatBoost, PyTorch, Transformers (DINOv3), Kornia (ALIKED, LightGlue).
