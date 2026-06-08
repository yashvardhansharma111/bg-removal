# Clothing + Person Background Removal (IS-Net)

End-to-end PyTorch pipeline that downloads, preprocesses, and fine-tunes [IS-Net](https://github.com/xuebinqin/DIS) on a mixed Supervisely Person + People Segmentation + DeepFashion + ModaNet dataset, then serves the trained model behind a FastAPI endpoint that returns transparent-PNG cutouts.

## Folder structure

```
.
├── api.py              # FastAPI server (POST /remove-bg/)
├── inference.py        # BackgroundRemover class + CLI
├── train.py            # Training entry point
├── dataset.py          # Unified Dataset / DataLoader
├── prepare_data.py     # Convert raw datasets -> images/+masks/ layout
├── download_data.py    # kagglehub + GitHub downloads -> data/raw/
├── run_pipeline.py     # download -> preprocess -> train, in one command
├── model.py            # IS-Net (DIS) architecture
├── losses.py           # BCE + Dice loss, multi-scale wrapper
├── requirements.txt
├── data/
│   ├── raw/            # Downloaded datasets (one folder per source)
│   │   ├── supervisely/
│   │   ├── people_segmentation/
│   │   ├── deepfashion/
│   │   └── modanet/
│   └── processed/      # Unified images/ + masks/ produced by prepare_data.py
│       ├── images/
│       └── masks/
└── checkpoints/        # Pretrained + fine-tuned weights
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
```

Install a CUDA build of PyTorch from [pytorch.org](https://pytorch.org) if you want GPU training.

### Kaggle credentials (one-time)

`download_data.py` uses `kagglehub`, which reads either:

* environment variables — `KAGGLE_USERNAME` and `KAGGLE_KEY`, or
* a JSON file at `~/.kaggle/kaggle.json` containing the same two fields (mode `600` on Unix).

If you ever paste a Kaggle key into chat / a public notebook / a screenshot, **rotate it immediately** at <https://www.kaggle.com/settings> -> Account -> *Expire API Token*.

## One-command pipeline

After credentials are configured:

```bash
python run_pipeline.py
```

That sequentially runs:

1. `download_data.py` -> populates `data/raw/`
2. `prepare_data.py` (per dataset) -> populates `data/processed/{images,masks}`
3. `train.py` -> writes `checkpoints/best.pt`, `checkpoints/last.pt`, `checkpoints/history.json`

Useful flags:

```bash
python run_pipeline.py --skip download           # already have raw data
python run_pipeline.py --only train --amp        # just retrain
python run_pipeline.py --epochs 40 --batch-size 16 --image-size 768 \
    --pretrained checkpoints/isnet-general-use.pth --amp
python run_pipeline.py --force                   # rebuild even if outputs exist
```

## Or run each stage manually

### 1. Download

```bash
python download_data.py                                  # all four datasets
python download_data.py --datasets supervisely deepfashion
python download_data.py --supervisely-slug your/own-mirror
```

The Kaggle catalogue is volatile — if a default slug 404s, override it with `--<name>-slug user/dataset`. ModaNet image files are not in the eBay GitHub repo (they live in PaperDoll, by URL); use the `scripts/download_modanet_images.py` helper from <https://github.com/eBay/modanet> and place the result at `data/raw/modanet/images/`.

### 2. Preprocess

```bash
# All four converters write to data/processed/{images,masks} by default.
python prepare_data.py supervisely         --src data/raw/supervisely
python prepare_data.py people_segmentation --src data/raw/people_segmentation
python prepare_data.py deepfashion         --src data/raw/deepfashion
python prepare_data.py modanet             --src data/raw/modanet/images \
                                           --ann data/raw/modanet/annotations/modanet2018_instances_train.json
```

Filenames are prefixed by source (`sv_`, `ps_`, `df_`, `mn_`) so there are no collisions.

### 3. Train

```bash
python train.py \
    --data data/processed \
    --pretrained checkpoints/isnet-general-use.pth \
    --out checkpoints \
    --epochs 30 --batch-size 8 --lr 1e-4 --image-size 512 --amp
```

Outputs:

* `checkpoints/last.pt` — restartable checkpoint, written every epoch.
* `checkpoints/best.pt` — best validation loss so far.
* `checkpoints/history.json` — per-epoch metrics for plotting.

Resume with `--resume checkpoints/last.pt`.

(Optional) drop the official IS-Net weights `isnet-general-use.pth` from <https://github.com/xuebinqin/DIS> into `checkpoints/` to start fine-tuning from a strong initialization.

### 4. Single-image inference

```bash
python inference.py \
    --checkpoint checkpoints/best.pt \
    --input examples/model.jpg \
    --output examples/model_cutout.png
```

### 5. Run the API

```bash
export BG_CHECKPOINT=checkpoints/best.pt   # required
export BG_DEVICE=cuda                      # optional
export BG_IMAGE_SIZE=1024                  # optional
uvicorn api:app --host 0.0.0.0 --port 8000
```

Test it:

```bash
curl -F "file=@examples/model.jpg" \
     "http://localhost:8000/remove-bg/?threshold=0.5&feather=3" \
     --output cutout.png
```

The model is loaded once at startup and reused for every request; inference runs on a worker thread so the event loop stays responsive.

#### API summary

| Method | Path           | Description                                  |
| ------ | -------------- | -------------------------------------------- |
| GET    | `/health`      | Liveness + model-loaded probe                |
| POST   | `/remove-bg/`  | Upload an image, receive a transparent PNG   |

Query parameters on `/remove-bg/`:

* `threshold` (float, default `0.5`) — foreground probability cutoff.
* `feather`   (int,   default `3`)   — Gaussian-blur radius applied to the alpha edge for a softer cut.

Environment variables:

* `BG_CHECKPOINT` *(required)* — path to a fine-tuned IS-Net checkpoint.
* `BG_DEVICE` — `cuda`, `cpu`, or `cuda:N`. Defaults to CUDA if available.
* `BG_IMAGE_SIZE` — square inference resolution (default `1024`).
* `BG_MAX_BYTES`  — reject larger uploads (default `15728640`, i.e. 15 MiB).
