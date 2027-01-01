# Diffusion + LoRA & DreamBooth + LoRA Guide (High-Quality Image Generation)

Use this guide when you want **truly novel, photorealistic generated images** (not transformed copies of your seeds) from **20–200 real images** (e.g., acne, injuries, fungal infections).

## 1. Plain Augmentation vs. LoRA vs. DreamBooth + LoRA

| Method | Truly Novel Subjects? | Seed Count | Hardware | Best Use Case |
| :--- | :---: | :---: | :--- | :--- |
| **`realistic` (CPU Physics Engine)** | No (transforms seeds) | 10–200+ | CPU / Browser | Fast (`25 ms/img`), zero GPU, private on-device |
| **Plain LoRA (`scripts/train_lora.py`)** | Partial | 50–200+ | GPU (12–16 GB) | Style/texture adaptation when you have clean diverse seeds |
| **DreamBooth + LoRA (`scripts/train_dreambooth_lora.py`)** | **Yes (brand-new `txt2img` images!)** | **20–200** | **Free Colab T4 (16 GB)** | **Best quality for small medical/domain datasets!** Uses a unique token (`sksacne`) + **prior-preservation loss** to prevent overfitting and keep faces/skin sharp & diverse. |

## 2. Easiest Way (No Local GPU): Google Colab T4 Notebook

Open [`notebooks/DreamBooth_LoRA_Colab.ipynb`](../notebooks/DreamBooth_LoRA_Colab.ipynb) in Google Colab (**Runtime → T4 GPU**):
1. Upload a ZIP of your **clean** seed images (e.g., `acne.zip`).
2. Step 3 automatically runs our **black-triangle, clipping, blur & duplicate seed cleaner** before training so bad pre-rotated images never poison the LoRA weights.
3. Trains **DreamBooth + LoRA** with prior-preservation loss, Min-SNR weighting (`gamma=5.0`), and `vflip=False` (faces stay upright!).
4. Generates brand-new `txt2img` (or seed-guided `img2img`) images at `512×512`.
5. Automatically runs [`evaluate_dataset.py`](../evaluate_dataset.py) and displays the color-coded **`KEEP / CAUTION / DROP`** sheet.
6. Downloads **both** your generated dataset ZIP and the trained LoRA weights!

## 3. Running Locally on a CUDA GPU (CLI)

### Step A — Install GPU dependencies
```bash
pip install -r requirements-diffusion.txt
```

### Step B — Train DreamBooth + LoRA
```bash
python3 scripts/train_dreambooth_lora.py \
  --data_dir my_raw_data/acne \
  --output_dir lora_acne \
  --instance_token sksacne \
  --class_noun "facial acne close-up portrait" \
  --with_prior_preservation \
  --num_class_images 60 \
  --steps 600 \
  --rank 16 \
  --save_sample_grid
```

> **Tip for 10–30 seeds:** Add `--train_text_encoder` and start with `--steps 400–500` to bind the concept faster without overfitting.  
> **For top-down skin moles (not faces):** Add `--allow_vflip`. Leave it OFF for portrait/face acne!

### Step C — Generate Truly Novel Images (`txt2img`)
`generate_data.py` automatically reads `lora_acne/lora_metadata.json`, picks `txt2img` in `auto` mode, loads the exact base model ID, and applies your DreamBooth rare token prompt:

```bash
python3 generate_data.py \
  --input my_raw_data \
  --output novel_acne_dataset \
  --mode diffusion \
  --diffusion_mode txt2img \
  --lora_path lora_acne \
  --lora_scale 0.85 \
  --diffusion_steps 28 \
  --target_per_class 200 \
  --image_size 512 \
  --min_hash_distance 4
```

### Step D — Audit Quality & Worthiness
```bash
python3 evaluate_dataset.py novel_acne_dataset --output_dir audit_novel_acne
```

## 4. Recommended Hyperparameters by Seed Count

| Clean Unique Seeds | Recommended `--steps` | `--rank` | `--with_prior_preservation` | `--train_text_encoder` | `--num_class_images` |
| :--- | ---: | ---: | :---: | :---: | ---: |
| **15–30** | `400–500` | `8–16` | Yes (`lambda=1.0`) | Yes (`2e-5`) | `50` |
| **30–100** | `600–900` | `16` | Yes (`lambda=1.0`) | Optional | `60–80` |
| **100–200+** | `1000–1400` | `16–32` | Yes (`lambda=0.8`) | No | `80–120` |

## 5. Plugging Your Trained LoRA Back Into the Local Web Studio
After downloading `lora_acne/` from Colab onto your GPU machine:
1. Launch `./run_local.sh` (with `requirements-diffusion.txt` installed in `.venv`).
2. Select mode **`Diffusion`**, open **Quality, uniqueness, Diffusion & GAN tuning**, paste `lora_acne/` into **LoRA weights path**, and click **Generate Dataset**!
