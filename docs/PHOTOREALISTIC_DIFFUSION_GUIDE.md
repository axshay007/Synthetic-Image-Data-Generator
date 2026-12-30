# Photorealistic Synthesis Guide (20–200 Seed Images)

This project supports **three levels of realism**, depending on your hardware:

| Level | Mode | Hardware Needed | Best Seed Count | How It Works |
| :--- | :--- | :--- | :--- | :--- |
| **1. Fast Real-Camera Augmentation** | `realistic` | CPU (works right now) | 10–200+ | Cross-seed skin/lighting **tone transfer**, **elastic contour mesh warp**, **directional lighting/shadow gradients**, **color temperature shift**, **lens vignette**, **signal-aware sensor noise & JPEG ISP artifacts**, and **interior rotation trim** (zero flat corners). |
| **2. Few-Shot GAN** | `gan` | GPU + TensorFlow | 200–1,000+ | Per-class **DiffAugment DCGAN** with label smoothing, EMA shadow weights, and SLERP latent interpolation. |
| **3. Photorealistic Diffusion + LoRA** | `diffusion` | GPU (Colab T4 / RTX) | 20–200+ | **Pretrained Stable Diffusion Img2Img** (optionally paired with a custom **LoRA** adapter trained on your exact domain) synthesizes brand-new realistic skin textures, lighting, and anatomy. |

## Upgrading to Photorealistic Diffusion on a GPU

### 1. Install Diffusion Dependencies
```bash
pip install -r requirements-diffusion.txt
```

### 2. Generate Immediately with Pretrained Img2Img
```bash
python3 generate_data.py \
  --input my_raw_data \
  --output photoreal_dataset \
  --mode diffusion \
  --diffusion_strength 0.45 \
  --diffusion_prompt "close-up clinical photograph of {class}, natural skin texture, DSLR" \
  --target_per_class 200 \
  --image_size 256
```

### 3. (Recommended) Train a Custom LoRA on Your 20–200 Real Images
For medical domains (`injury`, `fungal_infection`) where generic models may drift in appearance:
```bash
python3 scripts/train_lora.py \
  --data_dir my_raw_data/injury \
  --output_dir lora_injury \
  --instance_prompt "a clinical close-up photograph of sksinjury lesion" \
  --steps 400
```
Then pass `--lora_path lora_injury` to `generate_data.py` or paste `lora_injury` into the **LoRA Weights Path** box in the Web Studio!

## Tips for Maximum Realism & Clinical Validity
1. **Split `train` / `val` / `test` BEFORE generating** — never leak synthetic variants of test images into training.
2. **Start with `strength = 0.35–0.45`** for Img2Img: higher values create more novelty, lower values preserve pathology accuracy.
3. **Always review the Contact Sheet** and exclude any off-distribution artifacts before clicking **Download ZIP**.
4. **Use the Realism Score (0–100)** column/sort in the Web Studio to prioritize sharp, well-exposed, non-clipped, diverse images.
