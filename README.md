# Controllable Adversarial Makeup for Privacy via Text-guided Diffusion

**MASQUE** is a diffusion-based system that applies text-guided, localized makeup edits designed to fool facial recognition models. It hides identities effectively while keeping the images realistic, supporting a wide variety of makeup styles, and staying reliable even under common image transformations.


## 1. Build Environment

Create and activate the conda environment:

```bash
conda env create -f requirement.yaml
conda activate masque
```

---

## 2. Download Face Recognition Models

Download from: [Google Drive](https://drive.google.com/file/d/1Vuek5-YTZlYGoeoqyM5DlvnaXMeii4O8/view)  
Place the downloaded files inside the `models/` folder.

---

## 3. Download Face Parsing Model

Download from: [Google Drive](https://drive.google.com/file/d/154JgKpzCPW82qINcVieuPH3fZ2e0P812/view)  
Place the file inside the `models/` folder.

---

## 4. Running

You can run in **batch mode** or **single-image mode**.

### Batch Mode

Prepare a JSON file (`ref_map_json`) that maps identities to source and reference image basenames.

```bash
python run.py \
  --mode batch \
  --source_prompt "A face of a human" \
  --target_prompt "A face of a human with red lipstick" \
  --target_word red \
  --images_dir src_dir \
  --img_ext jpg \
  --result_dir ./results/batch1 \
  --skip_existing \
  --ref_map_json identity.json \
  --ref_base_dir ref_dir
```

### Single Image Mode

```bash
python run.py \
  --mode single \
  --source_prompt "A face of a human" \
  --target_prompt "A face of a human with red lipstick" \
  --target_word red \
  --img_path /path/to/imgs/0001.jpg \
  --result_dir ./results/run1
```
