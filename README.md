# Is It Damage, or Just Blur?
### Auditing and fixing a shortcut in hurricane damage detection from satellite images

CloudxLab Capstone Project · Machine Learning & Deep Learning

Deep learning models reach **97–99% accuracy** on the popular Kaggle dataset *Satellite Images of Hurricane Damage* (Hurricane Harvey, 2017). This project asks **how much of that accuracy is real damage detection**, finds a shortcut the models exploit, and shows a simple training change that largely removes it.

![Same undamaged building, increasingly blurred](results/debiased/blur_examples.png)

---

## Key findings

| # | Finding | Evidence |
|---|---|---|
| 1 | **Strong models reach ≈98%** | EfficientNetB0 (fine-tuned): 97.6% accuracy on Test 2, mean of 3 seeds |
| 2 | **54% of Test 1 is leaked** | 1,079 of 2,000 Test 1 images are exact copies of training images (MD5 hashes). Test 2 has none. Confirms an earlier student project (see references) |
| 3 | **Labels are tied to photo date** | The dataset's *damage* tiles come from imagery taken **after** the storm, *no_damage* tiles from imagery taken **before** it (Cao & Choe, 2018) |
| 4 | **≈93% without looking at any building** | A random forest on whole-image statistics (colour, brightness, sharpness) reaches 93.5–94.8% balanced accuracy on Test 2, vs 97.8% for the CNN |
| 5 | **The model exploits image quality, especially blur** | Blurring undamaged photos makes the original model call **96%** of them damaged |
| 6 | **Blur-augmented training largely fixes it** | False alarms on blurred undamaged buildings drop **61% → 7%** (moderate blur) and **96% → 26%** (strong blur), at a cost of 0.7 points on clean photos |
| 7 | **Location fusion adds no real gain** | Image + location fusion looked better on accuracy, but ties with image-only on balanced accuracy |

### Main result: original vs debiased model (Test 2, de-duplicated, mean ± std over 3 seeds)

| Test condition | Original model | Debiased model |
|---|---|---|
| Balanced accuracy, original photos | 97.8% ± 0.1 | 97.1% ± 0.3 |
| Balanced accuracy, blurred (r=2) | 68.5% ± 3.3 | **94.3% ± 0.4** |
| Balanced accuracy, blurred (r=4, beyond training) | 52.1% ± 1.4 | **84.9% ± 1.8** |
| False-alarm rate, blurred undamaged (r=2) | 61.4% | **7.0%** |
| False-alarm rate, blurred undamaged (r=4) | 95.6% | **25.8%** |

Balanced accuracy is used because Test 2 is 89% damage (0.5 = chance). Test 1 shows the same pattern.

---

## Repository structure

```
hurricane-damage-detection/
├── notebooks/
│   ├── 00_dataset_overview.ipynb          # Dataset: source, splits, labels, sample tiles, map, pixel statistics
│   ├── 01_full_experiment.ipynb           # Model ladder (RF, simple CNN, EfficientNet, fusion), 3 seeds
│   ├── 02_data_audit_and_shortcut.ipynb   # Duplicate audit, before/after pairs, no-CNN test, scramble test
│   ├── 03_debiased_model.ipynb            # Blur-augmented training vs original model (seed 42)
│   └── 04_debiased_more_seeds.ipynb       # Same comparison for seeds 7 and 2024
├── results/
│   ├── eda/              # Notebook 0: split counts, sample tiles, location map, pixel statistics
│   ├── part1/            # Notebook 1: results tables, charts, saved models (B2 image-only, C fusion)
│   ├── audit/            # Notebook 2: duplicate audit, no-CNN results, scramble test, figures
│   ├── debiased/         # Notebook 3: debiased vs original (seed 42), figures, saved debiased model
│   └── debiased_seeds/   # Notebook 4: seeds 7 and 2024; combined_3_seeds.csv
├── presentation/
│   └── Hurricane_Damage_Shortcut_Capstone.pptx
├── requirements.txt
└── README.md
```

## How to run

All notebooks are designed for **Google Colab** with a **T4 GPU** (*Runtime → Change runtime type → T4 GPU*, then *Run all*). The dataset downloads automatically with `kagglehub`.

| Notebook | Runtime | Needs |
|---|---|---|
| 00 Dataset overview | ~3–5 min (no GPU needed) | — |
| 01 Full experiment | ~1–1.5 h | — |
| 02 Data audit | ~15–20 min | `results/part1/model_B2_image_only.keras`, `model_C_fusion.keras` (uploaded when asked) |
| 03 Debiased model | ~30–40 min | `results/part1/model_B2_image_only.keras` |
| 04 More seeds | ~45–60 min | — (resumes automatically after a crash) |

To run locally instead: `pip install -r requirements.txt`, then open the notebooks in Jupyter.

## Method summary

- **Data:** 23,000 satellite tiles (128 × 128) from southeast Texas, including the Houston area, after Hurricane Harvey; longitude/latitude parsed from each filename.
- **Models:** Random forest (location only), simple CNN from scratch, EfficientNetB0 transfer learning, EfficientNetB0 + location fusion.
- **Training:** two-stage fine-tuning (head 3 epochs at lr 1e-3, then top 60 layers at lr 1e-4 with early stopping), flips and 90° rotations.
- **Audit:** MD5 and difference-hash duplicate detection; before/after pairs matched by identical coordinates; random forests on ~40 whole-image statistics; patch-shuffle, blur and grayscale tests on saved models.
- **Fix:** random Gaussian blur (σ 0.5–3) on 50% of training images of **both** classes, so blur no longer predicts the label. Evaluated under five conditions: original, blur all (r=2, r=4), blur undamaged only (r=2, r=4).

## Limitations

- The shortcut is reduced, not removed: 26% false alarms remain at strong blur.
- Blur is one image-quality cue; colour and brightness also differ between the two dates.
- Test-time blur is simulated, not real hazy or cloudy imagery.
- Flood water appears only in post-storm photos, so it is both a date cue and genuine damage evidence.
- The seed-42 original model was trained in Notebook 1 (images loaded from disk); seeds 7 and 2024 in Notebook 4 (in memory). Settings are otherwise identical.

## References

1. Satellite Images of Hurricane Damage, Kaggle (kmader). https://www.kaggle.com/datasets/kmader/satellite-images-of-hurricane-damage
2. Cao, Q. D. & Choe, Y. (2018). Building damage annotation on post-hurricane satellite imagery based on convolutional neural networks. arXiv:1807.01688
3. Cao, Q. D. & Choe, Y. (2020). Post-hurricane damage assessment using satellite imagery and geolocation features. arXiv:2012.08624
4. Jayakumar, N., Shrestha, T. & Ngo, M. Hurricane damage detection (CS 6140, Northeastern University). https://github.com/10thoesam/hurricane-damage
5. Geirhos, R. et al. (2020). Shortcut learning in deep neural networks. *Nature Machine Intelligence*.
6. Ribeiro, M. T., Singh, S. & Guestrin, C. (2016). "Why should I trust you?" Explaining the predictions of any classifier. KDD.
7. Tan, M. & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. ICML.
8. Shortcut learning in geospatial foundation model embeddings for cross-disaster damage assessment (2026). arXiv:2610.13766
