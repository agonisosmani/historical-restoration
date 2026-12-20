# A Lightweight Multi-Stage Framework for Historical Image Restoration

Old photographs suffer from several degradations at once: scratches and dust,
film grain, fading, sepia or yellowing, small print size, and damaged faces.
This framework restores them in **stages**. The key idea is that a
training-free **analyzer (Stage 0)** measures each photo first, so **only the
stages a photo needs are run**. The cheapest method that works is used, and
heavy networks run only when the measurements call for them.

```
 input ─► [0] analyze ─┬─► [1] damage detection         learned U-Net (1.2 M)        always (cheap)
                       │                                 | morphology (0, fallback)
  photo   noise, fading│   [2] inpainting               Telea  |  LaMa (51 M)        only if damage found
          colour cast, │   [3] denoising                non-local means              only if grain found
          damage,      │   [4] tone correction          contrast + desaturation      only if faded / tinted
          faces, size  │   [5] super-resolution         Real-ESRGAN compact (1.2 M)  only if small
                       │   [6] face enhancement         GFPGAN v1.4 (86 M)           only if faces found
                       └─► [7] colorization (optional)  Zhang et al. ECCV16 (32 M)   off by default
```

Each stage has `mode: auto | on | off`. Every run writes a **report**: which stages
ran, why, how long each took, and how many network parameters were used.

---

## Setup (macOS, Apple Silicon; also runs on Linux and Windows)

```bash
cd historical-restoration
uv venv .venv --python 3.12      # or: python3 -m venv .venv
source .venv/bin/activate
uv pip install -r requirements.txt   # or: pip install -r requirements.txt
python download_weights.py           # ~690 MB, official release URLs; --list shows status

# learned damage detector: train it yourself (~15 min on an M-series Mac)
mkdir -p data/div2k && curl -L -o data/div2k/v.zip http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip \
  && unzip -q data/div2k/v.zip -d data/div2k && rm data/div2k/v.zip      # 100 clean photos, ~430 MB
python train_detector.py --images data/div2k/DIV2K_valid_HR --minutes 15  # -> weights/damage_unet.pth
```

PyTorch uses the Mac's GPU (MPS) automatically. With no weights, or without
torch, every learned stage falls back to its classical method, so the classical
pipeline needs only `numpy opencv-python scikit-image pyyaml`.

## Use

```bash
python run.py old_photo.jpg                       # -> results/run/old_photo_restored.png + report
python run.py my_photos/ -o results/mine          # a whole folder
python run.py photo.jpg --save-intermediates      # also save the image after every stage
python run.py photo.jpg --set stages.colorize.mode=on stages.sr.scale=4
python run.py photo.jpg --mask damage.png         # your own damage mask (white = damaged)
python app.py                                     # web demo at http://127.0.0.1:7860
```

## Evaluation workflow (this produces the numbers and figures for the report)

```bash
# 1. clean images -> synthetic "old photos" with known ground truth and damage masks
python degrade.py --export-samples data/clean     # 9 photos bundled with scikit-image, OR use your own
python degrade.py data/clean -o data/synthetic --seed 0
python degrade.py data/div2k/DIV2K_valid_HR --last 20 -o data/synthetic_div2k --seed 1  # photos the detector never saw

# 2. run every variant in configs/ablations.yaml: PSNR, SSIM, runtime, params, detector F1
python evaluate.py --data data/synthetic_div2k -o results/eval_div2k   # main test set (20 photos)
python evaluate.py --data data/synthetic -o results/eval               # small sample set (9 photos)
python evaluate.py --data data/synthetic_div2k -o results/eval_div2k --iqa lpips   # + LPIPS (downloads weights once)

# 3. figures for the report
python make_figures.py results/eval_div2k         # -> results/eval_div2k/figures/*.png
python compare_real.py data/real -o results/real  # real photos: both detectors side by side

# 4. real old photos (no ground truth): no-reference metrics
python evaluate.py --real data/real -o results/eval_real --variants input classical_only adaptive --iqa niqe musiq
```

`degrade.py` uses the damage model in `restore/damage.py`, in physical order:
B/W conversion (60% of samples), blur, fading towards a mid level, sepia or
yellow tint; then the physical damage (branching hairline cracks with chips of
emulsion flaking off along them, film and print scratches, dust, hairs, small
stains); then a small print (downscaling); then the scan itself (optics blur,
low-resolution resampling, exposure and gamma, textured photo paper, grain,
JPEG). The scan step also blurs the damage, as in real scans. Every sample
comes with its exact damage mask, so the detector is scored separately. The
learned detector is trained on the same model.

## Results

Two synthetic test sets, both degraded with the damage model above:

- **DIV2K-20** (main): the last 20 DIV2K validation photos (0881–0900), `--seed 1`.
  The learned detector never trains on these. Inputs about 384×256, outputs 2× larger.
- **Samples-9**: the 9 scikit-image photos, `--seed 0`. Inputs about 250×250.

Apple M3 laptop (MPS, 16 GB), mean per image. **Damage detection in these
numbers is the classical morphology detector**: the learned detector's final
training run has not been done yet (see *What we learned*, point 6).

**DIV2K-20**

| Variant | PSNR (dB) ↑ | SSIM ↑ | Time / image | Network params used |
|---|---:|---:|---:|---:|
| degraded input (bicubic to target size) | 16.43 | 0.464 | – | 0 |
| classical only (morphology, Telea, NLM, tone, Lanczos) | 17.75 | 0.496 | 95 ms | 0 |
| light inpainting (Telea + Real-ESRGAN + GFPGAN) | 17.75 | 0.516 | 194 ms | 1.2 M |
| **adaptive (proposed, default config)** | **17.79** | **0.520** | 759 ms | 36.9 M |
| all stages forced on (no routing) | 17.83 | 0.523 | 760 ms | 41.2 M |
| LaMa inpainting on every image | 17.83 | 0.522 | 825 ms | 52.2 M |

| Ablation (adaptive minus one stage) | PSNR | SSIM |
|---|---:|---:|
| without tone correction | 16.34 | 0.479 |
| without damage removal | 17.72 | 0.527 |
| without denoising | 18.01 | 0.524 |
| Lanczos instead of Real-ESRGAN | 17.84 | 0.498 |
| without face enhancement | 17.79 | 0.520 |

**Samples-9**

| Variant | PSNR | SSIM | Time | Params |
|---|---:|---:|---:|---:|
| degraded input | 18.11 | 0.546 | – | 0 |
| classical only | 19.49 | 0.556 | 45 ms | 0 |
| light inpainting | 19.40 | 0.605 | 151 ms | 20.4 M |
| **adaptive** | **19.39** | **0.606** | 546 ms | 48.7 M |
| all stages forced on | 19.27 | 0.610 | 465 ms | 39.1 M |
| LaMa on every image | 19.47 | 0.609 | 566 ms | 71.4 M |

Damage detector (morphology), pixel precision / recall / F1 against the true
masks with 1 px tolerance: **0.54 / 0.23 / 0.31** on DIV2K-20 and 0.66 / 0.31 /
0.38 on Samples-9.

What the router decided on DIV2K-20: inpainting chose LaMa for 14 photos and
Telea for 6; denoising ran on 75% of them, tone correction on 95%; no faces
were found, so GFPGAN never ran.

Runtimes vary by about ±20% between runs; run twice and report the second
run. Figures: `results/eval_div2k/figures/` (`quality_vs_runtime.png`,
`stage_runtime.png`, `ablation.png` and before/after grids `grid_*.png`).

**How to read it.**

- Every variant improves on the input; adaptive by 1.36 dB PSNR and 0.056
  SSIM on DIV2K-20. **Tone correction is the biggest single contributor**
  (+1.45 dB).
- **Classical-only** (0 network parameters) gets nearly the same PSNR in about
  an eighth of the time. The networks mainly buy SSIM (structure): +0.024 on
  DIV2K-20, mostly from Real-ESRGAN.
- **Damage removal barely helps** (+0.07 dB, −0.007 SSIM), because the
  morphology detector finds only 23% of the damaged pixels. Most hairline
  cracks stay visible in the output grids. **Detection is the bottleneck**,
  which is what the learned detector is for.
- **Denoising hurts on DIV2K-20** (−0.22 dB). A likely cause: the scan blur
  in the damage model already smooths the grain, so non-local means mostly
  removes real detail. Its trigger threshold was tuned on an earlier
  degradation model and needs retuning.
- **Routing saves parameters, not time, here**: adaptive uses 36.9 M
  parameters per image instead of 41.2 M, for 0.04 dB less PSNR. Runtime is
  about the same because LaMa dominates it (546 of 759 ms), and the router
  still chooses LaMa for most images. Every synthetic image is damaged, so all
  stages are needed; a *mixed* set with clean and large photos would show the
  benefit of routing more clearly.
- On Samples-9, "all stages forced on" used *fewer* parameters than adaptive:
  it restored one face fewer, which is exactly one GFPGAN call (86 M / 9
  images = 9.6 M). With 9 images, single decisions swing the averages, so use
  DIV2K-20 for conclusions.

## What we learned while tuning (good material for the report)

All of these were measured with `evaluate.py` or a quick parameter sweep on the
synthetic set:

1. **Noise estimation.** The classic pixel-level estimator (Immerkær 1996)
   read 1–2.5 on images with injected noise σ = 5–10, because film grain is
   spatially correlated and JPEG removes high frequencies. A band-pass residual
   with a MAD estimate over flat regions (`restore/analyzer.py`) separates
   degraded inputs (about 4–9) from clean images (about 0.5–2).
2. **Tone correction.** Stretching every photo to full black-to-white plus CLAHE
   *lowered* PSNR (−0.2 dB), with low-key images (moon) the worst. Expanding
   contrast around the mean with a gain capped at 1.6 gave **+1.7 dB**. CLAHE
   lowered PSNR in every setting, so it is off by default.
3. **Colour.** Fading also desaturates, so applying the same gain to chroma
   helped (+0.66 dB on the colour photo). Gray-world white balance *hurt*: it
   removes dominant real colours (an orange suit). Even a neutral-pixel
   estimate hurt, because the clean photos have genuinely warm tones. So it is
   off by default.
4. **Damage detection** (top-hat/black-hat + shape filtering) reached F1 0.54
   on an earlier damage model with wide scratches, but only **0.31** on the
   current, more realistic one (thin, soft hairline cracks). Hysteresis
   thresholding made it worse (0.46 vs 0.54): weak responses connect
   scratches to real image structure. Real thin structures (tripod legs, hair,
   text) are false positives, and a crack network that joins into one large
   component is rejected by the shape filter. This is why removing the damage
   stage *raises* SSIM. **This is the clearest place to improve.**
5. **Stage order** matters: faces are enhanced *after* super-resolution, so the
   512-px restored face is pasted into the upscaled image rather than being
   downscaled first.
6. **Learned detector: the synthetic-to-real gap.** A 1.2 M-parameter U-Net
   trained for 15 minutes on synthetic damage reached F1 0.89 on held-out
   synthetic images, but found nothing on a real cracked print (0% of pixels
   at 1024 px). A second model, trained on thinner and more realistic
   hairline cracks (F1 0.84), still found only 0.3%. Two tests on the second
   model located the cause:
   - Synthetic cracks *pasted onto the real photo* were found with 94%
     recall, so the photo itself was not the problem.
   - Blurring those pasted cracks by just 1 px dropped recall to **0.7%**.

   The network had learned "damage = a sharp edge", because the synthetic
   damage was painted after the photo's blur and never went through a scan.
   Real cracks in a scan have soft edges and are dim (no pixel in that scan was
   brighter than 240). The damage model now passes the damage through a
   simulated scan (blur, low-resolution resampling, exposure and gamma). A
   detector trained on it has not been evaluated yet. The lesson for the
   report: **validation F1 on synthetic data says little about real photos**,
   so check real examples early.

## Limitations (state these honestly)

- Damage detection is the bottleneck: the morphology detector finds about 23% of realistic damage (F1 0.31), and thin real details get inpainted.
- The learned detector is implemented, but a model trained on the final damage model has not been trained and evaluated yet.
- Synthetic degradations are not real ones. The "real" evaluation has no ground truth.
- GFPGAN can change identity (`stages.face.strength` blends it back). It runs only on faces ≥ 24 px.
- Colorization guesses plausible colours. It cannot recover the real ones.
- Real-ESRGAN plus denoising can over-smooth fine texture (fur, fabric).
- Timings include Python overhead. The first image of a run also includes model loading (`evaluate.py` warms up first).

## Remaining plan

- [ ] **Learned detector:** train it on the current damage model
      (`python train_detector.py --minutes 20`), check real photos with
      `compare_real.py`, then compare `detector_learned` with
      `detector_morphology` in `evaluate.py`.
- [ ] **Retune denoising** for the current degradation model (it costs 0.22 dB now).
- [ ] **Real photos:** collect 15–20 real damaged photos (Library of Congress and
      Wikimedia Commons have public-domain scans).
- [ ] **Show the routing benefit:** add 20–30% undamaged or large photos to the test set and compare
      `adaptive` with `all_stages_on` on runtime and parameters per image.
- [ ] **Run** `evaluate.py` with `--iqa lpips` (synthetic) and `niqe musiq` (real).
- [ ] **Small user study:** 5–10 people rank input / classical / adaptive on the real photos.
- [ ] **Report and slides**, using the outline below.

### Report outline
1. Introduction: degradations in historical photos; why a lightweight, adaptive design matters.
2. Related work: Wan et al. 2020 *Bringing Old Photos Back to Life*; LaMa; Real-ESRGAN; GFPGAN;
   Zhang et al. colorization; classical inpainting (Telea) and NLM denoising.
3. Method: the stage diagram above, the analyzer's measurements and thresholds, and each stage.
4. Experimental setup: the degradation model, datasets, metrics and hardware.
5. Results: the main table, the quality-vs-runtime figure, the ablation figure, visual grids, real photos.
6. Discussion and limitations: the findings above, failure cases.
7. Conclusion and future work: closing the synthetic-to-real gap of the learned detector, ONNX/INT8 export, a learned router.

## Project layout

```
restore/
  analyzer.py        Stage 0: monochrome, colour cast, contrast, noise, sharpness, faces
  pipeline.py        routing (auto/on/off), timing, parameter counting, run report
  stages/            scratch.py inpaint.py denoise.py tone.py sr.py face.py colorize.py
  damage.py          synthetic damage model: cracks, flakes, scratches, dust, hairs, stains, paper texture
  damage_net.py      the learned damage detector (small U-Net) and its inference
  models.py          lazy cached model loaders + checkpoint conversion
  colorize_net.py    ECCV16 colorization network (re-implemented to load official weights)
  weights.py         weight registry (file, URL, size, purpose)
configs/default.yaml     every threshold and parameter, commented
configs/ablations.yaml   variants compared by evaluate.py
run.py  app.py  degrade.py  evaluate.py  make_figures.py  download_weights.py  train_detector.py
```

## Models, licences and citations

| Stage | Model | Params | Licence | Paper |
|---|---|---:|---|---|
| Damage detection | DamageUNet (ours, trained on synthetic damage over DIV2K) | 1.2 M | – | U-Net: Ronneberger et al., MICCAI 2015; DIV2K: Agustsson & Timofte, CVPRW 2017 |
| Inpainting | LaMa (big-lama) | 51.0 M | Apache-2.0 | Suvorov et al., WACV 2022 |
| Super-res. | Real-ESRGAN general-x4v3 (SRVGG compact) | 1.2 M | BSD-3 | Wang et al., ICCVW 2021 |
| Faces | GFPGAN v1.4 | 86.4 M | Apache-2.0 (with StyleGAN2 parts, see repo) | Wang et al., CVPR 2021 |
| Face detection | YuNet (OpenCV Zoo) | 0.08 M | MIT | Wu et al., IJAC 2023 |
| Colorization | ECCV16 | 32.2 M | BSD-2 | Zhang, Isola & Efros, ECCV 2016 |
| Inpainting (classical) | Telea fast marching | 0 | OpenCV | Telea, J. Graphics Tools 2004 |
| Denoising (classical) | Non-local means | 0 | OpenCV | Buades et al., CVPR 2005 |

Main baseline to cite and discuss: Wan et al., *Bringing Old Photos Back to Life*, CVPR 2020.

## Troubleshooting

- **PyTorch ≥ 2.16 removed `torch.jit.load`**, and the LaMa release is TorchScript. `restore/models.py`
  reads its tensors directly (no code is executed) and caches `weights/big-lama.state.pth`.
  The colorizer's legacy (pre-1.6) checkpoint is likewise converted once to
  `weights/colorization_release_v2-9b330a0b.state.pth`.
- **An op is not implemented on MPS:** `PYTORCH_ENABLE_MPS_FALLBACK=1` is set automatically. Use `--set device=cpu` to rule MPS out.
- **The first image is slow:** models load lazily, so later images are fast.
