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
python evaluate.py --data data/synthetic -o results/eval
python evaluate.py --data data/synthetic -o results/eval --iqa lpips   # + LPIPS (downloads weights once)

# 3. figures for the report
python make_figures.py results/eval               # -> results/eval/figures/*.png

# 4. real old photos (no ground truth): no-reference metrics
python evaluate.py --real data/real -o results/eval_real --variants input classical_only adaptive --iqa niqe musiq
```

`degrade.py` simulates the damage in physical order: B/W conversion (60% of
samples), blur, fading towards a mid level, sepia or yellow tint, scratches
(film-style vertical lines and curved cracks, bright or dark), dust,
downscaling (a small print), grain-like noise, and JPEG compression. It saves
the true damage mask, so the scratch detector can be scored separately.

## Results on the bundled sample set

9 scikit-image photos, degraded with `--seed 0`, on an Apple M3 laptop
(MPS, 16 GB). Mean per image; inputs are about 250×250 and outputs 2× larger.

| Variant | PSNR (dB) ↑ | SSIM ↑ | Time / image | Network params used |
|---|---:|---:|---:|---:|
| degraded input (bicubic to target size) | 19.16 | 0.588 | – | 0 |
| classical only (Telea, NLM, tone, Lanczos) | 21.61 | 0.627 | 42 ms | 0 |
| light inpainting (Telea + Real-ESRGAN + GFPGAN) | 21.58 | 0.650 | 148 ms | 20.4 M |
| **adaptive (proposed, default config)** | **21.69** | **0.653** | 751 ms | 71.4 M |
| all stages forced on (no routing) | 21.79 | 0.655 | 676 ms | 71.4 M |

| Ablation (adaptive minus one stage) | PSNR | SSIM |
|---|---:|---:|
| without tone correction | 19.46 | 0.613 |
| without scratch removal | 20.95 | 0.680 |
| without denoising | 21.59 | 0.645 |
| Lanczos instead of Real-ESRGAN | 21.81 | 0.631 |
| without face enhancement | 21.69 | 0.653 |

Scratch detector: F1 0.54 against the true masks (precision ≈ recall). Runtimes
vary by ±20% between runs (`adaptive` and `inpaint_lama` run the same config here
and timed 751 vs 619 ms). Run twice, and report the median or the second run.

Figures in `results/eval/figures/`: `quality_vs_runtime.png`, `stage_runtime.png`,
`ablation.png` and `grid_*.png` (before/after comparisons).

**How to read it.** The adaptive pipeline improves PSNR by 2.5 dB and SSIM by
0.065 over the degraded input. The **classical-only** variant (0 learned
parameters) gets almost the same PSNR in about 6% of the time, which is the
strongest "lightweight" argument. The networks mainly buy SSIM, that is,
structure. Tone correction is the biggest single contributor. LaMa beats Telea
inpainting by only 0.1 dB, at about 4× the runtime.

**Routing saves nothing on this set**, and that is expected: every synthetic
image is damaged, small and noisy, so every stage is needed, and `adaptive`
behaves like `all_stages_on`. To show the benefit of routing, evaluate a
*mixed* set: add undamaged and large photos (copy some clean images into
`input/` and `gt/`), and compare runtime and parameters per image there.

**This set is tiny** (9 images): use it to develop, not to draw conclusions.
For the final numbers, degrade a larger clean set, for example the 100
DIV2K validation images (`DIV2K_valid_HR.zip` from the ETH Zürich DIV2K page),
with `--copies 2`.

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
4. **Scratch detection** (top-hat/black-hat + shape filtering) reaches about F1 0.54.
   Hysteresis thresholding made it worse (0.46): weak responses connect
   scratches to real image structure. Real thin structures (tripod legs, hair,
   text) are false positives. This is why removing the scratch stage
   *raises* SSIM while lowering PSNR. **This is the clearest place to improve.**
5. **Stage order** matters: faces are enhanced *after* super-resolution, so the
   512-px restored face is pasted into the upscaled image rather than being
   downscaled first.

## Limitations (state these honestly)

- Scratch detection is the bottleneck: recall is about 0.5, and thin real details get inpainted.
- Synthetic degradations are not real ones. The "real" evaluation has no ground truth.
- GFPGAN can change identity (`stages.face.strength` blends it back). It runs only on faces ≥ 24 px.
- Colorization guesses plausible colours. It cannot recover the real ones.
- Real-ESRGAN plus denoising can over-smooth fine texture (fur, fabric).
- Timings include Python overhead. The first image of a run also includes model loading (`evaluate.py` warms up first).

## Remaining plan

- [ ] **Data:** degrade 50–100 DIV2K validation images. Collect 15–20 real
      damaged photos (Library of Congress and Wikimedia Commons have public-domain scans).
- [ ] **Show the routing benefit:** add 20–30% undamaged or large photos to the test set and compare
      `adaptive` with `all_stages_on` on runtime and parameters per image.
- [ ] **Run** `evaluate.py` on both sets, with `--iqa lpips` (synthetic) and `niqe musiq` (real).
- [ ] **Optional upgrade:** train a tiny U-Net scratch detector on masks generated
      by `degrade.py` (unlimited labelled data, 20–40 min on MPS) and compare F1 with the morphology detector.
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
7. Conclusion and future work: a learned scratch detector, ONNX/INT8 export, a learned router.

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
