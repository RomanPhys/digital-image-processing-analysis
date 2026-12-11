# Image deconvolution: Wiener & Richardson-Lucy with blind regularization

[Русская версия](README.ru.md)

Image restoration under `y = h * x + n` (known blur kernel plus additive Gaussian noise). All algorithms in [src/deconv.py](src/deconv.py) are written from scratch with NumPy and FFTs; `scikit-image` is only used for test images and PSNR/SSIM.

Instead of tuning regularization constants by hand, I tested two ways to estimate them directly from the degraded image:
- **Wiener + power-law spectral prior.** Classical Wiener uses a flat constant `K`, even though natural image spectra fall off roughly as `A / |f|^beta` (beta ~ 2). Estimating `A`, `beta`, and noise `sigma` (Immerkaer) from the observation gives a frequency-dependent filter without seeing the ground truth.
- **Richardson-Lucy + TV + discrepancy stopping.** RL is semi-convergent (it starts fitting noise if run too long). Stopping at the first iteration where `||Hu - y||^2 <= N * sigma^2` (Morozov's discrepancy principle) picks the iteration count automatically, and adding total variation suppresses ringing while keeping edges sharp.

## Benchmark

36 cases total: 4 images x 3 PSFs (gaussian, motion, defocus) x 3 noise levels. Cells show mean PSNR (dB) / mean SSIM ([results/metrics.csv](results/metrics.csv), [results/summary.md](results/summary.md)):

| Method | sigma = 0.01 | sigma = 0.05 | sigma = 0.10 |
|---|---|---|---|
| Blurred input | 25.90 / 0.69 | 22.39 / 0.32 | 18.80 / 0.16 |
| Wiener, oracle K | 27.56 / 0.66 | 23.04 / 0.45 | 20.82 / 0.33 |
| Richardson-Lucy, oracle iterations | 28.89 / 0.75 | 26.45 / 0.64 | 25.17 / 0.57 |
| Wiener + power-law prior (blind) | 29.33 / 0.76 | **26.93 / 0.68** | **25.89 / 0.65** |
| RL + TV + discrepancy stopping (blind) | **29.33 / 0.81** | 26.40 / 0.69 | 25.15 / 0.60 |

Taking the better of the two blind methods per case beats oracle-tuned classical baselines on PSNR in 33/36 cases (+0.65 dB on average), though note that picks the winner retrospectively. Against default parameters, the blind methods win 36/36 (+5.2 dB on average).

![Motion blur restoration example](figures/example_motion_sigma005.png)

## Limitations

Non-blind deconvolution only (PSF is assumed known), periodic boundary conditions, and additive Gaussian noise.

## Setup and run

```bash
pip install -r requirements.txt
python src/run_benchmark.py                        # built-in test images
python src/run_benchmark.py --images data/original # custom folder
pytest -q
```

Derivations and implementation notes are in the [Russian README](README.ru.md).
