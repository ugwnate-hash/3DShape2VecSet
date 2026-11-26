# Experiment: a 2-channel latent space (C₀ = 2)

## Question

What does 3DShape2VecSet's latent space look like when every latent vector has only two channels?

The KL autoencoder encodes a shape as a set of M latent vectors with C₀ channels each. With C₀ = 2, each shape is literally a set of points in the plane, so its latents can be plotted directly, with no PCA or t-SNE in between. We want to see:

- whether nearby surface regions of a shape map to nearby latents
- how latents of different categories are distributed relative to each other and to the N(0, 1) prior
- how much information each channel carries

## Why C₀ = 2 is interesting

The paper's ablation (Table 5) shows that C₀ = 2 is where the bottleneck starts to bite. Values are reconstruction quality on ShapeNet with the full model and training:

| C₀ | IoU | Chamfer | F-score |
|---|---|---|---|
| 1 | 0.727 | 0.133 | 0.703 |
| **2** | **0.816** | **0.087** | **0.815** |
| 4 | 0.957 | 0.038 | 0.967 |
| 8 | 0.960 | 0.038 | 0.967 |

So C₀ = 2 still reconstructs recognizable shapes but is clearly compressed, which makes it the most informative setting to visualize.

No pretrained C₀ = 2 model is published. The authors release only `kl_d512_m512_l8` and `ae_d512_m512`. So we train our own.

## Setup

The README setup with C₀ = 2 would need about 2,000+ GPU-hours on Kaggle's 2× T4, so the run is reduced. Config: [`configs/kl_d512_m256_l2_d8_2cat.yaml`](../configs/kl_d512_m256_l2_d8_2cat.yaml).

| | README setup | This experiment | Why |
|---|---|---|---|
| Latent channels C₀ | 8 | **2** | the subject of the experiment |
| Latents per shape M | 512 | **256** | about half the cost; 256 points per plot is still plenty |
| Decoder self-attention blocks | 24 | **8** | about 0.4× the cost; all of these blocks are in the decoder, so the encoder that produces the latents is unchanged |
| Categories | 55 | **airplane, chair** | fewer shapes per epoch; two very different shape types should be easy to tell apart in plots |
| Points stored per shape (volume / near-surface / surface) | 500k / 500k / 100k | **50k / 50k / 30k**, a fixed random subset made by [`kaggle/prepare_subset.py`](../kaggle/prepare_subset.py) | The full data is 645 GB; this subset is about 16 GB and fits on Kaggle. Training draws 1024 + 1024 query points and 2048 surface points per sample, so each kept point is reused about 13 times over 40 epochs. Validation IoU is computed on the 50k kept volume points instead of 500k. |
| Precision | fp32 | **fp16 mixed precision** | faster on T4 tensor cores. The point embedding's Fourier features stay in fp32, since fp16 would distort them. |
| Epochs | 200 | **40** (2 warm-up) | sized to fit one 11-hour Kaggle session; each shape is still seen 640 times (16 per epoch) |
| Effective batch, learning rate | 512, 2e-4 | same | |
| KL weight, input points, query points | 1e-3, 2048, 1024 + 1024 | same | |

The model has 39M parameters, against 106M for the full model. Training costs 81 GFLOP per sample, about 0.21× of the full model (measured). At the speed measured on 2× T4 (about 15 min per epoch), 40 epochs take about 10 hours, which is one Kaggle session. That figure assumes about 10k training shapes and data loading that keeps up. The notebook measures the real figure before training. If training runs over, it saves a checkpoint and continues in the next session.

How to run it: [`kaggle/KAGGLE.md`](../kaggle/KAGGLE.md).

## Expectations

These are hypotheses, not results:

- Reconstruction IoU will be **below the paper's 0.816**, because the model is smaller and trained for less time. By how much is unknown. As a rough reading, above 0.7 is usable for visualization, and if IoU levels off well below that, train more epochs first.
- The 2-channel bottleneck dominates the error, so cutting the decoder from 24 to 8 blocks should cost relatively little. This is untested.
- Because the KL weight is small (1e-3), the latents will probably not look like N(0, 1). How far they spread is one of the things to look at.

## Latent pairs: two chairs, two airplanes

Script: [`experiments/plot_latent_pairs.py`](plot_latent_pairs.py). It encodes two chairs and two airplanes from the `test` split (not seen in training) and draws their 4 × 256 latents in one scatter. Each class has one hue (chairs blue, airplanes orange), and each shape has one tone of it. The figure also shows the input point clouds and a 4 × 4 matrix of distances between the latent sets.

**Hypothesis:** the two chairs' latents are close to each other, the two airplanes' latents are close to each other, and chairs are far from airplanes.

**Distance between two shapes.** A shape's latents are an unordered set: their order comes from farthest point sampling with a random start. So the distance is the mean Euclidean distance under the optimal one-to-one matching of the two sets of 256 points (earth mover's distance), not a comparison of latent *i* with latent *i*.

**Two shapes per class can't prove the hypothesis on their own.** The script therefore also encodes `--n_stats` shapes per class (50 by default) and reports:
- the mean within-chair, within-airplane and between-class distances,
- the share of shapes whose nearest neighbour in latent space has the same class,
- the AUC that a within-class pair is closer than a between-class pair,
- the percentile of each plotted pair in those distributions, which shows whether the four plotted shapes are typical.

Report these numbers together with the figure.

**Baseline: an untrained encoder.** The encoder is a function of the input geometry, so even random weights can map chairs and airplanes to different places. On synthetic boxes and crosses, a random-weight encoder already separated the two classes, with an AUC of 0.95. Run the same script with `--pth random`. The trained model's separation means something only to the extent that it beats this baseline.

Also check each shape's reconstruction IoU, which the script prints: if the autoencoder doesn't reconstruct the shapes, its latents say little.

Run it after training (GPU or CPU; it takes a few minutes, mostly the `--n_stats` encodings):

```
python experiments/plot_latent_pairs.py --pth <checkpoint.pth> --data_path <data> --out output/analysis/latent_pairs
python experiments/plot_latent_pairs.py --pth random          --data_path <data> --out output/analysis/latent_pairs_random
```

To choose the shapes yourself, pass `--chairs <id>,<id> --airplanes <id>,<id>`; by default they are drawn at random from the split with `--seed`. Outputs: `latent_pairs.png`/`.pdf`, `latents.csv` (every plotted latent, with its mean, std and FPS surface point), `latent_pairs.npz` and `summary.json`. On Kaggle, add the data notebook's output and the training output as inputs, clone the repository, and set `--data_path` to the folder that holds `ShapeNetV2_point` and `ShapeNetV2_watertight`. The script uses a pure-PyTorch fps if `torch_cluster` isn't installed.

## Reconstruction check: the first five shapes of each class

Script: [`experiments/decode_shapes.py`](decode_shapes.py). Before reading anything into the latents, check that the autoencoder reconstructs the shapes. The script takes the first 5 chairs and the first 5 airplanes of `test.lst` (the same shapes for every run and every checkpoint). It encodes each one to the posterior mean, decodes a 129³ grid and extracts the mesh with marching cubes, then measures, as `eval.py` does:
- IoU on the stored uniform volume points (what `test_iou` in the training log uses),
- IoU on the near-surface points, which is stricter about thin parts,
- Chamfer distance and F-score (threshold 0.02) against the stored surface points.

The figure shows each input point cloud above its reconstruction. Compare with the paper's C₀ = 2 values: IoU 0.816, Chamfer 0.087, F-score 0.815.

```
python experiments/decode_shapes.py --pth <checkpoint.pth> --data_path <data> --out output/analysis/reconstructions
```

`--n` sets how many shapes per class to measure, and `--show` how many of them to draw. `--latent sample` decodes a posterior sample, as training and `eval.py` do. Outputs: `reconstructions.png`, `metrics.csv`, `summary.json`, and the meshes as `.ply`.

## Global review notebook

[`experiments/review_c0_2.ipynb`](review_c0_2.ipynb) runs the whole review from one checkpoint: the training curves from `log.txt`, the reconstruction check above (and optionally `eval.py` on the whole test split), the latent pairs for the trained and the untrained encoder, the chair/airplane separation over every test shape (all latents with each shape's mean latent, and the latent-set distance between every pair of shapes: the mean over all chair–airplane pairs against the mean within each class, with the AUC and nearest-neighbour share), the four planned analyses below (with an interactive slider from one shape to another: the latents moving along their matching on one side, the decoded mesh on the other), and a summary table saved as `review_summary.json`. On Kaggle, give it a T4 GPU, Internet, and two inputs: the data notebook's output and the training notebook's output. It finds the data and the newest checkpoint by itself. The helper functions are in [`experiments/latent_analysis.py`](latent_analysis.py).

## Planned analysis

To do after training (all four are implemented in the review notebook; item 2 is also partly covered by `plot_latent_pairs.py` above):

1. **One shape:** scatter its 256 latents, colored by the x, y or z position of the surface point each latent comes from (the encoder's farthest-point samples). This tests whether the latent layout follows the geometry.
2. **Many shapes:** overlay latents of many airplanes and chairs, colored by category, together with the N(0, 1) prior.
3. **Posterior noise per channel:** the encoder's predicted standard deviation for each channel. A channel whose value stays near 1 carries almost no information.
4. **Interpolation:** decode linear interpolations between two shapes' latent sets.

Use the posterior **mean** for plots. `encode()` returns a random sample, and it doesn't return the sampled surface points, so the plotting script must compute both itself.

## Status

- Code: checkpointing that resumes mid-epoch, the reduced model, category filter, mixed precision, and the Kaggle notebook are done. They were tested on CPU only.
- GPU smoke test (`kaggle/smoke_test.py`), first run on 2× T4 (PyTorch 2.11, CUDA 13.0):
  - Passed: fps, fused attention, fp16 accuracy, memory and speed, learning.
    - fp16 is 2.41× faster than fp32: 0.64 s per step of 64 on one GPU, about 100 samples/s, with 9.5 of 15.6 GB peak memory.
    - Without the fp32 guard, the Fourier features would be off by up to 0.31.
  - Failed, now fixed: two failures caused by the test, not the training code (stale files in the work folder, and synthetic shapes that weren't scaled like the training inputs). The two-GPU resume and `eval.py` still need a rerun.
  - Projected from the measured speed, assuming about 10k training shapes: about 15 min per epoch, so roughly 10 h for the 40 configured epochs if the GPUs set the pace. Data loading hasn't been measured on real data yet.
- GPU smoke test, second run with real data: all 9 checks passed. Two-GPU stop and resume work, `eval.py` runs, and the synthetic learning check reached validation IoU 0.73. The real data has 10,013 training shapes (3,742 airplanes, 6,271 chairs) and 270 validation shapes. At 96 samples/s per GPU, one epoch takes about 15.5 min, so 40 epochs take about 10.3 h if the GPUs set the pace.
- Data: complete (airplane + chair, about 16 GB), built on Kaggle by `kaggle/prepare_data_kaggle.ipynb` over several sessions. Google Drive's daily download quota (shared by all users of the files) refused `occupancies.zip` several times; the retry loop got it through.
- Training, session 1: stopped cleanly at the 11-hour budget in epoch 36 (checkpoint `checkpoint-36-it628.pth`, about halfway through the epoch), so about 18 min per epoch including setup, a little slower than projected. Epoch 35: train loss 0.0726, KL 3.36, train IoU 0.746, **validation IoU 0.720**. Train IoU was still rising slowly (0.740 at epoch 31). About 3.5 epochs (roughly 1 h) remain for session 2.
- Training, session 2: resumed from that checkpoint and **finished all 40 epochs** (training time 1 h 06 min, 16.5 min per epoch). Final checkpoint `checkpoint-39.pth`. Epoch 39: train loss 0.0720, KL 3.37, train IoU 0.748, **validation IoU 0.720** (270 validation shapes), against 0.816 in the paper. The last four epochs added almost nothing (validation IoU 0.7198 → 0.7203), so the run has converged for this learning-rate schedule.
  - Validation IoU: 0.251 (epoch 0), 0.593 (5), 0.622 (10), 0.678 (15), 0.694 (20), 0.704 (25), 0.715 (30), 0.720 (35), 0.720 (39). The gains shrink as the cosine learning rate decays (6.4e-5 at epoch 25, 7.8e-6 at epoch 35).
  - Generalization gap: training and validation volume BCE are equal at epoch 5 (0.050), but from epoch 20 the validation loss stays flat (0.039 → 0.038) while the training loss keeps falling (0.031 → 0.025). The model is not overfitting, since validation loss doesn't rise, but further gains on the training shapes no longer carry over to new ones. A longer schedule would therefore probably improve validation IoU by less than the training curve suggests.
  - The KL rises steadily to 3.37 per latent value (validation 3.38). With a KL weight of 1e-3, the posteriors move well away from N(0, 1), as expected.
  - The downloaded output (checkpoint, `log.txt`, `stdout.log`, `run_info.json`) is in `experiments/kl_d512_m256_l2_d8/`. The checkpoint loads strictly into `kl_d512_m256_l2_d8` (38.9M parameters, epoch 39, all weights finite). The IoU is above the 0.7 that this plan calls usable for visualization. The running average during validation fell from about 0.77 to 0.72 partway through, which suggests one category (probably chairs, listed second) reconstructs worse than the other. The review notebook's per-class table will confirm or refute this.
- `experiments/plot_latent_pairs.py`: tested end to end on CPU with synthetic shapes and random weights only; not yet run on a trained model.
- `experiments/decode_shapes.py` and `experiments/review_c0_2.ipynb`: tested end to end on CPU with synthetic box shapes and a briefly trained model only; not yet run on the real checkpoint.
- Results: none yet.
