# 3DShape2VecSet in context: what the paper changed

> Biao Zhang, Jiapeng Tang, Matthias Nießner, Peter Wonka. **3DShape2VecSet: A 3D Shape Representation for Neural Fields and Generative Diffusion Models.** ACM Transactions on Graphics 42(4), SIGGRAPH 2023. [arXiv:2301.11445](https://arxiv.org/abs/2301.11445) · [HTML](https://arxiv.org/html/2301.11445v3)

**In one sentence:** the paper represents a 3D shape as an unordered **set of latent vectors with no explicit positions**. Cross-attention builds the set from a point cloud and decodes it back into an occupancy field. A latent made of tokens with no positions suits transformers and latent diffusion, so the same representation reconstructs better than earlier neural fields and is easier to generate.

Links marked **[cited]** point to works in the paper's own reference list. Everything else is marked as not cited.

---

## 1. The problem: where do a neural field's latents live?

A *neural field* decodes a shape as a function: given a query point **x**, predict occupancy (inside or outside) or a signed distance, conditioned on a latent code. The family of methods differs mainly in **how that latent is structured**.

| Approach | Latent | Strength | Weakness |
|---|---|---|---|
| **One global vector**: Occupancy Networks [[cited]](https://arxiv.org/abs/1812.03828), DeepSDF [[cited]](https://arxiv.org/abs/1901.05103), IM-NET [[cited]](https://arxiv.org/abs/1812.02822) | One vector for the whole shape | Simple, compact | Smooth and blurry: one vector cannot hold fine detail |
| **Regular grids**: Convolutional Occupancy Networks [[cited]](https://arxiv.org/abs/2003.04618), IF-Net [[cited]](https://arxiv.org/abs/2003.01456); triplanes as in EG3D [[cited]](https://arxiv.org/abs/2112.07945) and triplane diffusion [[cited]](https://arxiv.org/abs/2211.16677) | Features on a 3D grid or three 2D planes. The decoder interpolates them (trilinear or bilinear) at **x** | Local detail, high reconstruction quality | Most cells describe empty space and size grows with resolution. The paper says such a representation is too large for generative models, which then work only with very low-resolution grids |
| **Irregular grid**: 3DILG [[cited]](https://arxiv.org/abs/2205.13914) (Zhang, Nießner & Wonka, NeurIPS 2022, the same first author's previous paper) | Latents attached to points sampled on the surface: pairs (position **xᵢ**, feature **fᵢ**). The decoder interpolates from the neighbouring latents | Sparse: capacity goes where the surface is | The generator must produce positions *and* features. 3DILG used autoregressive models for this |

Generative models built on these representations are the paper's comparison points:
- Neural Wavelet-domain Diffusion [[cited]](https://arxiv.org/abs/2209.08725)
- AutoSDF [[cited]](https://arxiv.org/abs/2203.09516)
- ShapeFormer [[cited]](https://arxiv.org/abs/2201.10326)
- SDF-StyleGAN [[cited]](https://arxiv.org/abs/2206.12055)
- PVD (point-voxel diffusion) [[cited]](https://arxiv.org/abs/2104.03670)
- LION [[cited]](https://arxiv.org/abs/2210.06978)
- DiffusionSDF [[cited]](https://arxiv.org/abs/2211.13757)

## 2. What 3DShape2VecSet changed

### 2.1 Positions are removed

A shape becomes {**f₁, …, f_M**}: M vectors of width C, with no coordinates attached. Spatial information has to be stored inside the vectors themselves. That is the "VecSet" of the title.

The paper also cites the Scene Representation Transformer [[cited]](https://arxiv.org/abs/2111.13152), which encodes images into a "set-latent" representation for novel-view synthesis: the same idea of a set of latents, used for scenes instead of shapes.

### 2.2 The encoder is cross-attention

The input is 2048 surface points. Each point gets a Fourier-feature embedding, the positional encoding popularised by NeRF [[cited]](https://arxiv.org/abs/2003.08934). M query vectors then cross-attend to these embeddings. The paper compares two kinds of query:

- **Learnable queries**: M free vectors learned during training. The paper says these are inspired by DETR [[cited]](https://arxiv.org/abs/2005.12872) and Perceiver [[cited]](https://arxiv.org/abs/2103.03206).
- **Point queries**: the embeddings of M points picked from the input by farthest-point sampling (fps). Fps is the sampling step of PointNet++ [[cited]](https://arxiv.org/abs/1706.02413).

Point queries are better in every category: mean IoU 0.965 against 0.955. They are the default, and this repo uses them (the `fps` call in [`models_ae.py`](../models_ae.py)). Each latent therefore starts out "about" one surface point and then collects information from the whole shape.

### 2.3 The decoder learns the interpolation

The latents pass through a stack of self-attention blocks, as in the Transformer [[cited]](https://arxiv.org/abs/1706.03762): 24 in the full model, 8 in this repo's C₀ = 2 run. Then the embedding of a query point **x** cross-attends to the whole set and predicts occupancy.

This replaces the hand-designed interpolation of earlier methods: ConvONet's trilinear interpolation and 3DILG's nearest-neighbour interpolation. The network learns which latents matter for a given **x**.

### 2.4 A KL bottleneck makes the latent suitable for diffusion

Each 512-channel latent is compressed to C₀ channels by a KL block, as in a variational autoencoder [[cited]](https://arxiv.org/abs/1312.6114), with a small KL weight (1e-3). This is the recipe of Latent Diffusion [[cited]](https://arxiv.org/abs/2112.10752) for images, applied to shapes: first learn a compact latent, then train the generative model in that space.

The paper's ablation (Table 5) finds that **reducing C₀ is a much better way to compress than reducing M**.

### 2.5 Diffusion runs directly on the set

The second stage is a transformer that denoises the M × C₀ set, trained and sampled with the EDM formulation [[cited]](https://arxiv.org/abs/2206.00364). DDPM [[cited]](https://arxiv.org/abs/2006.11239) is the base diffusion model. In this repo's [`models_class_cond.py`](../models_class_cond.py):

- Each block has self-attention over the latents, plus cross-attention to the condition.
- The noise level enters through adaptive layer norm.
- A positional embedding over the latents is present but commented out, since the set has no order.

The paper shows several tasks:
- unconditional generation
- category-conditioned generation
- point-cloud completion (compared with ShapeFormer)
- image-to-3D (compared with IM-NET and OccNet)
- text-to-3D, using prompts from ShapeGlot [[cited]](https://arxiv.org/abs/1905.02925)

**Why this matters:** without a grid or explicit positions, a shape is just a sequence of tokens, so the standard transformer and diffusion tools apply directly, as they do for text or image patches.

## 3. Key numbers from the paper

All results are on ShapeNet [[cited]](https://arxiv.org/abs/1512.03012), the 55-category version.

**Reconstruction** (Table 3, autoencoding from point clouds, mean over the 55 categories):

| | OccNet | ConvONet | IF-Net | 3DILG | Ours, learnable queries | **Ours, point queries** |
|---|---|---|---|---|---|---|
| IoU ↑ | 0.825 | 0.888 | 0.934 | 0.953 | 0.955 | **0.965** |
| Chamfer ↓ | 0.072 | 0.052 | 0.041 | 0.040 | 0.039 | **0.038** |
| F-score ↑ | 0.858 | 0.933 | 0.967 | 0.966 | 0.966 | **0.970** |

**Number of latents M** (Table 4, autoencoder without KL):

| M | 64 | 128 | 256 | 512 |
|---|---|---|---|---|
| IoU | 0.916 | 0.940 | 0.956 | 0.965 |

**Channels per latent C₀** (Table 5, KL autoencoder with M = 512):

| C₀ | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| IoU | 0.727 | **0.816** | 0.957 | 0.960 | 0.962 | 0.963 | 0.964 |

Reconstruction hardly changes from C₀ = 8 upward, but generation quality does. The paper recommends **C₀ = 32**, which gives the best unconditional generation (Table 6): surface-FPD 0.76 against 1.89 for 3DILG. Against PVD (Table 7), the gap is large in every metric: rendering-FID 17.08 against 270.64.

## 4. What this means for the C₀ = 2 experiment

See [`c0_2_latent_space.md`](c0_2_latent_space.md).

- **The setting is at the knee of Table 5.** C₀ = 2 is the last value before reconstruction collapses (0.816 → 0.727 at C₀ = 1), so the latents are as small as they can be while still describing a shape.
- **The paper's 0.816 is not a target this run can reach.** That figure uses M = 512, 24 decoder blocks and 55 categories. This run uses M = 256 (worth about −0.01 IoU in Table 4, without KL), 8 decoder blocks and 40 epochs.
- **Section 4.1 of the notebook tests point 2.1 directly.** The representation drops explicit positions, so does position survive implicitly inside the vectors? Each latent is seeded from an fps point, so some positional signal is expected. The correlation of the untrained encoder (r ≈ 0.05) against the trained one (r ≈ 0.34 for chairs) separates what the architecture gives for free from what training adds.

## 5. What came after (not cited, since they were published later)

The VecSet autoencoder became the base "shape tokenizer" for most large 3D generators:

- **Michelangelo** ([arXiv:2306.17115](https://arxiv.org/abs/2306.17115), NeurIPS 2023): aligns the shape latents with CLIP image and text features.
- **CLAY** ([arXiv:2406.13897](https://arxiv.org/abs/2406.13897), SIGGRAPH 2024): a 1.5B-parameter latent diffusion transformer with a multi-resolution VAE.
- **LaGeM** ([arXiv:2410.01295](https://arxiv.org/abs/2410.01295)): a hierarchical successor by the same authors.
- **Dora** ([arXiv:2412.17808](https://arxiv.org/abs/2412.17808), CVPR 2025): keeps the architecture and changes *which* points are sampled, putting more on sharp edges and high curvature.
- **Hunyuan3D 2.0** ([arXiv:2501.12202](https://arxiv.org/abs/2501.12202)) and **TripoSG** ([arXiv:2502.06608](https://arxiv.org/abs/2502.06608)): flow-based and rectified-flow transformers on vector-set latents, at scale.
- **"Representing 3D Shapes with 64 Latent Vectors"** ([arXiv:2503.08737](https://arxiv.org/abs/2503.08737)): pushes the number of latents M down.

## 6. Related but *not* cited by the paper

These are often mentioned alongside 3DShape2VecSet because the architecture resembles them, but they are not in its reference list:

- **Perceiver IO** ([arXiv:2107.14795](https://arxiv.org/abs/2107.14795)): query-based decoding by cross-attention, close to the paper's decoder.
- **Set Transformer** ([arXiv:1810.00825](https://arxiv.org/abs/1810.00825)): its inducing points are learnable queries over a set.
- **Fourier Features Let Networks Learn High Frequency Functions** ([arXiv:2006.10739](https://arxiv.org/abs/2006.10739)): the analysis of the Fourier input embedding.

## 7. Reference list (cited works, by topic)

**Neural fields and latent layouts**
- Mescheder et al., Occupancy Networks, CVPR 2019 · [arXiv:1812.03828](https://arxiv.org/abs/1812.03828)
- Park et al., DeepSDF, CVPR 2019 · [arXiv:1901.05103](https://arxiv.org/abs/1901.05103)
- Chen & Zhang, Learning Implicit Fields for Generative Shape Modeling (IM-NET), CVPR 2019 · [arXiv:1812.02822](https://arxiv.org/abs/1812.02822)
- Peng et al., Convolutional Occupancy Networks, ECCV 2020 · [arXiv:2003.04618](https://arxiv.org/abs/2003.04618)
- Chibane et al., Implicit Functions in Feature Space (IF-Net), CVPR 2020 · [arXiv:2003.01456](https://arxiv.org/abs/2003.01456)
- Chan et al., Efficient Geometry-aware 3D GANs (EG3D, triplanes), CVPR 2022 · [arXiv:2112.07945](https://arxiv.org/abs/2112.07945)
- Zhang, Nießner & Wonka, 3DILG: Irregular Latent Grids, NeurIPS 2022 · [arXiv:2205.13914](https://arxiv.org/abs/2205.13914)
- Mildenhall et al., NeRF, ECCV 2020 · [arXiv:2003.08934](https://arxiv.org/abs/2003.08934)
- Sajjadi et al., Scene Representation Transformer, CVPR 2022 · [arXiv:2111.13152](https://arxiv.org/abs/2111.13152)

**Attention and point sets**
- Vaswani et al., Attention Is All You Need, NeurIPS 2017 · [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
- Jaegle et al., Perceiver, ICML 2021 · [arXiv:2103.03206](https://arxiv.org/abs/2103.03206)
- Carion et al., End-to-End Object Detection with Transformers (DETR), ECCV 2020 · [arXiv:2005.12872](https://arxiv.org/abs/2005.12872)
- Qi et al., PointNet, CVPR 2017 · [arXiv:1612.00593](https://arxiv.org/abs/1612.00593)
- Qi et al., PointNet++, NeurIPS 2017 · [arXiv:1706.02413](https://arxiv.org/abs/1706.02413)
- Zhao et al., Point Transformer, ICCV 2021 · [arXiv:2012.09164](https://arxiv.org/abs/2012.09164)

**Generative modelling**
- Kingma & Welling, Auto-Encoding Variational Bayes, ICLR 2014 · [arXiv:1312.6114](https://arxiv.org/abs/1312.6114)
- Ho et al., Denoising Diffusion Probabilistic Models, NeurIPS 2020 · [arXiv:2006.11239](https://arxiv.org/abs/2006.11239)
- Rombach et al., High-Resolution Image Synthesis with Latent Diffusion Models, CVPR 2022 · [arXiv:2112.10752](https://arxiv.org/abs/2112.10752)
- Karras et al., Elucidating the Design Space of Diffusion-Based Generative Models (EDM), NeurIPS 2022 · [arXiv:2206.00364](https://arxiv.org/abs/2206.00364)

**3D generation baselines**
- Hui et al., Neural Wavelet-domain Diffusion for 3D Shape Generation, SIGGRAPH Asia 2022 · [arXiv:2209.08725](https://arxiv.org/abs/2209.08725)
- Mittal et al., AutoSDF, CVPR 2022 · [arXiv:2203.09516](https://arxiv.org/abs/2203.09516)
- Yan et al., ShapeFormer, CVPR 2022 · [arXiv:2201.10326](https://arxiv.org/abs/2201.10326)
- Zheng et al., SDF-StyleGAN, SGP 2022 · [arXiv:2206.12055](https://arxiv.org/abs/2206.12055)
- Zhou et al., 3D Shape Generation and Completion through Point-Voxel Diffusion (PVD), ICCV 2021 · [arXiv:2104.03670](https://arxiv.org/abs/2104.03670)
- Zeng et al., LION: Latent Point Diffusion Models, NeurIPS 2022 · [arXiv:2210.06978](https://arxiv.org/abs/2210.06978)
- Chou et al., DiffusionSDF, 2022 · [arXiv:2211.13757](https://arxiv.org/abs/2211.13757)
- Shue et al., 3D Neural Field Generation using Triplane Diffusion, 2022 · [arXiv:2211.16677](https://arxiv.org/abs/2211.16677)
- Poole et al., DreamFusion, 2022 · [arXiv:2209.14988](https://arxiv.org/abs/2209.14988)

**Data**
- Chang et al., ShapeNet, 2015 · [arXiv:1512.03012](https://arxiv.org/abs/1512.03012)
- Achlioptas et al., ShapeGlot, ICCV 2019 · [arXiv:1905.02925](https://arxiv.org/abs/1905.02925)
