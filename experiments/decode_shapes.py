"""C0 = 2 experiment: check reconstruction quality on the first shapes of each class.

Takes the first --n chairs and the first --n airplanes of the split list (test.lst by default,
so shapes not seen in training, in file order, so every run and every checkpoint looks at
the same shapes), then for each shape:

  1. encodes its 2048 input surface points to the posterior mean (or a posterior sample),
  2. decodes a (res+1)^3 occupancy grid in [-1, 1]^3 and extracts the level-0 mesh with
     marching cubes,
  3. measures, as eval.py does:
       - IoU on the stored volume points (uniform in the cube; what the training log's test_iou uses),
       - IoU on the stored near-surface points (harder: thin parts and the exact surface position),
       - Chamfer distance and F-score (threshold 0.02) between the mesh and the stored surface points.

The paper reports, for C0 = 2 with the full model and training: IoU 0.816, Chamfer 0.087,
F-score 0.815 (55 categories, 500k volume and 100k surface points per shape). The stored
data here keeps 50k / 50k / 30k points per shape, so the numbers are comparable but not identical.

Outputs in --out:
  reconstructions.png        input point cloud above its reconstruction, for the first --show shapes per class
  metrics.csv                one row per shape
  summary.json               per-shape and per-class metrics, with the paper's reference values
  meshes/<class>_<k>_<id>.ply   the reconstructed meshes of the drawn shapes

    python experiments/decode_shapes.py --pth output/ae/kl_d512_m256_l2_d8/checkpoint-39.pth \\
        --data_path ~/data --out output/analysis/reconstructions
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# plot_latent_pairs installs the pure-PyTorch fps fallback when torch_cluster is missing,
# and adds the repository root to sys.path, before models_ae is imported.
from plot_latent_pairs import (CLASSES, SURFACE, INK, INK2, MUTED, encode_posterior,  # noqa: E402
                               load_surface, read_split, shape_seed)
import models_ae  # noqa: E402

PAPER_C0_2 = {'iou': 0.816, 'chamfer': 0.087, 'fscore': 0.815}
FSCORE_THRESHOLD = 0.02


def load_model(name, pth, seed, device):
    """The autoencoder with the checkpoint's weights, or random weights for pth == 'random'."""
    torch.manual_seed(seed)
    model = models_ae.__dict__[name]()
    if pth == 'random':
        epoch = None
    else:
        state = torch.load(pth, map_location='cpu', weights_only=False)
        model.load_state_dict(state['model'] if 'model' in state else state, strict=True)
        epoch = state.get('epoch') if isinstance(state, dict) else None
    return model.to(device).eval(), epoch


def load_points(data, cat, sid):
    with np.load(os.path.join(data, 'ShapeNetV2_point', cat, sid + '.npz')) as d:
        return {'vol': (d['vol_points'].astype(np.float32), d['vol_label'].astype(np.float32)),
                'near': (d['near_points'].astype(np.float32), d['near_label'].astype(np.float32))}


def load_all_surface(data, cat, sid):
    """Every stored surface point, scaled like the training inputs (reference for Chamfer and F-score)."""
    with open(os.path.join(data, 'ShapeNetV2_point', cat, sid + '.npy'), 'rb') as f:
        scale = np.load(f).item()
    with np.load(os.path.join(data, 'ShapeNetV2_watertight', cat, '4_pointcloud', sid + '.npz')) as d:
        return d['points'].astype(np.float32) * scale


@torch.no_grad()
def decode_chunked(model, latents, queries, chunk=100000):
    """model.decode, with the latent self-attention run once and the queries split into chunks."""
    x = model.proj(latents)
    for self_attn, self_ff in model.layers:
        x = self_attn(x) + x
        x = self_ff(x) + x
    out = []
    for i in range(0, queries.shape[1], chunk):
        q = model.point_embed(queries[:, i:i + chunk])
        h = model.decoder_cross_attn(q, context=x)
        if model.decoder_ff is not None:
            h = h + model.decoder_ff(h)
        out.append(model.to_outputs(h).squeeze(-1))
    return torch.cat(out, dim=1)


def iou(logits, labels):
    pred = (logits >= 0).float()
    return float((pred * labels).sum() / ((pred + labels).gt(0).sum() + 1e-5))


def make_grid(res, device):
    lin = torch.linspace(-1, 1, res + 1)
    g = torch.stack(torch.meshgrid(lin, lin, lin, indexing='ij'), dim=-1)   # g[i, j, k] = (x_i, y_j, z_k)
    return g.reshape(1, -1, 3).to(device)


def grid_to_mesh(logits, res):
    """Level-0 mesh of the decoded grid in [-1, 1] coordinates, or None if there is no surface."""
    import mcubes
    import trimesh
    vol = logits.view(res + 1, res + 1, res + 1).float().cpu().numpy()
    verts, faces = mcubes.marching_cubes(vol, 0)
    if len(faces) == 0:
        return None
    return trimesh.Trimesh(verts * (2.0 / res) - 1.0, faces, process=False)


def chamfer_fscore(mesh, surface, n=100000, seed=0):
    """As eval.py: Chamfer = mean distance gt->mesh + mean distance mesh->gt; F-score at 0.02."""
    import trimesh
    from scipy.spatial import cKDTree
    pred, _ = trimesh.sample.sample_surface(mesh, n, seed=seed)
    d_gt = cKDTree(pred).query(surface)[0]      # each gt point to the mesh
    d_pred = cKDTree(surface).query(pred)[0]    # each mesh point to the gt
    precision = float((d_pred < FSCORE_THRESHOLD).mean())   # mesh points close to the gt
    recall = float((d_gt < FSCORE_THRESHOLD).mean())        # gt points covered by the mesh
    f = 2 * recall * precision / (recall + precision) if recall + precision > 0 else 0.0
    return float(d_gt.mean() + d_pred.mean()), f


def reconstruct(model, data, cat, sid, args, device, grid):
    pc = load_surface(data, cat, sid, model.num_inputs, args.seed)     # same 2048 points as plot_latent_pairs.py
    torch.manual_seed(shape_seed(args.seed, cat, sid))                  # fps random start, and the posterior sample
    mean, std, _ = encode_posterior(model, torch.from_numpy(pc)[None].to(device))
    latents = mean if args.latent == 'mean' else mean + std * torch.randn_like(std)
    pts = load_points(data, cat, sid)
    res = {'pc': pc}
    for key, (p, lab) in pts.items():
        logits = decode_chunked(model, latents, torch.from_numpy(p)[None].to(device), args.chunk)[0].cpu()
        res['iou_' + key] = iou(logits, torch.from_numpy(lab))
    t = time.time()
    mesh = grid_to_mesh(decode_chunked(model, latents, grid, args.chunk)[0], args.res)
    res['mesh'] = mesh
    if mesh is None:
        res.update(chamfer=float('nan'), fscore=0.0, faces=0)
    else:
        res['chamfer'], res['fscore'] = chamfer_fscore(mesh, load_all_surface(data, cat, sid), seed=args.seed)
        res['faces'] = len(mesh.faces)
    res['mesh_seconds'] = time.time() - t
    res['posterior_std'] = std[0].float().mean(0).cpu().numpy().tolist()
    return res


def shade(mesh, rgb):
    """Face colours: the class colour with Lambert shading, light from the upper front."""
    tri = mesh.vertices[mesh.faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    light = np.array([0.35, 0.85, 0.4])        # (x, y, z) in ShapeNet coordinates, y is up
    light /= np.linalg.norm(light)
    s = 0.45 + 0.55 * np.abs(n @ light)
    return np.concatenate([np.clip(s[:, None] * rgb[None], 0, 1), np.ones((len(s), 1))], axis=1)


def make_figure(rows, args, title, path):
    """Per class: one row of input point clouds, one row of reconstructed meshes, in matching boxes."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 8.5, 'text.color': INK,
                         'figure.facecolor': SURFACE, 'savefig.facecolor': SURFACE})
    classes = [c for c in CLASSES if any(r['class'] == c[0] for r in rows)]
    ncol = max(sum(r['class'] == c[0] for r in rows) for c in classes)
    fig = plt.figure(figsize=(max(2.6 * ncol, 8), 2.55 * 2 * len(classes) + 0.75))
    top = 1 - 0.75 / fig.get_figheight()
    gs = fig.add_gridspec(2 * len(classes), ncol, left=0.01, right=0.99, bottom=0.01, top=top,
                          hspace=0.12, wspace=0.02)

    def box(ax, p):
        # ShapeNet is y-up: draw (x, z, y). Same box for the input and the reconstruction.
        c, lim = (p.max(0) + p.min(0)) / 2, (p.max(0) - p.min(0)).max() / 2 * 1.05
        ax.set_xlim(c[0] - lim, c[0] + lim); ax.set_ylim(c[2] - lim, c[2] + lim); ax.set_zlim(c[1] - lim, c[1] + lim)
        ax.set_box_aspect((1, 1, 1), zoom=1.25)
        ax.view_init(elev=20, azim=-60)
        ax.set_axis_off()

    for ci, (name, cat, tones) in enumerate(classes):
        crow = [r for r in rows if r['class'] == name]
        for k, r in enumerate(crow):
            p = r['pc']
            ax = fig.add_subplot(gs[2 * ci, k], projection='3d')
            ax.scatter(p[:, 0], p[:, 2], p[:, 1], s=0.5, c=tones[1], linewidths=0, depthshade=False)
            box(ax, p)
            ax.text2D(0.5, 0.98, '%s %d  %s\ninput: %d surface points' % (name, k + 1, r['id'][:12], len(p)),
                      transform=ax.transAxes, ha='center', va='top', fontsize=7.5, color=INK2)
            ax = fig.add_subplot(gs[2 * ci + 1, k], projection='3d')
            if r['mesh'] is None:
                ax.text2D(0.5, 0.5, 'empty reconstruction\n(no surface at level 0)', transform=ax.transAxes,
                          ha='center', va='center', color=MUTED)
            else:
                v = r['mesh'].vertices[:, [0, 2, 1]]
                ax.add_collection3d(Poly3DCollection(v[r['mesh'].faces], facecolors=shade(r['mesh'], np.array(to_rgb(tones[0]))),
                                                     edgecolors='none'))
            box(ax, p)
            ax.text2D(0.5, 0.98, 'IoU %.3f (near-surface %.3f)\nChamfer %.3f   F-score %.3f'
                      % (r['iou_vol'], r['iou_near'], r['chamfer'], r['fscore']),
                      transform=ax.transAxes, ha='center', va='top', fontsize=7.5, color=INK)
    fig.text(0.01, 1 - 0.12 / fig.get_figheight(), title, fontsize=11, weight='bold', va='top', color=INK)
    fig.savefig(path, dpi=args.dpi)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', default='kl_d512_m256_l2_d8')
    p.add_argument('--pth', required=True, help='checkpoint, or "random" for untrained weights')
    p.add_argument('--data_path', required=True, help='folder with ShapeNetV2_point and ShapeNetV2_watertight')
    p.add_argument('--out', default='output/analysis/reconstructions')
    p.add_argument('--split', default='test')
    p.add_argument('--n', type=int, default=5, help='shapes per class, the first ones of the split list')
    p.add_argument('--show', type=int, default=5, help='of these, how many per class to draw and save as meshes')
    p.add_argument('--res', type=int, default=128, help='marching-cubes grid: (res+1)^3 points, as eval.py')
    p.add_argument('--latent', choices=['mean', 'sample'], default='mean',
                   help='decode the posterior mean (deterministic) or a sample (as training and eval.py do)')
    p.add_argument('--chunk', type=int, default=100000, help='query points per decoder call')
    p.add_argument('--dpi', type=int, default=150)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()
    args.data_path = os.path.expanduser(args.data_path)
    os.makedirs(os.path.join(args.out, 'meshes'), exist_ok=True)
    device = torch.device(args.device)

    model, epoch = load_model(args.model, args.pth, args.seed, device)
    trained = 'untrained, random weights' if args.pth == 'random' else 'epoch %s' % epoch
    print('%s: %s (%s), %s latents, grid %d^3, %s split' % (args.model, args.pth, trained, args.latent,
                                                           args.res + 1, args.split), flush=True)
    grid = make_grid(args.res, device)

    rows = []
    for name, cat, _ in CLASSES:
        ids = read_split(args.data_path, cat, args.split)[:args.n]
        for k, sid in enumerate(ids):
            r = reconstruct(model, args.data_path, cat, sid, args, device, grid)
            r.update({'class': name, 'category': cat, 'index': k, 'id': sid})
            rows.append(r)
            print('%-8s %d  %s  IoU %.3f  near-surface IoU %.3f  Chamfer %.4f  F-score %.3f  (%d faces, %.1f s)'
                  % (name, k + 1, sid, r['iou_vol'], r['iou_near'], r['chamfer'], r['fscore'], r['faces'],
                     r['mesh_seconds']), flush=True)
            if k < args.show and r['mesh'] is not None:
                r['mesh_file'] = os.path.join('meshes', '%s_%d_%s.ply' % (name, k + 1, sid))
                r['mesh'].export(os.path.join(args.out, r['mesh_file']))

    keys = ('iou_vol', 'iou_near', 'chamfer', 'fscore')
    per_class = {}
    for name, cat, _ in CLASSES + [('all', None, None)]:
        sel = [r for r in rows if name == 'all' or r['class'] == name]
        if sel:
            # Chamfer is nan for empty meshes: averaged over the shapes that have a mesh.
            per_class[name] = {k: float(np.mean([r[k] for r in sel if not np.isnan(r[k])] or [np.nan]))
                               for k in keys}
            per_class[name]['n'] = len(sel)
            per_class[name]['empty_meshes'] = sum(r['mesh'] is None for r in sel)
    print('\n%-9s %6s %8s %8s %8s %8s' % ('', 'n', 'IoU', 'near IoU', 'Chamfer', 'F-score'))
    for name, m in per_class.items():
        print('%-9s %6d %8.3f %8.3f %8.4f %8.3f' % (name, m['n'], m['iou_vol'], m['iou_near'], m['chamfer'], m['fscore']))
    print('%-9s %6s %8.3f %8s %8.4f %8.3f' % ('paper', '55 cat', PAPER_C0_2['iou'], '-', PAPER_C0_2['chamfer'],
                                             PAPER_C0_2['fscore']))
    empty = [r for r in rows if r['mesh'] is None]
    if empty:
        print('WARNING: %d shapes gave an empty mesh: Chamfer is nan for them and their F-score is 0' % len(empty))

    with open(os.path.join(args.out, 'metrics.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['class', 'category', 'index', 'id', *keys, 'faces', 'posterior_std_c1', 'posterior_std_c2'])
        for r in rows:
            w.writerow([r['class'], r['category'], r['index'] + 1, r['id'],
                        *('%.6f' % r[k] for k in keys), r['faces'], *('%.6f' % s for s in r['posterior_std'])])
    summary = {'model': args.model, 'checkpoint': args.pth, 'epoch': epoch, 'split': args.split,
               'latent': args.latent, 'grid': args.res + 1, 'seed': args.seed,
               'fscore_threshold': FSCORE_THRESHOLD, 'paper_c0_2': PAPER_C0_2, 'per_class': per_class,
               'shapes': [{k: r.get(k) for k in ('class', 'category', 'index', 'id', *keys, 'faces',
                                                  'posterior_std', 'mesh_file')} for r in rows]}
    with open(os.path.join(args.out, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=1)

    shown = [r for r in rows if r['index'] < args.show]
    if shown:
        title = ('C₀ = 2 autoencoder (%s, %s)\nfirst %d %s shapes per class: input, then reconstruction from the %s latents'
                 % (args.model, trained, min(args.show, args.n), args.split, 'posterior-mean' if args.latent == 'mean' else 'sampled'))
        make_figure(shown, args, title, os.path.join(args.out, 'reconstructions.png'))
    print('wrote', ', '.join(os.path.join(args.out, x) for x in
                             (['reconstructions.png'] if shown else []) + ['metrics.csv', 'summary.json', 'meshes/']))


if __name__ == '__main__':
    main()
