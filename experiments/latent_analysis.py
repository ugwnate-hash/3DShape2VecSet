"""Analyses of the C0 = 2 latent space, used by experiments/review_c0_2.ipynb.

These are the "planned analysis" items of experiments/c0_2_latent_space.md, after a measure of
how well the classes separate:
  0. class separation: latent-set distances between every pair of shapes of a split,
  1. one shape: its latents coloured by the position of the surface point each one comes from,
  2. many shapes: latents of both classes over the N(0, 1) prior,
  3. posterior noise per channel,
  4. interpolation between latent sets.

Every encoding uses the posterior mean and the same fixed input points and fps start as
plot_latent_pairs.py, so a shape always gives the same latents.
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_latent_pairs import (CLASSES, SURFACE, INK, INK2, MUTED, GRID,  # noqa: E402  (installs the fps fallback)
                               encode_posterior, load_surface, read_split, shape_seed)
from decode_shapes import decode_chunked, grid_to_mesh, make_grid, shade  # noqa: E402

TONES = {name: tones for name, _, tones in CLASSES}
SYNSET = {name: cat for name, cat, _ in CLASSES}


def style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.size': 9, 'text.color': INK, 'axes.labelcolor': INK2,
        'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.edgecolor': '#c3c2b7',
        'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
        'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
    })


def encode_ids(model, data, name, ids, device, seed=0):
    """Posterior mean, std and fps surface point of each shape: a list of dicts of M x 2 / M x 3 arrays."""
    cat = SYNSET[name]
    out = []
    for sid in ids:
        pc = load_surface(data, cat, sid, model.num_inputs, seed)
        torch.manual_seed(shape_seed(seed, cat, sid))
        mean, std, fps = encode_posterior(model, torch.from_numpy(pc)[None].to(device))
        out.append({'class': name, 'id': sid, 'pc': pc, 'mean': mean[0].float().cpu().numpy(),
                    'std': std[0].float().cpu().numpy(), 'fps': fps[0].float().cpu().numpy()})
    return out


def first_ids(data, name, split, n):
    return read_split(data, SYNSET[name], split)[:n]


# ---------- 0. class separation over a whole split ----------

_SETS = None   # the latent sets, shared with the worker processes of set_distance_matrix


def _distance_row(i):
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist
    row = np.zeros(len(_SETS))
    for j in range(i + 1, len(_SETS)):
        cost = cdist(_SETS[i], _SETS[j])
        r, c = linear_sum_assignment(cost)
        row[j] = cost[r, c].mean()
    return i, row


def set_distance_matrix(sets, workers=None):
    """All pairwise latent-set distances: the mean Euclidean distance under the optimal one-to-one
    matching of two shapes' latents (as in plot_latent_pairs.py). The latents are an unordered set,
    so latent i of one shape can't be compared with latent i of another. Rows run in parallel."""
    import multiprocessing as mp
    global _SETS
    _SETS = [np.asarray(s, np.float64) for s in sets]
    n = len(_SETS)
    D = np.zeros((n, n))
    workers = workers or os.cpu_count() or 1
    try:
        if workers > 1 and 'fork' in mp.get_all_start_methods():
            with mp.get_context('fork').Pool(workers) as pool:   # the workers inherit _SETS
                for i, row in pool.imap_unordered(_distance_row, range(n)):
                    D[i] = row
        else:
            for i in range(n):
                D[i] = _distance_row(i)[1]
    finally:
        _SETS = None
    return D + D.T


def _summary(v):
    return {'mean': float(v.mean()), 'std': float(v.std()), 'median': float(np.median(v)), 'n_pairs': int(len(v))}


def class_separation(D, labels, centroids=None):
    """Within- and between-class statistics of a distance matrix over every pair of shapes.

    auc: probability that a random same-class pair is closer than a random chair-airplane pair
    (0.5: the classes are mixed, 1: every same-class pair is closer than every cross-class pair).
    nearest_neighbour_same_class: share of shapes whose closest other shape has their class.
    centroids (n x 2, optional): the same means for the distance between the shapes' mean latents."""
    from scipy.stats import rankdata
    labels = np.asarray(labels)
    n = len(labels)
    iu = np.triu_indices(n, 1)
    a, b = labels[iu[0]], labels[iu[1]]
    d = D[iu]
    out = {'n_shapes': {name: int((labels == name).sum()) for name, _, _ in CLASSES}}
    for name, _, _ in CLASSES:
        out['within_' + name] = _summary(d[(a == name) & (b == name)])
    within, between = d[a == b], d[a != b]
    out['within_all'], out['between'] = _summary(within), _summary(between)
    out['between_over_within'] = float(between.mean() / within.mean())
    # AUC from ranks (Mann-Whitney U), ties counted half: no n_within x n_between array needed
    r = rankdata(np.concatenate([within, between]))
    u = r[len(within):].sum() - len(between) * (len(between) + 1) / 2
    out['auc'] = float(u / (len(within) * len(between)))
    Dn = D + np.diag(np.full(n, np.inf))
    out['nearest_neighbour_same_class'] = float((labels[Dn.argmin(1)] == labels).mean())
    if centroids is not None:
        from scipy.spatial.distance import pdist
        dc = pdist(np.asarray(centroids))
        out['centroid_within_all'], out['centroid_between'] = _summary(dc[a == b]), _summary(dc[a != b])
    return out


def separation_row(s):
    """The key numbers of class_separation, one table row."""
    row = {}
    for name, _, _ in CLASSES:
        row['within %s' % name] = s['within_' + name]['mean']
    row['between'] = s['between']['mean']
    row['between / within'] = s['between_over_within']
    if 'centroid_between' in s:
        row['mean-latent dist. within'] = s['centroid_within_all']['mean']
        row['mean-latent dist. between'] = s['centroid_between']['mean']
    row['nearest neighbour same class'] = s['nearest_neighbour_same_class']
    row['AUC within < between'] = s['auc']
    return row


def plot_all_shapes(panels, title, path=None):
    """panels: {label: {class: encodings}}. One column per model. Top: every latent of every shape,
    faint, with each shape's mean latent as a dot and each class's mean as a large ringed marker.
    Bottom: zoom on the shape means alone, where the per-shape and per-class means can be read."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    style()
    fig, axes = plt.subplots(2, len(panels), figsize=(6.2 * len(panels), 11.6), squeeze=False)
    offsets = [((-14, -16), 'right', 'top'), ((14, 12), 'left', 'bottom')]   # one direction per class
    for col, (label, encs_by_class) in enumerate(panels.items()):
        ax, axz = axes[0, col], axes[1, col]
        rng = np.random.default_rng(0)
        pts = [(e['mean'], TONES[name][0]) for name, encs in encs_by_class.items() for e in encs]
        xy = np.concatenate([p for p, _ in pts])
        colr = np.concatenate([[c] * len(p) for p, c in pts])
        o = rng.permutation(len(xy))
        alpha = float(np.clip(6000 / len(xy), 0.05, 0.3))   # fainter as the cloud gets denser
        ax.scatter(xy[o, 0], xy[o, 1], s=2, c=colr[o], alpha=alpha, linewidths=0, zorder=1)
        cent = {name: np.array([e['mean'].mean(0) for e in encs]) for name, encs in encs_by_class.items()}
        allc = np.concatenate(list(cent.values()))
        for a_, size in ((ax, 16), (axz, 22)):
            order = rng.permutation(len(allc))   # mixed order: neither class hides the other
            cc = np.concatenate([[TONES[n][0]] * len(c) for n, c in cent.items()])
            a_.scatter(allc[order, 0], allc[order, 1], s=size, c=cc[order], edgecolors=SURFACE, linewidths=0.4, zorder=3)
            for k, (name, c) in enumerate(cent.items()):
                m = c.mean(0)
                a_.scatter([m[0]], [m[1]], s=320, c=TONES[name][0], edgecolors=INK, linewidths=2, zorder=5)
                (dx, dy), ha, va = offsets[k % len(offsets)]
                a_.annotate('%s mean' % name, m, xytext=(dx, dy), textcoords='offset points', ha=ha, va=va,
                            fontsize=9.5, weight='bold', color=INK, zorder=6,
                            bbox=dict(boxstyle='round,pad=0.2', fc=SURFACE, ec='none', alpha=0.85))
        lo, hi = np.percentile(xy, 0.5, axis=0), np.percentile(xy, 99.5, axis=0)
        lo, hi = np.minimum(lo, allc.min(0)), np.maximum(hi, allc.max(0))
        pad = 0.05 * (hi - lo)
        ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0]); ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
        zlo, zhi = allc.min(0), allc.max(0)
        zc, zr = (zlo + zhi) / 2, (zhi - zlo).max() / 2 * 1.15
        axz.set_xlim(zc[0] - zr, zc[0] + zr); axz.set_ylim(zc[1] - zr, zc[1] + zr)
        ax.add_patch(plt.Rectangle((zc[0] - zr, zc[1] - zr), 2 * zr, 2 * zr, fill=False, ec=INK2, lw=0.8,
                                   ls=(0, (3, 2)), zorder=4))
        for a_ in (ax, axz):
            a_.set_aspect('equal', adjustable='box')
            a_.set_xlabel('channel 1 (posterior mean)'); a_.set_ylabel('channel 2')
        ax.set_title('%s: all latents (dashed box: zoom below)' % label, loc='left', fontsize=10, color=INK2)
        axz.set_title('%s: zoom on the mean latent of each shape' % label, loc='left', fontsize=10, color=INK2)
        handles = []
        for name, encs in encs_by_class.items():
            handles += [Line2D([], [], marker='o', ls='', markersize=4, markerfacecolor=TONES[name][0],
                               markeredgecolor='none', alpha=0.4, label='%s latents (%d shapes x %d)'
                               % (name, len(encs), len(encs[0]['mean']))),
                        Line2D([], [], marker='o', ls='', markersize=6, markerfacecolor=TONES[name][0],
                               markeredgecolor=SURFACE, label='mean latent of one %s' % name)]
        handles.append(Line2D([], [], marker='o', ls='', markersize=13, markerfacecolor='none', markeredgecolor=INK,
                              markeredgewidth=2, label='class mean'))
        ax.legend(handles=handles, loc='best', fontsize=7.5, facecolor=SURFACE, edgecolor=GRID, framealpha=0.9)
    fig.suptitle(title, x=0.01, ha='left', fontsize=11, weight='bold')
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.45 / fig.get_figheight()))   # room for the suptitle
    if path:
        fig.savefig(path, dpi=150)
    return fig


def plot_distances(panels, labels, title, path=None):
    """panels: {label: D}. Per model: the distance matrix ordered by class, and the distributions of
    the within-class and between-class distances over every pair."""
    import matplotlib.pyplot as plt
    style()
    labels = np.asarray(labels)
    order = np.concatenate([np.flatnonzero(labels == name) for name, _, _ in CLASSES])
    lab = labels[order]
    fig, axes = plt.subplots(len(panels), 2, figsize=(12, 5.0 * len(panels)), squeeze=False,
                             gridspec_kw={'width_ratios': [1, 1.4]})
    for (ax, ax2), (label, D) in zip(axes, panels.items()):
        Do = D[np.ix_(order, order)]
        im = ax.imshow(Do, cmap='Greys', vmin=0, vmax=np.percentile(Do, 99), interpolation='nearest')
        fig.colorbar(im, ax=ax, shrink=0.8, label='latent-set distance')
        edges = np.cumsum([(lab == name).sum() for name, _, _ in CLASSES])[:-1]
        mids = [np.flatnonzero(lab == name).mean() for name, _, _ in CLASSES]
        for e in edges:
            ax.axhline(e - 0.5, color=TONES[CLASSES[0][0]][0], lw=1.2); ax.axvline(e - 0.5, color=TONES[CLASSES[0][0]][0], lw=1.2)
        ax.set_xticks(mids); ax.set_yticks(mids)
        ax.set_xticklabels([n for n, _, _ in CLASSES]); ax.set_yticklabels([n for n, _, _ in CLASSES], rotation=90, va='center')
        ax.grid(False); ax.tick_params(length=0)
        ax.set_title('%s: every pair of shapes' % label, loc='left', fontsize=10, color=INK2)
        iu = np.triu_indices(len(labels), 1)
        a, b, d = labels[iu[0]], labels[iu[1]], D[iu]
        bins = np.linspace(0, np.percentile(d, 99.5), 60)
        for name, _, tones in CLASSES:
            v = d[(a == name) & (b == name)]
            ax2.hist(v, bins=bins, histtype='step', lw=1.8, color=tones[0], density=True,
                     label='within %ss: mean %.3f (%d pairs)' % (name, v.mean(), len(v)))
        v = d[a != b]
        ax2.hist(v, bins=bins, histtype='stepfilled', color=MUTED, alpha=0.35, density=True,
                 label='chair vs airplane: mean %.3f (%d pairs)' % (v.mean(), len(v)))
        ax2.axvline(v.mean(), color=INK, lw=1, ls=(0, (4, 3)))
        ax2.set_xlabel('latent-set distance (optimal 1-to-1 matching)'); ax2.set_ylabel('density')
        ax2.legend(fontsize=8, facecolor=SURFACE, edgecolor=GRID)
        ax2.set_title('%s: distances by pair type' % label, loc='left', fontsize=10, color=INK2)
    fig.suptitle(title, x=0.01, ha='left', fontsize=11, weight='bold')
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.45 / fig.get_figheight()))   # room for the suptitle
    if path:
        fig.savefig(path, dpi=150)
    return fig


# ---------- 1. one shape: does the latent layout follow the geometry? ----------

def geometry_correlation(enc):
    """Pearson and Spearman correlation between the pairwise distances of a shape's latents
    (in 2D) and of the surface points they come from (in 3D). 1: the latent layout is a
    distance-preserving map of the surface; 0: no relation."""
    from scipy.spatial.distance import pdist
    from scipy.stats import pearsonr, spearmanr
    dl, dg = pdist(enc['mean']), pdist(enc['fps'])
    return {'pearson': float(pearsonr(dl, dg)[0]), 'spearman': float(spearmanr(dl, dg)[0])}


# The three ways of colouring a shape: (coordinate index, name, low end, high end). ShapeNet is y-up,
# and the objects face -z (chair backs and airplane tails are at +z).
AXES = [(0, 'x', 'one side', 'other side'), (1, 'y', 'bottom', 'top'), (2, 'z', 'front', 'back')]


def plot_one_shape(encs, title, path=None, data=None, n_surface=8192, seed=0):
    """One block per shape, one column per coordinate (x, y, z): on top the shape's surface in 3D
    coloured by that coordinate, below its latents coloured by the same coordinate of their fps point,
    with one colour scale per column, so each latent panel reads against the surface above it.
    With data, the surface is drawn from n_surface points (the 2048 encoder inputs are too sparse to
    show a chair's shape); without it, from the encoder inputs."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    style()
    fig = plt.figure(figsize=(13, 6.6 * len(encs)), layout='constrained')
    blocks = np.atleast_1d(fig.subfigures(len(encs), 1, hspace=0.04))
    for sf, e in zip(blocks, encs):
        p = e['fps']
        surf = load_surface(data, SYNSET[e['class']], e['id'], n_surface, seed) if data else e['pc']
        c, lim = (surf.max(0) + surf.min(0)) / 2, (surf.max(0) - surf.min(0)).max() / 2
        gs = sf.add_gridspec(2, 3, height_ratios=(1.1, 1))
        for k, axis, lo, hi in AXES:
            norm = Normalize(surf[:, k].min(), surf[:, k].max())
            ax3 = sf.add_subplot(gs[0, k], projection='3d')
            # plotted as (x, -z, y): a rotation that puts y up. (x, z, y) would swap two axes and
            # draw the mirror image of the shape.
            ax3.scatter(surf[:, 0], -surf[:, 2], surf[:, 1], s=1.5, c=surf[:, k], cmap='viridis', norm=norm,
                        linewidths=0, depthshade=True)
            ax3.set_xlim(c[0] - lim, c[0] + lim); ax3.set_ylim(-c[2] - lim, -c[2] + lim)
            ax3.set_zlim(c[1] - lim, c[1] + lim)
            ax3.set_box_aspect((1, 1, 1)); ax3.view_init(20, 110); ax3.set_axis_off()   # seen from the front left
            ax3.set_title('%s: %s (dark) to %s (yellow)' % (axis, lo, hi), fontsize=9.5, color=INK)
            ax = sf.add_subplot(gs[1, k])
            sc = ax.scatter(e['mean'][:, 0], e['mean'][:, 1], s=12, c=p[:, k], cmap='viridis', norm=norm,
                            linewidths=0)
            ax.set_aspect('equal', adjustable='datalim')
            ax.set_xlabel('channel 1'); ax.set_ylabel('channel 2')
            ax.set_title('its %d latents, by %s of their fps point' % (len(p), axis), fontsize=8.5, color=INK2)
            sf.colorbar(sc, ax=[ax3, ax], shrink=0.6, label=axis)
        cor = geometry_correlation(e)
        sf.suptitle('%s %s: distance correlation r = %.2f' % (e['class'], e['id'][:10], cor['pearson']),
                    x=0.01, ha='left', fontsize=10, color=INK2)
    fig.suptitle(title, x=0.01, ha='left', fontsize=11, weight='bold')
    if path:
        fig.savefig(path, dpi=150)
    return fig


# ---------- 2. many shapes: classes and the prior ----------

def channel_stats(encs):
    m = np.concatenate([e['mean'] for e in encs])
    s = np.concatenate([e['std'] for e in encs])
    # KL(q || N(0, 1)) per latent and channel, averaged
    kl = 0.5 * (m ** 2 + s ** 2 - 1 - 2 * np.log(s))
    return {'mean_of_means': m.mean(0).tolist(), 'std_of_means': m.std(0).tolist(),
            'mean_posterior_std': s.mean(0).tolist(), 'kl_per_channel': kl.mean(0).tolist(),
            'share_outside_3sigma': float((np.abs(m) > 3).mean())}


def plot_many(encs_by_class, title, path=None):
    """Left: all latents of all shapes, one colour per class, with the 1, 2, 3 sigma circles of
    the prior. Middle and right: the density of each class alone, on the same axes."""
    import matplotlib.pyplot as plt
    style()
    allm = np.concatenate([e['mean'] for encs in encs_by_class.values() for e in encs])
    lo, hi = np.percentile(allm, 0.5, axis=0), np.percentile(allm, 99.5, axis=0)
    lo, hi = np.minimum(lo, -3.2), np.maximum(hi, 3.2)
    fig, axes = plt.subplots(1, 1 + len(encs_by_class), figsize=(5.2 * (1 + len(encs_by_class)), 5.2))
    t = np.linspace(0, 2 * np.pi, 200)
    ax = axes[0]
    rng = np.random.default_rng(0)
    pts = [(e['mean'], TONES[name][0]) for name, encs in encs_by_class.items() for e in encs]
    xy = np.concatenate([p for p, _ in pts])
    col = np.concatenate([[c] * len(p) for p, c in pts])
    o = rng.permutation(len(xy))
    ax.scatter(xy[o, 0], xy[o, 1], s=2, c=col[o], alpha=0.35, linewidths=0)
    for name, encs in encs_by_class.items():
        ax.scatter([], [], s=20, c=TONES[name][0], label='%s (%d shapes)' % (name, len(encs)))
    for ax_ in axes:
        for r in (1, 2, 3):
            ax_.plot(r * np.cos(t), r * np.sin(t), color=INK, lw=0.8, ls=(0, (4, 3)), alpha=0.7)
        ax_.set_xlim(lo[0], hi[0]); ax_.set_ylim(lo[1], hi[1]); ax_.set_aspect('equal')
        ax_.set_xlabel('channel 1 (posterior mean)'); ax_.set_ylabel('channel 2')
    ax.plot([], [], color=INK, lw=0.8, ls=(0, (4, 3)), label='N(0, 1) prior: 1, 2, 3 σ')
    ax.legend(loc='upper right', fontsize=8, facecolor=SURFACE, edgecolor=GRID)
    ax.set_title('all latents', loc='left', fontsize=9.5, color=INK2)
    for ax_, (name, encs) in zip(axes[1:], encs_by_class.items()):
        m = np.concatenate([e['mean'] for e in encs])
        ax_.hexbin(m[:, 0], m[:, 1], gridsize=60, extent=(lo[0], hi[0], lo[1], hi[1]), cmap='Greys', mincnt=1,
                   bins='log', linewidths=0)
        st = channel_stats(encs)
        ax_.set_title('%s: mean (%.2f, %.2f), spread (%.2f, %.2f)' % (name, *st['mean_of_means'], *st['std_of_means']),
                      loc='left', fontsize=9.5, color=INK2)
    fig.suptitle(title, x=0.01, ha='left', fontsize=11, weight='bold')
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.45 / fig.get_figheight()))   # room for the suptitle
    if path:
        fig.savefig(path, dpi=150)
    return fig


# ---------- 3. posterior noise per channel ----------

def plot_posterior_std(encs_by_class, title, path=None):
    """Histogram of the encoder's predicted std per channel and class. Near 1 = the channel
    is mostly prior noise and carries little information; near 0 = precise."""
    import matplotlib.pyplot as plt
    style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    allstd = np.concatenate([e['std'] for encs in encs_by_class.values() for e in encs])
    bins = np.linspace(0, max(1.05, float(np.percentile(allstd, 99.5)) * 1.05), 60)   # the last 0.5% falls outside
    for c, ax in enumerate(axes):
        for name, encs in encs_by_class.items():
            s = np.concatenate([e['std'][:, c] for e in encs])
            ax.hist(s, bins=bins, histtype='step', lw=1.6, color=TONES[name][0],
                    label='%s: median %.3f' % (name, np.median(s)), density=True)
        ax.axvline(1, color=INK, lw=0.8, ls=(0, (4, 3)))
        ax.text(1, ax.get_ylim()[1] * 0.95, ' prior std', color=INK2, fontsize=8, va='top')
        ax.set_xlabel('posterior std, channel %d' % (c + 1))
        ax.legend(fontsize=8, facecolor=SURFACE, edgecolor=GRID)
    axes[0].set_ylabel('density')
    fig.suptitle(title, x=0.01, ha='left', fontsize=11, weight='bold')
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.45 / fig.get_figheight()))   # room for the suptitle
    if path:
        fig.savefig(path, dpi=150)
    return fig


# ---------- 4. interpolation ----------

def match(a, b):
    """Reorder b so that b[i] is a[i]'s partner under the optimal one-to-one matching.
    The latents are an unordered set (their order comes from fps with a random start), so
    interpolating latent i of one shape with latent i of the other would mix unrelated latents."""
    from scipy.optimize import linear_sum_assignment
    r, c = linear_sum_assignment(np.linalg.norm(a[:, None] - b[None], axis=-1))
    out = np.empty_like(b)
    out[r] = b[c]
    return out


@torch.no_grad()
def interpolate(model, a, b, alphas, res, device, matched=True):
    """Meshes decoded from (1 - alpha) * a + alpha * b, with b matched to a first."""
    b = match(a, b) if matched else b
    grid = make_grid(res, device)
    meshes = []
    for al in alphas:
        z = torch.from_numpy(((1 - al) * a + al * b).astype(np.float32))[None].to(device)
        meshes.append(grid_to_mesh(decode_chunked(model, z, grid)[0], res))
    return meshes


@torch.no_grad()
def interpolation_explorer(model, a, b, device, steps=21, res=64, matched=True, title=None):
    """Interactive Plotly figure: a slider (and a play button) over alpha from shape a to shape b.

    Left, the latent space: a's and b's latents (faint), a grey line from every latent of a to
    its partner in b under the optimal matching (the mapping), the current set
    (1 - alpha) * a + alpha * b sliding along those lines, and its mean. Right: the mesh decoded
    from the current set, which can be rotated. a and b are encodings from encode_ids."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from matplotlib.colors import to_hex, to_rgb

    za, zb = a['mean'], b['mean']
    zb = match(za, zb) if matched else zb   # zb[i] is now za[i]'s partner
    if a['class'] == b['class']:
        ca, cb = TONES[a['class']]
    else:
        ca, cb = TONES[a['class']][0], TONES[b['class']][0]
    ca, cb = np.array(to_rgb(ca)), np.array(to_rgb(cb))
    alphas = np.linspace(0, 1, steps)
    grid = make_grid(res, device)
    sets, meshes = [], []
    for al in alphas:
        z = ((1 - al) * za + al * zb).astype(np.float32)
        sets.append(z)
        meshes.append(grid_to_mesh(decode_chunked(model, torch.from_numpy(z)[None].to(device), grid)[0], res))

    def colour(al):
        return to_hex((1 - al) * ca + al * cb)

    def mesh_trace(m, al):
        if m is None:   # no surface at this alpha
            v, f = np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32)
        else:
            v, f = m.vertices.astype(np.float32), m.faces.astype(np.int32)
        # ShapeNet is y-up: plot (x, z, y) so that up is up
        return go.Mesh3d(x=v[:, 0], y=v[:, 2], z=v[:, 1], i=f[:, 0], j=f[:, 1], k=f[:, 2], color=colour(al),
                         flatshading=False, hoverinfo='skip', name='decoded mesh',
                         lighting=dict(ambient=0.45, diffuse=0.75, specular=0.15, roughness=0.7),
                         lightposition=dict(x=2, y=-1, z=3))

    def current_traces(k):
        z, al = sets[k], alphas[k]
        c = z.mean(0)
        return [go.Scatter(x=z[:, 0], y=z[:, 1], mode='markers', name='current latents',
                           marker=dict(size=6, color=colour(al), line=dict(width=0.6, color='white')),
                           hovertemplate='latent %{pointNumber}<br>(%{x:.2f}, %{y:.2f})<extra></extra>'),
                go.Scatter(x=[c[0]], y=[c[1]], mode='markers', name='their mean',
                           marker=dict(size=16, color=colour(al), symbol='circle', line=dict(width=2.5, color=INK)),
                           hovertemplate='mean (%{x:.2f}, %{y:.2f})<extra></extra>'),
                mesh_trace(meshes[k], al)]

    fig = make_subplots(rows=1, cols=2, column_widths=[0.46, 0.54], horizontal_spacing=0.06,
                        specs=[[{'type': 'xy'}, {'type': 'scene'}]],
                        subplot_titles=('latent space: each latent of A moves to its partner in B'
                                        if matched else 'latent space: latent i of A moves to latent i of B',
                                        'decoded shape'))
    seg = np.full((3 * len(za), 2), np.nan)   # one line per pair, separated by NaN
    seg[0::3], seg[1::3] = za, zb
    fig.add_trace(go.Scatter(x=seg[:, 0], y=seg[:, 1], mode='lines', name='mapping A → B', hoverinfo='skip',
                             line=dict(color='rgba(120,120,110,0.28)', width=1)), 1, 1)
    for z, c, lab in ((za, ca, 'A: %s %s' % (a['class'], a['id'][:8])), (zb, cb, 'B: %s %s' % (b['class'], b['id'][:8]))):
        fig.add_trace(go.Scatter(x=z[:, 0], y=z[:, 1], mode='markers', name=lab, hoverinfo='skip',
                                 marker=dict(size=5, color=to_hex(c), opacity=0.3)), 1, 1)
    cpath = np.array([s.mean(0) for s in sets])
    fig.add_trace(go.Scatter(x=cpath[:, 0], y=cpath[:, 1], mode='lines', name='path of the mean', hoverinfo='skip',
                             line=dict(color=INK, width=1.5, dash='dot')), 1, 1)
    first = current_traces(0)
    fig.add_trace(first[0], 1, 1); fig.add_trace(first[1], 1, 1); fig.add_trace(first[2], 1, 2)
    animated = [len(fig.data) - 3, len(fig.data) - 2, len(fig.data) - 1]

    fig.frames = [go.Frame(name='%.2f' % al, data=current_traces(k), traces=animated) for k, al in enumerate(alphas)]

    allz = np.concatenate([za, zb])
    lo, hi = allz.min(0), allz.max(0)
    pad = 0.06 * (hi - lo)
    fig.update_xaxes(range=[lo[0] - pad[0], hi[0] + pad[0]], title='channel 1', row=1, col=1)
    fig.update_yaxes(range=[lo[1] - pad[1], hi[1] + pad[1]], title='channel 2', scaleanchor='x', scaleratio=1,
                     row=1, col=1)
    verts = [m.vertices for m in meshes if m is not None] or [np.array([[-1.0] * 3, [1.0] * 3])]
    v = np.concatenate(verts)
    c, r = (v.max(0) + v.min(0)) / 2, (v.max(0) - v.min(0)).max() / 2 * 1.05   # one box for every alpha
    box = dict(visible=False, showbackground=False)
    fig.update_scenes(xaxis=dict(range=[c[0] - r, c[0] + r], **box), yaxis=dict(range=[c[2] - r, c[2] + r], **box),
                      zaxis=dict(range=[c[1] - r, c[1] + r], **box), aspectmode='cube',
                      camera=dict(eye=dict(x=1.5, y=-1.5, z=0.9)), uirevision='keep')

    slider_steps = [dict(method='animate', label='%.2f' % al,
                         args=[['%.2f' % al], dict(mode='immediate', frame=dict(duration=0, redraw=True),
                                                   transition=dict(duration=0))]) for al in alphas]
    play = dict(frame=dict(duration=120, redraw=True), transition=dict(duration=0), fromcurrent=True, mode='immediate')
    fig.update_layout(
        title=dict(text=title or 'From %s %s (α = 0) to %s %s (α = 1)%s' % (
            a['class'], a['id'][:8], b['class'], b['id'][:8], '' if matched else ', without matching'), x=0.01),
        height=620, margin=dict(l=40, r=20, t=80, b=40), paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        legend=dict(orientation='h', x=0, y=-0.18), font=dict(color=INK, size=12),
        sliders=[dict(active=0, steps=slider_steps, x=0.08, len=0.9, y=-0.02, yanchor='top',
                      currentvalue=dict(prefix='α = ', font=dict(size=14)), pad=dict(t=30))],
        updatemenus=[dict(type='buttons', direction='left', x=0.0, y=-0.02, yanchor='top', pad=dict(t=30),
                          buttons=[dict(label='▶', method='animate', args=[None, play]),
                                   dict(label='❚❚', method='animate',
                                        args=[[None], dict(mode='immediate', frame=dict(duration=0, redraw=False))])])])
    fig.update_xaxes(gridcolor=GRID, zeroline=False, row=1, col=1)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, row=1, col=1)
    return fig


def plot_interpolations(rows, alphas, title, path=None):
    """rows: list of (label, meshes, colour_start, colour_end). One row per pair of shapes."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    style()
    fig = plt.figure(figsize=(2.6 * len(alphas), 2.7 * len(rows) + 0.5))
    for r, (label, meshes, c0, c1) in enumerate(rows):
        v = np.concatenate([m.vertices for m in meshes if m is not None] or [np.array([[-1.0] * 3, [1.0] * 3])])
        c, lim = (v.max(0) + v.min(0)) / 2, (v.max(0) - v.min(0)).max() / 2 * 1.05   # one box per row
        for k, (al, m) in enumerate(zip(alphas, meshes)):
            ax = fig.add_subplot(len(rows), len(alphas), r * len(alphas) + k + 1, projection='3d')
            ax.set_xlim(c[0] - lim, c[0] + lim); ax.set_ylim(c[2] - lim, c[2] + lim); ax.set_zlim(c[1] - lim, c[1] + lim)
            ax.set_box_aspect((1, 1, 1), zoom=1.3); ax.view_init(20, -60); ax.set_axis_off()
            if m is None:
                ax.text2D(0.5, 0.5, 'empty', transform=ax.transAxes, ha='center', color=MUTED)
            else:
                rgb = (1 - al) * np.array(to_rgb(c0)) + al * np.array(to_rgb(c1))
                ax.add_collection3d(Poly3DCollection(m.vertices[:, [0, 2, 1]][m.faces], facecolors=shade(m, rgb),
                                                     edgecolors='none'))
            ax.set_title(('%s\n' % label if k == 0 else '\n') + 'α = %.2f' % al, fontsize=8.5, color=INK2,
                         loc='left' if k == 0 else 'center')
    fig.suptitle(title, x=0.01, ha='left', fontsize=11, weight='bold')
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.45 / fig.get_figheight()))   # room for the suptitle
    if path:
        fig.savefig(path, dpi=130)
    return fig
