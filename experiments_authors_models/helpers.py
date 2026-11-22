"""Helper functions for experiments.ipynb: loading models, meshes, decoding, test shapes, drawing."""
import sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))  # root of the fork: models_ae.py, models_class_cond.py
import numpy as np, torch, trimesh, mcubes
import fps_compat
fps_compat.install()       # torch_cluster.fps that also works on MPS (before importing the authors' code!)
import models_ae
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def get_device(name=None):
    """Picks a device: the given name, else cuda, else mps, else cpu."""
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync(dev):
    """Waits for asynchronous GPU work to finish (needed for fair timing)."""
    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()


def load_ae(name, pth, dev, N=2048):
    """Builds the authors' autoencoder by name, loads weights from .pth and moves it to the device."""
    model = getattr(models_ae, name)(N=N)
    ckpt = torch.load(pth, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"], strict=True)
    return model.eval().to(dev)


def normalize_mesh(mesh, half_extent=1.0):
    """Bounding box centre at 0, largest half-extent = half_extent."""
    mesh = mesh.copy()
    lo, hi = mesh.bounds
    mesh.apply_translation(-(lo + hi) / 2)
    mesh.apply_scale(half_extent / (np.abs(mesh.bounds).max()))
    return mesh


def sample_surface(mesh, n=2048, seed=0):
    """Samples n points uniformly from the mesh surface, returns a (1, n, 3) tensor."""
    pts, _ = trimesh.sample.sample_surface(mesh, n, seed=seed)
    return torch.from_numpy(pts.astype(np.float32))[None]


def make_grid(density):
    """Regular grid of (density+1)^3 nodes in the cube [-1,1]^3 as a list of points (1, N, 3)."""
    lin = np.linspace(-1, 1, density + 1)
    xv, yv, zv = np.meshgrid(lin, lin, lin)
    return torch.from_numpy(np.stack([xv, yv, zv]).astype(np.float32)).view(3, -1).T[None]


@torch.no_grad()
def encode(model, pc):
    """Encodes a point cloud into a latent set (for the KL version, takes the latent z itself)."""
    out = model.encode(pc)
    return out[1] if isinstance(out, tuple) else out   # the KL version returns (kl, z)


@torch.no_grad()
def decode_chunked(model, z, queries, chunk=32768):
    """Decoder with query points split into chunks (latents are processed once)."""
    x = model.proj(z) if hasattr(model, "proj") else z
    for sa, ff in model.layers:
        x = sa(x) + x
        x = ff(x) + x
    outs = []
    for i in range(0, queries.shape[1], chunk):
        q = model.point_embed(queries[:, i:i + chunk])
        h = model.decoder_cross_attn(q, context=x)
        outs.append(model.to_outputs(h).squeeze(-1))
    return torch.cat(outs, 1)


def volume_to_mesh(logits, density):
    """Turns grid logits into a mesh with marching cubes (level 0) in [-1,1] coordinates."""
    vol = logits.view(density + 1, density + 1, density + 1).permute(1, 0, 2).float().cpu().numpy()
    verts, faces = mcubes.marching_cubes(vol, 0)
    verts = verts * (2.0 / density) - 1.0
    return trimesh.Trimesh(verts, faces)


# ---------- real ShapeNet shapes (sample downloaded from Kaggle) ----------


def load_shapenet_sample(root="sample40", category="02691156", limit=None):
    """Reads a ShapeNet sample: surface cloud (about 30k points) multiplied by the shape scale."""
    root = Path(root)
    if not root.is_absolute():
        root = HERE / root
    surf = root / "ShapeNetV2_watertight" / category / "4_pointcloud"
    out = []
    for f in sorted(surf.glob("*.npz")):
        scale = np.load(root / "ShapeNetV2_point" / category / (f.stem + ".npy")).item()
        pts = np.load(f)["points"].astype(np.float32) * scale
        out.append(dict(id=f.stem, points=pts))
    return out[:limit] if limit else out


def cloud_to_input(points, n=2048, seed=0):
    """n random points of the cloud as encoder input: a (1, n, 3) tensor."""
    idx = np.random.default_rng(seed).choice(len(points), n, replace=False)
    return torch.from_numpy(points[idx])[None]


def cloud_to_mesh_distance(points, mesh, n=20000, seed=0):
    """Chamfer distance between a reference point cloud and a reconstructed mesh (sum of two mean distances)."""
    from scipy.spatial import cKDTree
    b, _ = trimesh.sample.sample_surface(mesh, n, seed=seed)
    a = points[np.random.default_rng(seed).choice(len(points), min(n, len(points)), replace=False)]
    return float(cKDTree(b).query(a)[0].mean() + cKDTree(a).query(b)[0].mean())


# ---------- test shapes ----------


def box(ext, pos):
    """Box with size ext and centre pos."""
    b = trimesh.creation.box(extents=ext)
    b.apply_translation(pos)
    return b


def simple_chair():
    """Chair made of boxes: seat, back and four legs."""
    parts = [box([1, .1, 1], [0, 0, 0]),                      # seat
             box([1, 1, .1], [0, .55, -.45])]                 # back
    for sx in (-.45, .45):
        for sz in (-.45, .45):
            parts.append(box([.1, .6, .1], [sx, -.35, sz]))   # legs
    return trimesh.util.concatenate(parts)


def shapes():
    """Dictionary of test shapes: box chair, torus, capsule, icosphere."""
    return {
        "chair_boxes": simple_chair(),
        "torus": trimesh.creation.torus(1.0, 0.35, major_sections=48, minor_sections=24),
        "capsule": trimesh.creation.capsule(height=1.5, radius=0.5),
        "icosphere": trimesh.creation.icosphere(3, 1.0),
    }


# ---------- drawing ----------


def draw(ax, mesh, title="", elev=20, azim=35):
    """Draws a mesh on 3D axes with simple shading by face normals."""
    v, f = mesh.vertices, mesh.faces
    tri = v[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9)
    light = np.array([0.4, 0.5, 0.8]); light /= np.linalg.norm(light)
    shade = 0.35 + 0.65 * np.abs(n @ light)
    col = np.stack([shade * 0.45, shade * 0.65, shade * 0.95, np.ones_like(shade)], 1)
    pc = Poly3DCollection(tri, facecolors=col, edgecolors="none")
    ax.add_collection3d(pc)
    ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(-1, 1)
    ax.set_box_aspect((1, 1, 1)); ax.view_init(elev, azim, vertical_axis="y"); ax.axis("off")  # in ShapeNet "up" is the y axis
    ax.set_title(title, fontsize=9)


def grid_figure(rows, path, cols_titles):
    """rows: [(name, [mesh, mesh, ...])]"""
    nr, nc = len(rows), len(rows[0][1])
    fig = plt.figure(figsize=(3 * nc, 3 * nr))
    for i, (name, meshes) in enumerate(rows):
        for j, m in enumerate(meshes):
            ax = fig.add_subplot(nr, nc, i * nc + j + 1, projection="3d")
            draw(ax, m, f"{name}: {cols_titles[j]}" if j == 0 else cols_titles[j])
    plt.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


# ---------- metrics and statistics ----------


def chamfer(mesh_a, mesh_b, n=20000, seed=0):
    """Chamfer distance between two meshes: sum of two mean distances (as in the authors' eval.py)."""
    from scipy.spatial import cKDTree
    a, _ = trimesh.sample.sample_surface(mesh_a, n, seed=seed)
    b, _ = trimesh.sample.sample_surface(mesh_b, n, seed=seed + 1)
    return float(cKDTree(b).query(a)[0].mean() + cKDTree(a).query(b)[0].mean())


@torch.no_grad()
def posterior_stats(model, pc):
    """For the KL autoencoder: returns (mu, sigma, z) for one cloud (each tensor 512 x C0)."""
    cap = {}
    h1 = model.mean_fc.register_forward_hook(lambda m, i, o: cap.__setitem__("mu", o))
    h2 = model.logvar_fc.register_forward_hook(lambda m, i, o: cap.__setitem__("lv", o))
    _, z = model.encode(pc)
    h1.remove(); h2.remove()
    mu, sigma = cap["mu"][0], torch.exp(0.5 * cap["lv"][0].clamp(-30, 20))
    return mu.cpu(), sigma.cpu(), z[0].cpu()


# ---------- generation (stage 2: class-conditional diffusion) ----------

# category numbers in the order of ShapeNet synsets (as category_ids in the authors' code; standard names)
CATEGORIES = ["airplane", "ashcan", "bag", "basket", "bathtub", "bed", "bench", "birdhouse", "bookshelf", "bottle",
              "bowl", "bus", "cabinet", "camera", "can", "cap", "car", "cellphone", "chair", "clock", "keyboard",
              "dishwasher", "display", "earphone", "faucet", "file", "guitar", "helmet", "jar", "knife", "lamp",
              "laptop", "loudspeaker", "mailbox", "microphone", "microwave", "motorbike", "mug", "piano", "pillow",
              "pistol", "pot", "printer", "remote", "rifle", "rocket", "skateboard", "sofa", "stove", "table",
              "telephone", "tower", "train", "vessel", "washer"]


def load_dm(name="kl_d512_m512_l8_d24_edm", pth="weights/class_cond_kl_d512_m512_l8_d24_edm.pth"):
    """The authors' class-conditional diffusion model. Stays on the CPU: their sampler uses float64, which MPS does not support."""
    import models_class_cond
    dm = getattr(models_class_cond, name)()
    ckpt = torch.load(pth, map_location="cpu", weights_only=False)
    dm.load_state_dict(ckpt["model"], strict=True)
    return dm.eval()


@torch.no_grad()
def sample_codes(dm, category, seeds):
    """Noise -> 18 Heun steps (35 denoiser calls) -> codes z (len(seeds) x 512 x 8). Runs on the CPU."""
    cat = CATEGORIES.index(category) if isinstance(category, str) else int(category)
    cond = torch.full((len(seeds),), cat, dtype=torch.long)
    return dm.sample(cond=cond, batch_seeds=torch.as_tensor(seeds)).float()


@torch.no_grad()
def sample_with_steps(dm, category, seed=0):
    import models_class_cond

    class Recorder:
        def __init__(self, net):
            self.net = net
            self.sigma_min = net.sigma_min
            self.sigma_max = net.sigma_max
            self.calls = []

        def round_sigma(self, sigma):
            return self.net.round_sigma(sigma)

        def __call__(self, x, sigma, labels):
            out = self.net(x, sigma, labels)
            self.calls.append((float(sigma), out.detach().clone()))
            return out

    cat = CATEGORIES.index(category) if isinstance(category, str) else int(category)
    recorder = Recorder(dm)
    cpu = torch.device("cpu")
    gen = models_class_cond.StackedRandomGenerator(cpu, [seed])
    noise = gen.randn([1, dm.n_latents, dm.channels], device=cpu)
    final = models_class_cond.edm_sampler(recorder, noise, torch.tensor([cat]), randn_like=gen.randn_like)
    return final.float(), recorder.calls

# ---------- studying the latents and the diffusion ----------


@torch.no_grad()
def encode_with_positions(model, pc, seed=0):
    """Encoder that also returns the points FPS picked as queries: dict mu, sigma, z, pos (512 each)."""
    torch.manual_seed(seed)
    B, N, D = pc.shape
    flat = pc.reshape(B * N, D)
    batch = torch.repeat_interleave(torch.arange(B, device=pc.device), N)
    idx = models_ae.fps(flat, batch, ratio=model.num_latents / model.num_inputs)
    pos = flat[idx].view(B, -1, 3)
    q = model.point_embed(pos)
    attn, ff = model.cross_attend_blocks
    x = attn(q, context=model.point_embed(pc), mask=None) + q
    x = ff(x) + x
    mu, logvar = model.mean_fc(x), model.logvar_fc(x)
    sigma = torch.exp(0.5 * logvar.clamp(-30, 20))
    return dict(mu=mu, sigma=sigma, z=mu + sigma * torch.randn_like(mu), pos=pos)


@torch.no_grad()
def decoder_attention(model, z, queries):
    """Decoder cross-attention weights: for each query point a distribution over latents, shape (1, Q, 512)."""
    x = model.proj(z)
    for sa, ff in model.layers:
        x = sa(x) + x
        x = ff(x) + x
    layer = model.decoder_cross_attn
    att = layer.fn
    q = att.to_q(layer.norm(model.point_embed(queries)))
    k, _ = att.to_kv(layer.norm_context(x)).chunk(2, dim=-1)
    return (torch.einsum("bid,bjd->bij", q, k) * att.scale).softmax(-1)


def mesh_from_code(model, code, density=64):
    """Decodes a code into a mesh; returns None if the field never changes sign."""
    logits = decode_chunked(model, code, make_grid(density).to(code.device))
    if not (logits.min() < 0 < logits.max()):
        return None
    return volume_to_mesh(logits, density)


def show_row(meshes, titles, size=3, cols=None):
    """Draws meshes in one or more rows; None is shown as an empty cell."""
    cols = cols or len(meshes)
    rows = -(-len(meshes) // cols)
    fig = plt.figure(figsize=(size * cols, size * rows))
    for i, (mesh, title) in enumerate(zip(meshes, titles)):
        ax = fig.add_subplot(rows, cols, i + 1, projection="3d")
        if mesh is None:
            ax.axis("off")
            ax.set_title(title + ": empty", fontsize=9)
        else:
            draw(ax, mesh, title)
    plt.tight_layout()
    plt.show()


def make_noise(dm, seed):
    """Initial diffusion noise for a given seed (1 x n_latents x channels), as in the authors' code."""
    import models_class_cond
    gen = models_class_cond.StackedRandomGenerator(torch.device("cpu"), [seed])
    return gen.randn([1, dm.n_latents, dm.channels], device=torch.device("cpu"))


def category_embedding(dm, category):
    """Category vector (1 x 1 x 512) from the denoiser's embedding table."""
    cat = CATEGORIES.index(category) if isinstance(category, str) else int(category)
    return dm.category_emb(torch.tensor([cat])).unsqueeze(1).detach()


@torch.no_grad()
def sample_from_noise(dm, noise, cond, num_steps=18, euler=False):
    """Heun sampler (as in the authors' code) or Euler sampler from a given noise; cond: category number or a ready vector."""
    import models_class_cond
    if torch.is_tensor(cond) and cond.dtype == torch.long:
        pass
    elif not torch.is_tensor(cond):
        cond = torch.tensor([CATEGORIES.index(cond) if isinstance(cond, str) else int(cond)])
    if not euler:
        return models_class_cond.edm_sampler(dm, noise, cond, num_steps=num_steps).float()
    sigma_min, sigma_max, rho = 0.002, 80.0, 7
    steps = torch.arange(num_steps, dtype=torch.float64)
    t = (sigma_max ** (1 / rho) + steps / (num_steps - 1) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    t = torch.cat([t, torch.zeros(1, dtype=torch.float64)])
    x = noise.to(torch.float64) * t[0]
    for i in range(num_steps):
        denoised = dm(x, t[i], cond).to(torch.float64)
        x = x + (t[i + 1] - t[i]) * (x - denoised) / t[i]
    return x.float()


def slerp(a, b, alpha):
    """Spherical interpolation of two noises of the same shape (keeps the norm, as for Gaussian noise)."""
    af, bf = a.flatten(), b.flatten()
    omega = torch.acos((af / af.norm() * bf / bf.norm()).sum().clamp(-1, 1))
    return (torch.sin((1 - alpha) * omega) * a + torch.sin(alpha * omega) * b) / torch.sin(omega)


@torch.no_grad()
def denoiser_error(dm, y, label, sigma, seed=0):
    """Mean squared error of the denoiser on codes y (B x M x C) at noise level sigma (category label)."""
    torch.manual_seed(seed)
    y = y.cpu()
    n = torch.randn_like(y) * sigma
    out = dm(y + n, torch.full((y.shape[0],), float(sigma)), torch.full((y.shape[0],), int(label), dtype=torch.long))
    return float(((out.float() - y) ** 2).mean())
