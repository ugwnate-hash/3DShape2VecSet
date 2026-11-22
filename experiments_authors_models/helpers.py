"""Вспомогательные функции для experiments.ipynb: загрузка модели, меши, декодирование, тестовые формы, рисование."""
import sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))  # корень форка: models_ae.py, models_class_cond.py
import numpy as np, torch, trimesh, mcubes
import fps_compat
fps_compat.install()       # torch_cluster.fps, работающая и на MPS (до импорта кода авторов!)
import models_ae
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def get_device(name=None):
    """Выбирает устройство: заданное имя, иначе cuda, иначе mps, иначе cpu."""
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync(dev):
    """Ждёт окончания асинхронных вычислений на GPU (нужно для честного замера времени)."""
    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()


def load_ae(name, pth, dev, N=2048):
    """Создаёт автоэнкодер авторов по имени, загружает веса из .pth и переносит на устройство."""
    model = getattr(models_ae, name)(N=N)
    ckpt = torch.load(pth, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"], strict=True)
    return model.eval().to(dev)


def normalize_mesh(mesh, half_extent=1.0):
    """Центр bbox в 0, максимальная полуось = half_extent."""
    mesh = mesh.copy()
    lo, hi = mesh.bounds
    mesh.apply_translation(-(lo + hi) / 2)
    mesh.apply_scale(half_extent / (np.abs(mesh.bounds).max()))
    return mesh


def sample_surface(mesh, n=2048, seed=0):
    """Равномерно сэмплирует n точек с поверхности меша, возвращает тензор (1, n, 3)."""
    pts, _ = trimesh.sample.sample_surface(mesh, n, seed=seed)
    return torch.from_numpy(pts.astype(np.float32))[None]


def make_grid(density):
    """Строит регулярную сетку (density+1)^3 узлов в кубе [-1,1]^3 как список точек (1, N, 3)."""
    lin = np.linspace(-1, 1, density + 1)
    xv, yv, zv = np.meshgrid(lin, lin, lin)
    return torch.from_numpy(np.stack([xv, yv, zv]).astype(np.float32)).view(3, -1).T[None]


@torch.no_grad()
def encode(model, pc):
    """Кодирует облако точек в латентное множество (у KL-версии берёт сам латент z)."""
    out = model.encode(pc)
    return out[1] if isinstance(out, tuple) else out   # KL-версия возвращает (kl, z)


@torch.no_grad()
def decode_chunked(model, z, queries, chunk=32768):
    """Декодер с разбиением точек-запросов на куски (латенты обрабатываются один раз)."""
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
    """Превращает логиты на сетке в меш через marching cubes (уровень 0) в координатах [-1,1]."""
    vol = logits.view(density + 1, density + 1, density + 1).permute(1, 0, 2).float().cpu().numpy()
    verts, faces = mcubes.marching_cubes(vol, 0)
    verts = verts * (2.0 / density) - 1.0
    return trimesh.Trimesh(verts, faces)


# ---------- реальные формы ShapeNet (выборка, скачанная с Kaggle) ----------


def load_shapenet_sample(root="sample40", category="02691156", limit=None):
    """Читает выборку форм ShapeNet: облако поверхности (около 30 тыс. точек), умноженное на масштаб формы."""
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
    """Случайные n точек облака как вход энкодера: тензор (1, n, 3) на выбранном устройстве."""
    idx = np.random.default_rng(seed).choice(len(points), n, replace=False)
    return torch.from_numpy(points[idx])[None]


def cloud_to_mesh_distance(points, mesh, n=20000, seed=0):
    """Расстояние Чамфера между эталонным облаком точек и мешем реконструкции (сумма двух средних расстояний)."""
    from scipy.spatial import cKDTree
    b, _ = trimesh.sample.sample_surface(mesh, n, seed=seed)
    a = points[np.random.default_rng(seed).choice(len(points), min(n, len(points)), replace=False)]
    return float(cKDTree(b).query(a)[0].mean() + cKDTree(a).query(b)[0].mean())


# ---------- тестовые формы ----------


def box(ext, pos):
    """Параллелепипед с размерами ext и центром в pos."""
    b = trimesh.creation.box(extents=ext)
    b.apply_translation(pos)
    return b


def simple_chair():
    """Стул из параллелепипедов: сиденье, спинка и четыре ножки."""
    parts = [box([1, .1, 1], [0, 0, 0]),                      # сиденье
             box([1, 1, .1], [0, .55, -.45])]                 # спинка
    for sx in (-.45, .45):
        for sz in (-.45, .45):
            parts.append(box([.1, .6, .1], [sx, -.35, sz]))   # ножки
    return trimesh.util.concatenate(parts)


def shapes():
    """Словарь тестовых форм: стул из боксов, тор, капсула, икосфера."""
    return {
        "chair_boxes": simple_chair(),
        "torus": trimesh.creation.torus(1.0, 0.35, major_sections=48, minor_sections=24),
        "capsule": trimesh.creation.capsule(height=1.5, radius=0.5),
        "icosphere": trimesh.creation.icosphere(3, 1.0),
    }


# ---------- рисование ----------


def draw(ax, mesh, title="", elev=20, azim=35):
    """Рисует меш на 3D-осях с простой подсветкой по нормалям граней."""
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
    ax.set_box_aspect((1, 1, 1)); ax.view_init(elev, azim, vertical_axis="y"); ax.axis("off")  # в ShapeNet «вверх» = ось y
    ax.set_title(title, fontsize=9)


def grid_figure(rows, path, cols_titles):
    """rows: [(имя, [mesh, mesh, ...])]"""
    nr, nc = len(rows), len(rows[0][1])
    fig = plt.figure(figsize=(3 * nc, 3 * nr))
    for i, (name, meshes) in enumerate(rows):
        for j, m in enumerate(meshes):
            ax = fig.add_subplot(nr, nc, i * nc + j + 1, projection="3d")
            draw(ax, m, f"{name}: {cols_titles[j]}" if j == 0 else cols_titles[j])
    plt.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


# ---------- метрики и статистика ----------


def chamfer(mesh_a, mesh_b, n=20000, seed=0):
    """Расстояние Чамфера между двумя мешами: сумма двух средних расстояний (как в eval.py авторов)."""
    from scipy.spatial import cKDTree
    a, _ = trimesh.sample.sample_surface(mesh_a, n, seed=seed)
    b, _ = trimesh.sample.sample_surface(mesh_b, n, seed=seed + 1)
    return float(cKDTree(b).query(a)[0].mean() + cKDTree(a).query(b)[0].mean())


@torch.no_grad()
def posterior_stats(model, pc):
    """Для KL-автоэнкодера: возвращает (mu, sigma, z) для одного облака (каждый тензор 512 x C0)."""
    cap = {}
    h1 = model.mean_fc.register_forward_hook(lambda m, i, o: cap.__setitem__("mu", o))
    h2 = model.logvar_fc.register_forward_hook(lambda m, i, o: cap.__setitem__("lv", o))
    _, z = model.encode(pc)
    h1.remove(); h2.remove()
    mu, sigma = cap["mu"][0], torch.exp(0.5 * cap["lv"][0].clamp(-30, 20))
    return mu.cpu(), sigma.cpu(), z[0].cpu()


# ---------- генерация (стадия 2: диффузия по категории) ----------

# номера категорий в порядке синсетов ShapeNet (как в category_ids у авторов; расшифровка стандартная)
CATEGORIES = ["airplane", "ashcan", "bag", "basket", "bathtub", "bed", "bench", "birdhouse", "bookshelf", "bottle",
              "bowl", "bus", "cabinet", "camera", "can", "cap", "car", "cellphone", "chair", "clock", "keyboard",
              "dishwasher", "display", "earphone", "faucet", "file", "guitar", "helmet", "jar", "knife", "lamp",
              "laptop", "loudspeaker", "mailbox", "microphone", "microwave", "motorbike", "mug", "piano", "pillow",
              "pistol", "pot", "printer", "remote", "rifle", "rocket", "skateboard", "sofa", "stove", "table",
              "telephone", "tower", "train", "vessel", "washer"]


def load_dm(name="kl_d512_m512_l8_d24_edm", pth="weights/class_cond_kl_d512_m512_l8_d24_edm.pth"):
    """Условная по категории диффузионная модель авторов. Остаётся на CPU: их семплер считает в float64, а MPS его не умеет."""
    import models_class_cond
    dm = getattr(models_class_cond, name)()
    ckpt = torch.load(pth, map_location="cpu", weights_only=False)
    dm.load_state_dict(ckpt["model"], strict=True)
    return dm.eval()


@torch.no_grad()
def sample_codes(dm, category, seeds):
    """Шум -> 18 шагов Хойна (35 вызовов денойзера) -> коды z (len(seeds) x 512 x 8). Считается на CPU."""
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

# ---------- исследование латентов и диффузии ----------


@torch.no_grad()
def encode_with_positions(model, pc, seed=0):
    """Энкодер, возвращающий ещё и точки, из которых FPS взял запросы: словарь mu, sigma, z, pos (по 512 штук)."""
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
    """Веса cross-attention декодера: для каждой точки-запроса распределение по латентам, форма (1, Q, 512)."""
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
    """Декодирует код в меш; если поле нигде не меняет знак, возвращает None."""
    logits = decode_chunked(model, code, make_grid(density).to(code.device))
    if not (logits.min() < 0 < logits.max()):
        return None
    return volume_to_mesh(logits, density)


def show_row(meshes, titles, size=3, cols=None):
    """Рисует меши в одну или несколько строк; None выводится как пустая клетка."""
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
    """Начальный шум диффузии для заданного сида (1 x n_latents x channels), как в коде авторов."""
    import models_class_cond
    gen = models_class_cond.StackedRandomGenerator(torch.device("cpu"), [seed])
    return gen.randn([1, dm.n_latents, dm.channels], device=torch.device("cpu"))


def category_embedding(dm, category):
    """Вектор категории (1 x 1 x 512) из таблицы эмбеддингов денойзера."""
    cat = CATEGORIES.index(category) if isinstance(category, str) else int(category)
    return dm.category_emb(torch.tensor([cat])).unsqueeze(1).detach()


@torch.no_grad()
def sample_from_noise(dm, noise, cond, num_steps=18, euler=False):
    """Семплер Хойна (как у авторов) или Эйлера из заданного шума; cond: номер категории или готовый вектор."""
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
    """Сферическая интерполяция двух шумов одинаковой формы (хранит длину, как у гауссова шума)."""
    af, bf = a.flatten(), b.flatten()
    omega = torch.acos((af / af.norm() * bf / bf.norm()).sum().clamp(-1, 1))
    return (torch.sin((1 - alpha) * omega) * a + torch.sin(alpha * omega) * b) / torch.sin(omega)


@torch.no_grad()
def denoiser_error(dm, y, label, sigma, seed=0):
    """Средний квадрат ошибки денойзера на кодах y (B x M x C) при уровне шума sigma (метка категории label)."""
    torch.manual_seed(seed)
    y = y.cpu()
    n = torch.randn_like(y) * sigma
    out = dm(y + n, torch.full((y.shape[0],), float(sigma)), torch.full((y.shape[0],), int(label), dtype=torch.long))
    return float(((out.float() - y) ** 2).mean())
