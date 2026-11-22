"""torch_cluster.fps, которая работает на Mac (MPS) так же, как оригинал.

Оригинальный fps из torch_cluster умеет только CPU/CUDA (на MPS падает с assert), а код авторов
вызывает его прямо на тензорах устройства. Здесь:
  * если torch_cluster установлен (на Mac: `pip install --no-build-isolation torch_cluster`,
    собирается только CPU-версия), берём ЕГО fps, но запускаем на CPU, а результат возвращаем на
    исходное устройство. Поведение и результаты те же, что у оригинала;
  * если не установлен, используем чистую реализацию на PyTorch (fps_torch) с теми же правилами:
    число точек на облако = ceil(ratio * n), старт либо случайная точка (random_start=True, как в
    оригинале по умолчанию), либо индекс 0; при равных расстояниях выбирается первая точка;
    batch предполагается отсортированным по возрастанию.
Подключение: fps_compat.install() ДО импорта кода авторов (`from torch_cluster import fps`).
"""
import math
import sys
import types

import torch

try:
    import torch_cluster as _tc
    _real_fps = _tc.fps
except Exception:          # библиотеки нет или она не импортируется
    _tc = None
    _real_fps = None


def fps_torch(src, batch=None, ratio=None, random_start=True, batch_size=None, ptr=None):
    """Чистая реализация farthest point sampling (результат на CPU, индексы в src)."""
    src = src.cpu()
    if ratio is None:
        ratio = 0.5
    if ptr is None:
        if batch is None:
            ptr = [0, src.shape[0]]
        else:
            counts = torch.bincount(batch.cpu(), minlength=batch_size or 0)
            ptr = [0] + torch.cumsum(counts, 0).tolist()
    out = []
    for b in range(len(ptr) - 1):
        lo, hi = int(ptr[b]), int(ptr[b + 1])
        n = hi - lo
        r = float(ratio[b]) if torch.is_tensor(ratio) and ratio.numel() > 1 else float(ratio)
        m = int(math.ceil(r * n))
        if n == 0 or m == 0:
            continue
        y = src[lo:hi].to(torch.float32)
        cur = int(torch.randint(n, (1,)).item()) if random_start else 0
        dist = torch.full((n,), 1e10)
        idx = torch.empty(m, dtype=torch.long)
        idx[0] = cur
        for i in range(1, m):
            dist = torch.minimum(dist, ((y - y[cur]) ** 2).sum(-1))
            cur = int(dist.argmax())            # при равенстве — первая точка
            idx[i] = cur
        out.append(idx + lo)
    return torch.cat(out) if out else torch.empty(0, dtype=torch.long)


def fps(src, batch=None, ratio=None, random_start=True, batch_size=None, ptr=None):
    """Как torch_cluster.fps, но принимает тензоры с любого устройства (в том числе MPS)."""
    dev = src.device
    src_c = src.cpu()
    batch_c = batch.cpu() if batch is not None else None
    ptr_c = ptr.cpu() if torch.is_tensor(ptr) else ptr
    ratio_c = ratio.cpu() if torch.is_tensor(ratio) else ratio
    if _real_fps is not None:
        out = _real_fps(src_c, batch_c, ratio_c, random_start, batch_size, ptr_c)
    else:
        out = fps_torch(src_c, batch_c, ratio_c, random_start, batch_size, ptr_c)
    return out.to(dev)


def install():
    """Подменяет torch_cluster.fps на нашу обёртку (или создаёт модуль torch_cluster, если его нет)."""
    if _tc is not None:
        _tc.fps = fps
    else:
        mod = types.ModuleType("torch_cluster")
        mod.fps = fps
        sys.modules["torch_cluster"] = mod
