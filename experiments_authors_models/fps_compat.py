"""torch_cluster.fps that works on a Mac (MPS) the same way as the original.

The original fps from torch_cluster supports only CPU/CUDA (it fails with an assert on MPS), and the
authors' code calls it directly on device tensors. Here:
  * if torch_cluster is installed (on a Mac: `pip install --no-build-isolation torch_cluster`,
    only the CPU version builds), we use ITS fps, but run it on the CPU and return the result to the
    original device. Behaviour and results are the same as the original;
  * if it is not installed, we use a pure PyTorch implementation (fps_torch) with the same rules:
    number of points per cloud = ceil(ratio * n), start at a random point (random_start=True, the
    original default) or at index 0; on equal distances the first point is chosen;
    batch is assumed to be sorted in ascending order.
Usage: call fps_compat.install() BEFORE importing the authors' code (`from torch_cluster import fps`).
"""
import math
import sys
import types

import torch

try:
    import torch_cluster as _tc
    _real_fps = _tc.fps
except Exception:          # the library is missing or cannot be imported
    _tc = None
    _real_fps = None


def fps_torch(src, batch=None, ratio=None, random_start=True, batch_size=None, ptr=None):
    """Pure farthest point sampling (result on the CPU, indices into src)."""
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
            cur = int(dist.argmax())            # on a tie, the first point
            idx[i] = cur
        out.append(idx + lo)
    return torch.cat(out) if out else torch.empty(0, dtype=torch.long)


def fps(src, batch=None, ratio=None, random_start=True, batch_size=None, ptr=None):
    """Like torch_cluster.fps, but accepts tensors on any device (including MPS)."""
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
    """Replaces torch_cluster.fps with our wrapper (or creates a torch_cluster module if there is none)."""
    if _tc is not None:
        _tc.fps = fps
    else:
        mod = types.ModuleType("torch_cluster")
        mod.fps = fps
        sys.modules["torch_cluster"] = mod
