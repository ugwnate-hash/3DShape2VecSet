"""Download a Kaggle notebook's output, or part of it, without the website.

`kaggle kernels output` lists the output in pages and stops at the first "429 Too Many Requests",
which a large output (the ShapeNet subset: ~30k files) always hits. This script pages through the
listing itself, waits and retries when Kaggle rate-limits, downloads in parallel, and skips files
already complete, so it can simply be run again after an interruption.

Needs the Kaggle CLI's credentials (~/.kaggle/access_token or ~/.kaggle/kaggle.json).

    # the test split of the data notebook (what experiments/review_c0_2.ipynb needs)
    python kaggle/fetch_output.py nathanugwonali38/3dshape2vecset-dataset-import ~/data/shapenet_2cat --split test
    # everything (~16 GB)
    python kaggle/fetch_output.py nathanugwonali38/3dshape2vecset-dataset-import ~/data/shapenet_2cat --split all
    # the files of a training run matching a regex
    python kaggle/fetch_output.py <user>/3dshape2vecset-training out --pattern 'log\\.txt$|checkpoint-39\\.pth$'
"""
import argparse
import glob
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests
from requests.exceptions import HTTPError

from kaggle.api.kaggle_api_extended import KaggleApi, ApiListKernelSessionOutputRequest


def list_pages(api, kernel, page_size, pause):
    """Yield the output listing one page at a time: lists of (file_name, url)."""
    owner, slug = kernel.split("/")[:2]
    token, page, wait = "", 0, 30
    while True:
        request = ApiListKernelSessionOutputRequest()
        request.user_name, request.kernel_slug = owner, slug
        request.page_size, request.page_token = page_size, token
        try:
            with api.build_kaggle_client() as client:
                response = client.kernels.kernels_api_client.list_kernel_session_output(request)
        except HTTPError as e:
            code = e.response.status_code if e.response is not None else None
            if code == 429 or (code is not None and code >= 500):
                retry = e.response.headers.get("Retry-After")
                delay = int(retry) if retry and retry.isdigit() else wait
                print(f"  listing page {page + 1}: HTTP {code}, waiting {delay} s", flush=True)
                time.sleep(delay)
                wait = min(wait * 2, 600)
                continue
            if code in (401, 403, 404):
                sys.exit(f"Cannot read the output of {kernel} (HTTP {code}): check the slug "
                         "(`kaggle kernels list --mine`) and the token.")
            raise
        wait = 30
        page += 1
        yield [(f.file_name, f.url) for f in response.files or []]
        token = response.next_page_token
        if not token:
            return
        time.sleep(pause)


def safe_path(out, name):
    path = os.path.realpath(os.path.join(out, name))
    if not path.startswith(os.path.realpath(out) + os.sep):
        raise ValueError(f"refusing to write {name!r} outside {out}")
    return path


def download(item, out, retries=5):
    """Download one file unless a complete copy exists. Returns 'new', 'skip' or an error message."""
    name, url = item
    path = safe_path(out, name)
    for attempt in range(retries):
        try:
            with requests.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                size = int(r.headers.get("Content-Length", -1))
                if size >= 0 and os.path.exists(path) and os.path.getsize(path) == size:
                    return "skip"
                os.makedirs(os.path.dirname(path), exist_ok=True)
                part = path + ".part"
                with open(part, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                if size >= 0 and os.path.getsize(part) != size:
                    raise IOError(f"got {os.path.getsize(part)} of {size} bytes")
                os.replace(part, path)
                return "new"
        except Exception as e:   # network errors, expired links: retry, then report
            err = f"{name}: {e}"
            time.sleep(5 * (attempt + 1))
    return err


def fetch(api, kernel, out, select, args, what):
    """List every page, download the files `select` accepts. Returns (#new, #skipped, errors)."""
    new = skip = listed = 0
    errors = []
    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        for page_no, page in enumerate(list_pages(api, kernel, args.page_size, args.pause), 1):
            listed += len(page)
            wanted = [it for it in page if select(it[0])]
            # download this page before listing the next: its links are signed and expire
            for res in pool.map(lambda it: download(it, out), wanted):
                if res == "new":
                    new += 1
                elif res == "skip":
                    skip += 1
                else:
                    errors.append(res)
            print(f"  [{what}] page {page_no}: {listed} files listed, {new} downloaded, {skip} already there, "
                  f"{len(errors)} failed, {time.time() - t0:.0f} s", flush=True)
    return new, skip, errors


def read_ids(out, split):
    ids = set()
    for lst in glob.glob(os.path.join(out, "**", "ShapeNetV2_point", "*", f"{split}.lst"), recursive=True):
        with open(lst) as f:
            ids |= {line.strip().replace(".npz", "") for line in f if line.strip()}
    return ids


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("kernel", help="<owner>/<notebook-slug>, as `kaggle kernels list --mine` shows it")
    p.add_argument("out", help="destination folder")
    p.add_argument("--split", choices=["test", "val", "train", "all"],
                   help="ShapeNet subset: the split lists, then the files of the shapes of this split (all: every file)")
    p.add_argument("--pattern", help="instead of --split: download the files whose path matches this regex")
    p.add_argument("--workers", type=int, default=8, help="parallel downloads")
    p.add_argument("--page-size", type=int, default=200, help="files per listing page (max 200)")
    p.add_argument("--pause", type=float, default=2.0, help="seconds between listing pages, to stay under the rate limit")
    args = p.parse_args()
    if bool(args.split) == bool(args.pattern):
        p.error("give one of --split or --pattern")

    out = os.path.expanduser(args.out)
    os.makedirs(out, exist_ok=True)
    api = KaggleApi()
    api.authenticate()

    errors = []
    if args.pattern:
        rx = re.compile(args.pattern)
        errors += fetch(api, args.kernel, out, lambda n: rx.search(n), args, "files")[2]
    elif args.split == "all":
        errors += fetch(api, args.kernel, out, lambda n: True, args, "all")[2]
    else:
        lists = glob.glob(os.path.join(out, "**", "ShapeNetV2_point", "*", "*.lst"), recursive=True)
        if len(lists) < 6:   # 3 per category: get them first, they say which shapes are in the split
            print("downloading the split lists", flush=True)
            errors += fetch(api, args.kernel, out, lambda n: n.endswith(".lst"), args, "lists")[2]
        ids = read_ids(out, args.split)
        if not ids:
            sys.exit(f"no {args.split}.lst found under {out}")
        print(f"{len(ids)} shapes in {args.split}.lst: downloading their files", flush=True)
        stem = re.compile(r"([^/]+)\.np[yz]$")

        def wanted(n):
            m = stem.search(n)
            return bool(m) and m.group(1) in ids
        errors += fetch(api, args.kernel, out, wanted, args, args.split)[2]

    for d in sorted({os.path.dirname(p) for p in glob.glob(os.path.join(out, "**", "ShapeNetV2_point"), recursive=True)}):
        print("data folder (DATA in the review notebook):", d)
    if errors:
        print(f"{len(errors)} files failed (run again to retry them), e.g.:", *errors[:5], sep="\n  ")
        sys.exit(1)
    print("done")


if __name__ == "__main__":
    main()
