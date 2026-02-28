"""Download and extract MovieLens-25M dataset (only files we need)."""
import sys, os, zipfile, io, time
sys.stdout.reconfigure(line_buffering=True)

import requests

URL = "https://files.grouplens.org/datasets/movielens/ml-25m.zip"
DEST_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ml-25m")
NEEDED = {"movies.csv", "links.csv", "genome-scores.csv", "genome-tags.csv"}

if os.path.isdir(DEST_DIR) and all(
    os.path.isfile(os.path.join(DEST_DIR, f)) for f in NEEDED
):
    print("[ml25m] Already downloaded. Skipping.", flush=True)
    sys.exit(0)

os.makedirs(DEST_DIR, exist_ok=True)

print(f"[ml25m] Downloading from {URL} ...", flush=True)
t0 = time.time()
resp = requests.get(URL, stream=True)
resp.raise_for_status()

total = int(resp.headers.get("content-length", 0))
downloaded = 0
chunks = []
for chunk in resp.iter_content(chunk_size=1024 * 1024):
    chunks.append(chunk)
    downloaded += len(chunk)
    mb = downloaded / (1024 * 1024)
    if total:
        pct = downloaded / total * 100
        print(f"  {mb:.0f} MB / {total/(1024*1024):.0f} MB ({pct:.0f}%)", flush=True)
    else:
        print(f"  {mb:.0f} MB downloaded", flush=True)

data = b"".join(chunks)
print(f"[ml25m] Download complete in {time.time()-t0:.0f}s ({len(data)/(1024*1024):.0f} MB)", flush=True)

print("[ml25m] Extracting needed files...", flush=True)
with zipfile.ZipFile(io.BytesIO(data)) as zf:
    for name in zf.namelist():
        basename = os.path.basename(name)
        if basename in NEEDED:
            print(f"  extracting {basename}...", flush=True)
            with zf.open(name) as src, open(os.path.join(DEST_DIR, basename), "wb") as dst:
                dst.write(src.read())

for f in NEEDED:
    path = os.path.join(DEST_DIR, f)
    if os.path.isfile(path):
        sz = os.path.getsize(path) / (1024 * 1024)
        print(f"  {f}: {sz:.1f} MB", flush=True)
    else:
        print(f"  WARNING: {f} not found!", flush=True)

print("[ml25m] Done.", flush=True)
