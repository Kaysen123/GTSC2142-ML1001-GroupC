"""Select and verify official Nutrition5k objects without fetching the archive."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import logging
from pathlib import Path
import shutil
import time
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

BUCKET = "https://storage.googleapis.com/storage/v1/b/nutrition5k_dataset/o"
MEDIA = "https://storage.googleapis.com/download/storage/v1/b/nutrition5k_dataset/o/"
PREFIX = "nutrition5k_dataset/"
OVERHEAD = "imagery/realsense_overhead/"
ROOT = Path("data/raw")
LOG = logging.getLogger("nutrition5k")

def objects(prefix):
    params = {"prefix": PREFIX + prefix, "fields": "nextPageToken,items(name,size,md5Hash,generation)"}
    while True:
        with urlopen(BUCKET + "?" + urlencode(params), timeout=45) as response:
            page = json.load(response)
        yield from page.get("items", [])
        if not page.get("nextPageToken"):
            return
        params["pageToken"] = page["nextPageToken"]

def verify(path, item):
    if not path.is_file() or path.stat().st_size != int(item["size"]):
        return False
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "md5").digest()
    return base64.b64encode(digest).decode() == item["md5Hash"]

def transfer(root, item, offline=False):
    path = root / item["name"].removeprefix(PREFIX)
    if verify(path, item):
        return True
    if offline:
        LOG.error("Local file missing or invalid: %s", path)
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    url = MEDIA + quote(item["name"], safe="") + "?" + urlencode(
        {"alt": "media", "generation": item["generation"]})
    for attempt in range(4):
        try:
            offset = part.stat().st_size if part.exists() else 0
            if not part.exists() or offset < int(item["size"]):
                headers = {"Range": f"bytes={offset}-"} if offset else {}
                with urlopen(Request(url, headers=headers), timeout=45) as response:
                    append = offset and response.status == 206
                    if append and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                        raise ValueError("Unexpected Content-Range")
                    with part.open("ab" if append else "wb") as output:
                        shutil.copyfileobj(response, output)
            if verify(part, item):
                part.replace(path)
                LOG.info("Verified %s", path)
                return True
            part.unlink(missing_ok=True)
            raise ValueError("Checksum/size mismatch")
        except (OSError, ValueError) as error:
            LOG.warning("%s attempt %s: %s", path, attempt + 1, error)
            time.sleep(min(2**attempt, 4))
    return False

def split_ids(root, kind="depth"):
    identifiers = []
    for split in ("train", "test"):
        path = root / "dish_ids/splits" / f"{kind}_{split}_ids.txt"
        ids = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        if len(set(ids)) != len(ids):
            raise ValueError(f"Duplicate IDs in {path}")
        identifiers.append(set(ids))
    if identifiers[0] & identifiers[1]:
        raise ValueError("Official train and test IDs overlap")
    return identifiers

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["metadata", "sample", "rgb", "depth"])
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Reuse the saved official object manifest")
    args = parser.parse_args()
    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=root / "download.log", level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    manifest = root / f"manifest_{args.stage}.json"
    try:
        if args.offline or args.resume:
            selected = json.loads(manifest.read_text(encoding="utf-8"))
        elif args.stage == "metadata":
            selected = list(objects("metadata/")) + list(objects("dish_ids/"))
        else:
            import csv
            labeled = set()
            for path in (root / "metadata").glob("dish_metadata_cafe*.csv"):
                with path.open(encoding="utf-8-sig", newline="") as stream:
                    labeled.update(row[0] for row in csv.reader(stream) if row)
            train, test = split_ids(root)
            allowed = (train | test) & labeled
            filenames = {"rgb.png", "depth_raw.png"}
            if args.stage == "sample":
                allowed = set(sorted(allowed & train)[:8] + sorted(allowed & test)[:4])
                pool = [item for dish in sorted(allowed) for item in objects(f"{OVERHEAD}{dish}/")]
                print("Sample objects:", sorted({Path(item["name"]).name for item in pool}))
            else:
                pool = objects(OVERHEAD)
                filenames = {"rgb.png"} if args.stage == "rgb" else {"depth_raw.png"}
            selected = [item for item in pool if
                        Path(item["name"]).parent.name in allowed and Path(item["name"]).name in filenames]
        if not selected:
            raise ValueError("Official manifest returned no matching objects")
        manifest.write_text(json.dumps(selected, indent=2), encoding="utf-8")
        needed = sum(int(item["size"]) for item in selected
                     if not (root / item["name"].removeprefix(PREFIX)).is_file())
        if needed + 2**30 > shutil.disk_usage(root).free:
            raise OSError("Insufficient free disk space")
        print(f"{args.stage}: checking {len(selected)} objects, up to {needed / 2**30:.2f} GiB", flush=True)
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            results = list(pool.map(lambda item: transfer(root, item, args.offline), selected))
        print(f"Verified {sum(results)}/{len(results)} objects", flush=True)
        if not all(results):
            raise OSError("See download.log for unsuccessful transfers")
    except (OSError, ValueError) as error:
        LOG.exception("Download stage failed")
        parser.exit(1, f"{error}\n")

if __name__ == "__main__":
    main()
