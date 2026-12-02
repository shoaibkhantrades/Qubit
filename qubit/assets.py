"""Download npm packages without Node, verify sha512 integrity, extract into .qubit/vendor."""
import base64, hashlib, io, json, shutil, tarfile, time, urllib.error, urllib.request
from pathlib import Path
from urllib.parse import quote

REGISTRY = "https://registry.npmjs.org"
STAMP = ".integrity"


class AssetError(RuntimeError):
    pass


def fetch(url: str) -> bytes:
    last = None
    for i in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "qubit-assets"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read(200_000_000)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise AssetError(f"Not found: {url}\n  Does this exact package version exist on npm? Check config/assets.json.")
            last = e
        except OSError as e:
            last = e
        time.sleep(1 + i)
    raise AssetError(f"Cannot download {url}: {last}\n  Check your internet/proxy, then run: qubit assets")


def verify(data: bytes, integrity: str) -> None:
    algo, _, b64 = integrity.partition("-")
    if algo != "sha512":
        raise AssetError(f"Unsupported integrity '{integrity[:20]}' (need sha512)")
    got = base64.b64encode(hashlib.sha512(data).digest()).decode()
    if got != b64:
        raise AssetError(f"Integrity mismatch: expected {integrity[:24]}..., got sha512-{got[:16]}...")


def extract(data: bytes, dest: Path, prefixes: list) -> int:
    """Extract only regular files under the given tarball sub-paths (npm tarballs start with 'package/')."""
    tmp = dest.with_name(dest.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    n = 0
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
        for m in tf:
            rel = m.name.split("/", 1)[1] if "/" in m.name else ""
            if not m.isfile() or not any(rel == p or rel.startswith(p.rstrip("/") + "/") for p in prefixes):
                continue
            out = (tmp / rel).resolve()
            if tmp.resolve() not in out.parents:
                shutil.rmtree(tmp, ignore_errors=True)
                raise AssetError(f"Unsafe path in tarball: {m.name}")
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(tf.extractfile(m).read())
            n += 1
    if not n:
        shutil.rmtree(tmp, ignore_errors=True)
        raise AssetError(f"Nothing extracted for {prefixes}: wrong path in config/assets.json?")
    shutil.rmtree(dest, ignore_errors=True)
    tmp.replace(dest)
    return n


def _ok(key, lock, dest):
    return key in lock and (dest / STAMP).exists() and (dest / STAMP).read_text() == lock[key]["integrity"]


def status(cfg: dict, lock_path: Path, vendor: Path) -> dict:
    lock = json.loads(lock_path.read_text("utf-8")) if lock_path.exists() else {}
    return {f"{n}@{s['version']}": _ok(f"{n}@{s['version']}", lock, vendor / n) for n, s in cfg.items()}


def sync(cfg: dict, lock_path: Path, vendor: Path, get=fetch, log=print) -> None:
    """Install every package in cfg. With a lock entry, the tarball must match the locked sha512."""
    lock = json.loads(lock_path.read_text("utf-8")) if lock_path.exists() else {}
    for name, spec in cfg.items():
        key, dest = f"{name}@{spec['version']}", vendor / name
        if _ok(key, lock, dest):
            log(f"  ok         {key}")
            continue
        if key in lock:
            url, integ = lock[key]["tarball"], lock[key]["integrity"]
        else:
            dist = json.loads(get(f"{REGISTRY}/{quote(name, safe='@')}/{spec['version']}")).get("dist", {})
            if "tarball" not in dist or "integrity" not in dist:
                raise AssetError(f"npm metadata for {key} has no tarball/integrity")
            url, integ = dist["tarball"], dist["integrity"]
        log(f"  fetching   {key}")
        data = get(url)
        verify(data, integ)
        n = extract(data, dest, spec["extract"])
        (dest / STAMP).write_text(integ)
        lock[key] = {"integrity": integ, "tarball": url}
        lock_path.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        log(f"  installed  {key} ({n} files)")
