"""Download open foundation-model weights and the Colombian GIM cohort patches (resumable).

Weights: Hugging Face snapshot (resumes partial files). Gated models without access are reported and skipped.
Cohort: Harvard Dataverse doi:10.7910/DVN/NVUCW8 (CC BY-NC 4.0), six patch archives (about 5.9 GB), unpacked to
data/external/<cohort>/<archive>/.
"""
import time
import urllib.request
import zipfile

from _common import setup

DATAVERSE = [  # file id, cohort, archive (IM archives first)
    (11802821, "HUN", "HUN_metaplasia.zip"), (11802836, "URK", "URK_metaplasia.zip"),
    (11803310, "HUN", "HUN_control_part_a.zip"), (11802915, "URK", "URK_control_part_a.zip"),
    (11803311, "HUN", "HUN_control_part_b.zip"), (11802953, "URK", "URK_control_part_b.zip"),
]


def fetch(url, dst, tries=20):
    """HTTP download with Range-based resume."""
    for t in range(tries):
        have = dst.stat().st_size if dst.exists() else 0
        hdr = {"User-Agent": "curl/8.0 gimre-downloader"}
        if have:
            hdr["Range"] = f"bytes={have}-"
        req = urllib.request.Request(url, headers=hdr)
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                if have and r.status != 206:          # server ignored Range: start over
                    have = 0
                total = have + int(r.headers.get("Content-Length", 0))
                with open(dst, "ab" if have else "wb") as f:
                    while True:
                        b = r.read(1 << 20)
                        if not b:
                            break
                        f.write(b)
            if dst.stat().st_size >= total:
                return
        except Exception as e:
            if getattr(e, "code", None) == 416:        # range not satisfiable: already complete
                return
            print(f"  retry {t + 1}: {e}", flush=True)
            time.sleep(min(60, 2 ** t))
    raise RuntimeError(f"failed to download {url}")


if __name__ == "__main__":
    cfg, args = setup(__doc__, {"--skip-weights": dict(action="store_true"),
                                "--skip-cohort": dict(action="store_true")})
    if not args.skip_weights:
        from huggingface_hub import snapshot_download
        from gimre import backbones
        for m in cfg["pathology_models"]:
            repo = backbones.REGISTRY[m][1]
            if not backbones.available(m):
                print(f"[skip] {repo}: no access (request it on Hugging Face)", flush=True)
                continue
            t = time.time()
            # weights only (UNI2-h, CONCH and Prov-GigaPath ship pytorch_model.bin; skip sample slides)
            snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "pytorch_model.bin", "meta.yaml"])
            print(f"[done] weights {repo} ({time.time() - t:.0f}s)", flush=True)
    if not args.skip_cohort:
        ext = cfg.path("external_dir")
        (ext / "zips").mkdir(parents=True, exist_ok=True)
        for fid, cohort, name in DATAVERSE:
            out = ext / cohort / name[:-4]
            if out.exists():
                print(f"[skip] {cohort}/{name} already unpacked", flush=True)
                continue
            z = ext / "zips" / name
            t = time.time()
            fetch(f"https://dataverse.harvard.edu/api/access/datafile/{fid}", z)
            with zipfile.ZipFile(z) as zf:
                bad = [n for n in zf.namelist() if n.startswith(("/", "\\")) or ".." in n]
                if bad:
                    raise RuntimeError(f"unsafe paths in {name}: {bad[:3]}")
                tmp = out.with_name(out.name + ".partial")
                zf.extractall(tmp)
            tmp.rename(out)                            # only complete archives count as unpacked
            print(f"[done] {cohort}/{name} ({time.time() - t:.0f}s)", flush=True)
