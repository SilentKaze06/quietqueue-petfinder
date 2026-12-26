"""Generate bundle_payload.js, sync private-uz assets, and package lean quietqueue-demo.zip (POSIX paths)."""
from pathlib import Path
import shutil
import zipfile

ROOT = Path(__file__).resolve().parent.parent.parent
DIST = ROOT / "dist-public"
PRIV = ROOT / "private-uz"
ZIP_OUT = ROOT / "quietqueue-demo.zip"

# Remove obsolete v4 leftover if present
for stale in (DIST / "data.js", PRIV / "data.js"):
    if stale.exists():
        stale.unlink()

# 1. Build bundle_payload.js so both https:// and local double-click file:// work with zero extra fetches
model_txt = (DIST / "data" / "model_v2.json").read_text(encoding="utf-8")
cohort_txt = (DIST / "data" / "cohort_public.json").read_text(encoding="utf-8")
payload = f"window.__QQ_MODEL__={model_txt};\nwindow.__QQ_COHORT__={cohort_txt};\n"
(DIST / "data" / "bundle_payload.js").write_text(payload, encoding="utf-8")

# 2. Mirror shared static assets into local-only private-uz/
for rel in ("styles.css", "app.js", "widget.html"):
    if (DIST / rel).exists():
        shutil.copy2(DIST / rel, PRIV / rel)
for sub in ("photos", "fonts", "data"):
    dst = PRIV / sub
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(DIST / sub, dst)

# 3. Package dist-public/ into quietqueue-demo.zip (skipping duplicate raw .json files already embedded in bundle_payload.js)
skip_in_zip = {"data/model_v2.json", "data/cohort_public.json", "data.js"}
with zipfile.ZipFile(ZIP_OUT, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
    for p in sorted(DIST.rglob("*")):
        if p.is_file():
            arc = p.relative_to(DIST).as_posix()
            if arc in skip_in_zip:
                continue
            zf.write(p, arc)

print(f"Packaged {ZIP_OUT.name}: {ZIP_OUT.stat().st_size // 1024} KB")
with zipfile.ZipFile(ZIP_OUT, "r") as zf:
    names = zf.namelist()
    bad = [n for n in names if "\\" in n or "private-uz" in n or n in skip_in_zip]
    print(f"Files in zip: {len(names)}, bad paths: {len(bad)}")
