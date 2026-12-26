"""Prepare 16 unique optimized web photographs (zero repetition), self-hosted editorial fonts, and clean dist-public."""
from pathlib import Path
import shutil
from PIL import Image

ART_OLD = Path(r"C:\Users\Dosjan\.gemini\antigravity\brain\08d70de9-c7c8-4ed0-8c60-be5005915a2d")
ART_NEW = Path(r"C:\Users\Dosjan\.gemini\antigravity\brain\77742a63-4774-4540-ad7e-1dc0f151af27")
SCRATCH = ART_NEW / "scratch_photos"

ROOT = Path(__file__).resolve().parent.parent.parent
DIST = ROOT / "dist-public"
PHOTOS = DIST / "photos"
FONTS = DIST / "fonts"
DATA = DIST / "data"

for d in (PHOTOS, FONTS, DATA):
    d.mkdir(parents=True, exist_ok=True)

# Remove legacy v4 bloat file if present
dead_data_js = DIST / "data.js"
if dead_data_js.exists():
    dead_data_js.unlink()
    print("Removed legacy dead file: dist-public/data.js")

# 16 unique photographs:
# - 2 exclusive page spreads (doc_cat_light.jpg for Hero, doc_volunteer_dog.jpg for Giving)
# - 7 distinct Daily Check dogs + 7 distinct Daily Check cats (zero repetition in any 5-pair session!)
photo_specs = [
    # Existing 6 documentary photos (from ART_OLD if available, else already in PHOTOS)
    (ART_OLD / "doc_cat_light_1798282106929.jpg", "doc_cat_light.jpg", (1600, 900)),
    (ART_OLD / "doc_volunteer_dog_1798282106917.jpg", "doc_volunteer_dog.jpg", (900, 1200)),
    (ART_OLD / "doc_hero_dog_1798282104854.jpg", "doc_hero_dog.jpg", (1100, 825)),
    (ART_OLD / "doc_puppy_bright_1798282106885.jpg", "doc_puppy_bright.jpg", (900, 1100)),
    (ART_OLD / "kl_morning_kitten_35mm_1798283994021.jpg", "doc_kitten_bright.jpg", (1000, 750)),
    (ART_OLD / "perak_rescue_cat_documentary_1798283999073.jpg", "doc_cat_dark.jpg", (1000, 750)),
    # 7 newly generated Malaysian documentary photos
    (ART_NEW / "dog_black_kampung_1798286849725.jpg", "dog_black_kampung.jpg", (1080, 810)),
    (ART_NEW / "dog_senior_muzzle_1798286868040.jpg", "dog_senior_muzzle.jpg", (1080, 810)),
    (ART_NEW / "dog_white_shihtzu_1798286858576.jpg", "dog_white_shihtzu.jpg", (1080, 810)),
    (ART_NEW / "cat_black_adult_1798286848495.jpg", "cat_black_adult.jpg", (1080, 810)),
    (ART_NEW / "cat_calico_porch_1798286856470.jpg", "cat_calico_porch.jpg", (1080, 810)),
    (ART_NEW / "cat_grey_tabby_1798286876028.jpg", "cat_grey_tabby.jpg", (1080, 810)),
    (ART_NEW / "cat_siamese_young_1798286864993.jpg", "cat_siamese_young.jpg", (1080, 810)),
    # 3 real public-domain / CC0 everyday camera photos (Wikimedia Commons CC0 / PD)
    (SCRATCH / "dog_terrier_patch.jpg", "dog_beagle_pup.jpg", (1080, 810)),
    (SCRATCH / "dog_small_cc0.jpg", "dog_senior_poodle.jpg", (1080, 810)),
    (SCRATCH / "cat_persian_white.jpg", "cat_wall_tabby.jpg", (1080, 810)),
]

for src_path, dst_name, max_sz in photo_specs:
    out = PHOTOS / dst_name
    src = src_path if src_path.exists() else out
    if not src.exists():
        raise FileNotFoundError(f"Missing photo source for {dst_name}: {src_path}")
    im = Image.open(src).convert("RGB")
    im.thumbnail(max_sz, Image.Resampling.LANCZOS)
    im.save(out, "JPEG", quality=80, optimize=True, progressive=True)
    print(f"PHOTO {dst_name:22s}: {str(im.size):12s} -> {out.stat().st_size // 1024:3d} KB")

# Copy ML v2 bundle files
B = ROOT / "src" / "ml_v2" / "browser_bundle"
for fn in ("engine.js", "model_v2.json", "cohort_public.json"):
    if (B / fn).exists():
        shutil.copy2(B / fn, DATA / fn)
        print(f"DATA  {fn:22s}: {(DATA / fn).stat().st_size // 1024:3d} KB")

total_photo_kb = sum(f.stat().st_size for f in PHOTOS.glob("*.jpg")) // 1024
print(f"TOTAL {len(list(PHOTOS.glob('*.jpg')))} unique photos: {total_photo_kb} KB")
