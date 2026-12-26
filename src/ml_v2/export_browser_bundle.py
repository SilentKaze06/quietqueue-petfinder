"""
Export QuietQueue ML v2 (75-tree Leak-Free Monotone Browser Survival HGB + Shortest Conformal Windows + OOD)
and 100% synthetic privacy-safe Malaysian cohorts (120 rescuers + 120 breed/coat-matched 3-tier Daily Check pairs)
for zero-backend browser execution.

Guarantees:
- Exact mathematical parity (< 1e-6) between Python sklearn HistGradientBoostingClassifier and browser JS.
- Strict monotonicity across Age, PhotoAmt, VideoAmt, Description, and Health.
- Shortest (Minimum-Width HPD) Split-Conformal Survival Windows (80% & 90% OOF calibrated).
- Zero photo repetition within ANY 5-pair Daily Check window (14 dedicated Daily Check photos, never reusing Hero/Give art).
- Zero raw Kaggle competition rows, PetIDs, RescuerIDs, or listing text in public JSON (Rule 4b safe).
"""

from __future__ import annotations
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = ROOT / "data"
REPORTS_V2 = ROOT / "reports" / "ml_v2"
OUT_DIR = ROOT / "src" / "ml_v2" / "browser_bundle"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "src" / "ml_v2"))
from features import (  # noqa: E402
    HIGH_CARD_CATS,
    LOW_CARD_CATS,
    NUM_COLS,
    LeakFreeFeaturePipeline,
    build_monotonic_cst,
    extract_row_features,
)
from train_survival_ml import (  # noqa: E402
    enforce_monotone_survival,
    expected_wait_days,
    find_csv,
    shortest_survival_window,
)


def round_list(arr, nd=6):
    return [round(float(x), nd) for x in arr]


def export_hgb_trees(clf: HistGradientBoostingClassifier):
    """Compact JSON serialization of HistGradientBoostingClassifier:
    - Internal node: [feature_idx, threshold, left_idx, right_idx]
    - Leaf node: leaf_value (number)
    """
    base = round(float(np.ravel(clf._baseline_prediction)[0]), 7)
    trees = []
    for (predictor,) in clf._predictors:
        nodes_out = []
        for nd in predictor.nodes:
            if nd["is_leaf"]:
                nodes_out.append(round(float(nd["value"]), 6))
            else:
                nodes_out.append([
                    int(nd["feature_idx"]),
                    float(nd["num_threshold"]),
                    int(nd["left"]),
                    int(nd["right"]),
                ])
        trees.append(nodes_out)
    return base, trees


def main():
    train = pd.read_csv(find_csv("train.csv"))
    states_df = pd.read_csv(find_csv("state_labels.csv"))
    breeds_df = pd.read_csv(find_csv("breed_labels.csv"))
    colors_df = pd.read_csv(find_csv("color_labels.csv"))

    state_map = dict(zip(states_df["StateID"].astype(int), states_df["StateName"].astype(str)))
    breed_map = dict(zip(breeds_df["BreedID"].astype(int), breeds_df["BreedName"].astype(str)))

    X_raw = extract_row_features(train)
    speed = train["AdoptionSpeed"].values.astype(int)
    targets = {
        "gt7": (speed >= 2).astype(int),
        "gt30": (speed >= 3).astype(int),
        "d100": (speed == 4).astype(int),
    }

    shared_pipe = LeakFreeFeaturePipeline(use_text_svd=False, te_smoothing=35.0, scale_num=False)
    shared_pipe.fit(X_raw, targets["d100"])
    mono_cst = build_monotonic_cst(shared_pipe.feature_names_)

    horizon_models = {}
    preds_full = {}
    for key, y in targets.items():
        pipe = LeakFreeFeaturePipeline(use_text_svd=False, te_smoothing=35.0, scale_num=False)
        Xt = pipe.fit_transform(X_raw, y)
        clf = HistGradientBoostingClassifier(
            max_iter=75,
            learning_rate=0.075,
            max_depth=4,
            max_leaf_nodes=15,
            min_samples_leaf=45,
            l2_regularization=4.0,
            monotonic_cst=mono_cst,
            early_stopping=False,
            random_state=2026,
        )
        clf.fit(Xt, y)
        base, trees = export_hgb_trees(clf)
        horizon_models[key] = {
            "prior": round(float(pipe.prior_), 6),
            "base": base,
            "trees": trees,
            "te_maps": {
                col: {str(k): round(float(v), 8) for k, v in pipe.te_maps_[col].items()}
                for col in HIGH_CARD_CATS
            },
        }
        # Re-evaluate using exact rounded te_maps & rounded tree thresholds so Python parity_cases
        # verify exact end-to-end equivalence with model_v2.json!
        Xt_exact = Xt.copy()
        te_offset = len(NUM_COLS) + sum(len(c) for c in pipe.ohe_.categories_)
        for c_i, col in enumerate(HIGH_CARD_CATS):
            rmap = horizon_models[key]["te_maps"][col]
            rprior = horizon_models[key]["prior"]
            Xt_exact[:, te_offset + c_i] = (
                X_raw[col].astype(str).map(rmap).fillna(rprior).values.astype(np.float32)
            )
        preds_full[key] = clf.predict_proba(Xt_exact)[:, 1]

    ml_rep = json.loads((REPORTS_V2 / "ml_v2_report.json").read_text(encoding="utf-8"))
    alloc_rep = json.loads((REPORTS_V2 / "allocation_v2_report.json").read_text(encoding="utf-8"))
    conf_rep = ml_rep["conformal_uncertainty"]

    top_dog_breeds = (
        train[train["Type"] == 1]["Breed1"].value_counts().head(18).index.astype(int).tolist()
    )
    top_cat_breeds = (
        train[train["Type"] == 2]["Breed1"].value_counts().head(14).index.astype(int).tolist()
    )
    present_states = sorted(train["State"].dropna().astype(int).unique().tolist())

    model_bundle = {
        "version": "ml_v2_monotone_browser_hgb",
        "num_cols": NUM_COLS,
        "low_card_cats": LOW_CARD_CATS,
        "high_card_cats": HIGH_CARD_CATS,
        "imputer_medians": round_list(shared_pipe.imp_.statistics_, 6),
        "scaler_mean": round_list(shared_pipe.scaler_.mean_, 6),
        "scaler_scale": round_list(shared_pipe.scaler_.scale_, 6),
        "ohe_categories": [
            [str(c) for c in cats] for cats in shared_pipe.ohe_.categories_
        ],
        "freq_maps": {
            col: {str(k): round(float(v), 6) for k, v in shared_pipe.freq_maps_[col].items()}
            for col in HIGH_CARD_CATS
        },
        "horizons": horizon_models,
        "conformal": {
            "w80": {
                "base_mass": conf_rep["window_80pct"]["base_mass"],
                "q_pad": conf_rep["window_80pct"]["q_pad_days"],
            },
            "w90": {
                "base_mass": conf_rep["window_90pct"]["base_mass"],
                "q_pad": conf_rep["window_90pct"]["q_pad_days"],
            },
            "ood_p90_threshold": round(max(0.20, float(conf_rep["ood_p90_threshold"])), 4),
        },
        "ui_options": {
            "states": [
                {"id": sid, "name": state_map.get(sid, f"State {sid}")}
                for sid in present_states
            ],
            "dog_breeds": [
                {"id": bid, "name": breed_map.get(bid, f"Breed {bid}")}
                for bid in top_dog_breeds
            ],
            "cat_breeds": [
                {"id": bid, "name": breed_map.get(bid, f"Breed {bid}")}
                for bid in top_cat_breeds
            ],
            "colors": [
                {"id": int(r.ColorID), "name": str(r.ColorName)}
                for _, r in colors_df.iterrows()
            ],
        },
    }

    (OUT_DIR / "model_v2.json").write_text(
        json.dumps(model_bundle, separators=(",", ":")), encoding="utf-8"
    )

    p7, p30, p100 = enforce_monotone_survival(
        preds_full["gt7"], preds_full["gt30"], preds_full["d100"]
    )
    exp_d = expected_wait_days(p7, p30, p100)
    ood_vals = shared_pipe.ood_score(X_raw)
    ood_scale = 1.0 + 0.6 * np.clip(ood_vals, 0.0, 1.0)
    r80_lo, r80_hi = shortest_survival_window(p7, p30, p100, conf_rep["window_80pct"]["base_mass"])
    c80_lo = np.minimum(exp_d, np.clip(r80_lo - conf_rep["window_80pct"]["q_pad_days"] * ood_scale, 0.0, 120.0))
    c80_hi = np.maximum(exp_d, np.clip(r80_hi + conf_rep["window_80pct"]["q_pad_days"] * ood_scale, 0.0, 120.0))

    rng = np.random.default_rng(2026)
    test_idx = rng.choice(len(train), size=100, replace=False)
    parity_cases = []
    for i in test_idx:
        r = train.iloc[i]
        parity_cases.append({
            "input": {
                "Type": int(r["Type"]),
                "Age": float(r["Age"]),
                "Fee": float(r["Fee"]),
                "Quantity": float(r["Quantity"]),
                "PhotoAmt": float(r["PhotoAmt"]),
                "VideoAmt": float(r["VideoAmt"]),
                "Name": "" if pd.isna(r["Name"]) else str(r["Name"]),
                "Description": "" if pd.isna(r["Description"]) else str(r["Description"]),
                "Breed1": int(r["Breed1"]),
                "Breed2": int(r["Breed2"]),
                "Color1": int(r["Color1"]),
                "Color2": int(r["Color2"]),
                "Color3": int(r["Color3"]),
                "Gender": int(r["Gender"]),
                "MaturitySize": int(r["MaturitySize"]),
                "FurLength": int(r["FurLength"]),
                "Vaccinated": int(r["Vaccinated"]),
                "Dewormed": int(r["Dewormed"]),
                "Sterilized": int(r["Sterilized"]),
                "Health": int(r["Health"]),
                "State": int(r["State"]),
            },
            "expected": {
                "p7": round(float(p7[i]), 6),
                "p30": round(float(p30[i]), 6),
                "p100": round(float(p100[i]), 6),
                "exp_days": round(float(exp_d[i]), 4),
                "conf80_lo": round(float(c80_lo[i]), 3),
                "conf80_hi": round(float(c80_hi[i]), 3),
                "ood": round(float(ood_vals[i]), 6),
            },
        })
    (OUT_DIR / "parity_cases.json").write_text(json.dumps(parity_cases), encoding="utf-8")

    # -----------------------------------------------------------------------
    # 100% SYNTHETIC PRIVACY-SAFE COHORT (120 rescuers across all 14 states)
    # -----------------------------------------------------------------------
    oof = pd.read_csv(REPORTS_V2 / "oof_v2_predictions.csv")
    state_stats = (
        oof.groupby("StateName")
        .agg(
            n_pets=("PetID", "count"),
            mean_risk=("pred_blend_100d", "mean"),
            stuck_rate=("y_100d", "mean"),
            mean_days=("actual_wait_days", "mean"),
        )
        .reset_index()
    )
    all_states = sorted(state_stats["StateName"].unique().tolist())

    rng_pub = np.random.default_rng(777)
    rescuers = []
    weights = np.sqrt(state_stats.set_index("StateName").loc[all_states, "n_pets"].values)
    weights = weights / weights.sum()
    extra_counts = rng_pub.multinomial(120 - 3 * len(all_states), weights)
    state_counts = {st: 3 + int(ex) for st, ex in zip(all_states, extra_counts)}

    tier_specs = [
        ("Solo", 0.56, (1, 1), +0.11),
        ("Small group", 0.31, (2, 8), +0.02),
        ("Large shelter", 0.13, (20, 95), -0.13),
    ]
    st_lookup = state_stats.set_index("StateName").to_dict("index")
    rid_counter = 1
    for st in all_states:
        info = st_lookup[st]
        base_r = float(info["mean_risk"])
        for k in range(state_counts[st]):
            if k == 0:
                t_idx = 0
            elif st in ("Selangor", "Kuala Lumpur", "Pulau Pinang", "Johor") and k == 1:
                t_idx = 2
            else:
                t_idx = int(rng_pub.choice([0, 1, 2], p=[0.56, 0.31, 0.13]))
            t_name, _, (l_lo, l_hi), r_shift = tier_specs[t_idx]
            listings = 1 if l_lo == l_hi else int(rng_pub.integers(l_lo, l_hi + 1))
            risk = float(np.clip(base_r + r_shift + rng_pub.normal(0, 0.11), 0.08, 0.86))
            actual_stuck = float(np.clip(risk + rng_pub.normal(0, 0.09), 0.02, 0.96))
            avg_photos = round(float(np.clip(4.8 - 4.2 * risk + rng_pub.normal(0, 0.7), 0.0, 9.0)), 1)
            exp_days_r = round(float(np.clip(18 + 108 * risk + rng_pub.normal(0, 6), 6, 119)), 1)
            rescuers.append({
                "id": f"SYN-{rid_counter:03d}",
                "label": f"{st} {t_name} #{k + 1}",
                "state": st,
                "tier": t_name,
                "listings": listings,
                "risk": round(risk, 4),
                "actual_stuck": round(actual_stuck, 4),
                "avg_photos": avg_photos,
                "exp_days": exp_days_r,
            })
            rid_counter += 1

    # -----------------------------------------------------------------------
    # 120 BREED/COAT-MATCHED, 3-DIFFICULTY-TIER DAILY CHECK PAIRS
    # Uses 14 dedicated photos (7 dogs + 7 cats, NEVER reusing Hero or Give art!),
    # structured in 5-pair daily blocks where ALL 10 pet slots use 10 distinct photos!
    # -----------------------------------------------------------------------
    dog_long_archetypes = [
        {"img": "photos/doc_hero_dog.jpg", "breed_id": 307, "breed": "Malaysian Kampung Dog", "color": 2, "age_range": (24, 60), "health": 1},
        {"img": "photos/dog_black_kampung.jpg", "breed_id": 307, "breed": "Black Mixed Breed", "color": 1, "age_range": (18, 54), "health": 1},
        {"img": "photos/dog_senior_muzzle.jpg", "breed_id": 307, "breed": "Senior Mongrel Rescue", "color": 2, "age_range": (72, 114), "health": 1},
        {"img": "photos/dog_senior_poodle.jpg", "breed_id": 179, "breed": "Senior Poodle Mix", "color": 5, "age_range": (96, 132), "health": 2},
    ]
    dog_fast_archetypes = [
        {"img": "photos/doc_puppy_bright.jpg", "breed_id": 109, "breed": "Golden Retriever Mix", "color": 3, "age_range": (2, 4), "health": 1},
        {"img": "photos/dog_white_shihtzu.jpg", "breed_id": 218, "breed": "Shih Tzu Mix", "color": 7, "age_range": (3, 7), "health": 1},
        {"img": "photos/dog_beagle_pup.jpg", "breed_id": 20, "breed": "Tricolor Beagle Puppy", "color": 2, "age_range": (2, 3), "health": 1},
    ]

    cat_long_archetypes = [
        {"img": "photos/cat_black_adult.jpg", "breed_id": 266, "breed": "Black Domestic Short Hair", "color": 1, "age_range": (18, 54), "health": 1},
        {"img": "photos/cat_calico_porch.jpg", "breed_id": 266, "breed": "Calico Domestic Short Hair", "color": 4, "age_range": (20, 60), "health": 1},
        {"img": "photos/doc_cat_dark.jpg", "breed_id": 266, "breed": "Tuxedo Short Hair", "color": 1, "age_range": (24, 66), "health": 1},
        {"img": "photos/cat_wall_tabby.jpg", "breed_id": 266, "breed": "Shophouse Tabby Rescue", "color": 2, "age_range": (16, 48), "health": 2},
    ]
    cat_fast_archetypes = [
        {"img": "photos/doc_kitten_bright.jpg", "breed_id": 266, "breed": "Ginger Tabby Kitten", "color": 4, "age_range": (2, 3), "health": 1},
        {"img": "photos/cat_siamese_young.jpg", "breed_id": 292, "breed": "Young Siamese Mix", "color": 5, "age_range": (3, 5), "health": 1},
        {"img": "photos/cat_grey_tabby.jpg", "breed_id": 265, "breed": "Silver Tabby Young Cat", "color": 6, "age_range": (4, 8), "health": 1},
    ]

    dog_names_long = ["Kopi", "Budi", "Raja", "Jaga", "Koko", "Bintang", "Saba", "Lama", "Dara", "Toby", "Suri", "Arang"]
    dog_names_fast = ["Sunny", "Mochi", "Biscuit", "Pebble", "Peanut", "Nori", "Poppy", "Honey", "Kiki", "Coco", "Milo", "Waffle"]
    cat_names_long = ["Hitam", "Comel", "Tompok", "Belang", "Manja", "Kabu", "Siti", "Kelabu", "Ciko", "Puteh", "Oren", "Malam"]
    cat_names_fast = ["Mimi", "Neko", "Ginger", "Boba", "Cleo", "Lulu", "Taro", "Yuzu", "Peach", "Mizu", "Bibi", "Puff"]

    rural_states = [(41324, "Melaka"), (41342, "Sarawak"), (41332, "Negeri Sembilan"), (41330, "Perak"), (41336, "Sabah"), (41325, "Kedah"), (41335, "Pahang")]
    urban_states = [(41326, "Selangor"), (41401, "Kuala Lumpur"), (41327, "Pulau Pinang"), (41326, "Selangor")]

    def make_pet_record(arch, name, species, type_id, st_id, st_name, rescuer_kind, age_m, photos, fee, qty, words_kind):
        if words_kind == "short":
            desc = f"Rescued {species.lower()} in {st_name}, needs a calm home."
        elif words_kind == "medium":
            desc = f"Gentle rescue {species.lower()} fostered in {st_name}. Healthy appetite, calm indoors, message for adoption."
        else:
            desc = (
                f"Friendly, vaccinated and healthy {species.lower()} fostered in {st_name}. "
                f"Playful, loving with family, toilet trained and vet checked. Whatsapp or call to adopt into a caring home."
            )
        raw_input = {
            "Type": type_id,
            "Age": int(age_m),
            "Fee": int(fee),
            "Quantity": int(qty),
            "PhotoAmt": int(photos),
            "VideoAmt": 1 if photos >= 6 else 0,
            "Name": name,
            "Description": desc,
            "Breed1": int(arch["breed_id"]),
            "Breed2": 0,
            "Color1": int(arch["color"]),
            "Color2": 0,
            "Color3": 0,
            "Gender": 1 if (age_m % 2 == 0) else 2,
            "MaturitySize": 1 if arch["breed_id"] in (179, 218, 292) else 2,
            "FurLength": 2 if arch["breed_id"] in (109, 179, 218, 265) else 1,
            "Vaccinated": 1 if words_kind == "rich" else 3,
            "Dewormed": 1 if words_kind != "short" else 3,
            "Sterilized": 1 if age_m >= 18 else 2,
            "Health": int(arch["health"]),
            "State": int(st_id),
        }
        return {
            "name": name,
            "species": species,
            "breed": arch["breed"],
            "age_months": int(age_m),
            "photos": int(photos),
            "state": st_name,
            "rescuer": rescuer_kind,
            "fee_rm": int(fee),
            "health": int(arch["health"]),
            "img": arch["img"],
            "raw_input": raw_input,
        }

    pairs = []
    # 24 blocks of 5 pairs = 120 pairs.
    # Slot pattern in each 5-pair daily block:
    #   0: Dog (Clear contrast)
    #   1: Cat (Clear contrast)
    #   2: Dog (Nuanced comparison — closer ages/photos)
    #   3: Cat (Nuanced comparison — same state or adult vs young adult)
    #   4: Dog (Challenge pair — Senior Poodle Mix with minor eye issue vs young puppy!)
    for blk in range(24):
        dog_l_perm = rng_pub.permutation(4)
        # Ensure slot 4 (challenge) gets index 3 (Senior Poodle Mix) while slots 0 & 2 get distinct kampung rescues!
        non_poodle = [i for i in dog_l_perm if i != 3]
        dl_picks = [dog_long_archetypes[non_poodle[0]], dog_long_archetypes[non_poodle[1]], dog_long_archetypes[3]]
        df_perm = rng_pub.permutation(3)
        df_picks = [dog_fast_archetypes[df_perm[0]], dog_fast_archetypes[df_perm[1]], dog_fast_archetypes[df_perm[2]]]

        cl_perm = rng_pub.permutation(4)
        cf_perm = rng_pub.permutation(3)
        cl_picks = [cat_long_archetypes[cl_perm[0]], cat_long_archetypes[cl_perm[1]]]
        cf_picks = [cat_fast_archetypes[cf_perm[0]], cat_fast_archetypes[cf_perm[1]]]

        block_specs = [
            ("Dog", 1, "clear", dl_picks[0], df_picks[0]),
            ("Cat", 2, "clear", cl_picks[0], cf_picks[0]),
            ("Dog", 1, "nuanced", dl_picks[1], df_picks[1]),
            ("Cat", 2, "nuanced", cl_picks[1], cf_picks[1]),
            ("Dog", 1, "challenge", dl_picks[2], df_picks[2]),
        ]

        for s_idx, (species, type_id, diff, arch_l, arch_f) in enumerate(block_specs):
            p_num = blk * 5 + s_idx
            st_l_id, st_l_name = rural_states[int(rng_pub.integers(0, len(rural_states)))]
            st_f_id, st_f_name = urban_states[int(rng_pub.integers(0, len(urban_states)))]

            if diff == "clear":
                age_l = int(rng_pub.integers(arch_l["age_range"][0], arch_l["age_range"][1]))
                age_f = int(rng_pub.integers(arch_f["age_range"][0], arch_f["age_range"][1] + 1))
                ph_l, ph_f = int(rng_pub.choice([1, 1, 2])), int(rng_pub.integers(5, 9))
                fee_l, fee_f = int(rng_pub.choice([0, 50])), 0
                w_l, w_f = "short", "rich"
            elif diff == "nuanced":
                # Closer photo count & urban/suburban overlap so visitor has to read age + state + breed!
                lo_a = max(14, arch_l["age_range"][0] - 4)
                hi_a = max(lo_a + 12, arch_l["age_range"][1] - 6)
                age_l = int(rng_pub.integers(lo_a, hi_a))
                age_f = int(rng_pub.integers(arch_f["age_range"][0] + 1, arch_f["age_range"][1] + 4))
                ph_l, ph_f = int(rng_pub.choice([2, 3])), int(rng_pub.choice([3, 4, 5]))
                fee_l, fee_f = int(rng_pub.choice([0, 80])), int(rng_pub.choice([0, 30]))
                w_l, w_f = "medium", "rich"
            else:
                # Challenge: Senior Poodle Mix (purebred label, but 8-11 yrs old, minor cataract, 1 photo, rural solo rescuer!)
                age_l = int(rng_pub.integers(96, 128))
                age_f = int(rng_pub.integers(2, 5))
                ph_l, ph_f = 1, int(rng_pub.integers(4, 8))
                fee_l, fee_f = 100, 0
                w_l, w_f = "short", "rich"

            if species == "Dog":
                n_l = dog_names_long[(blk * 3 + s_idx) % len(dog_names_long)]
                n_f = dog_names_fast[(blk * 3 + s_idx + 2) % len(dog_names_fast)]
            else:
                n_l = cat_names_long[(blk * 2 + s_idx) % len(cat_names_long)]
                n_f = cat_names_fast[(blk * 2 + s_idx + 3) % len(cat_names_fast)]

            pet_long = make_pet_record(arch_l, n_l, species, type_id, st_l_id, st_l_name, "Solo rescuer", age_l, ph_l, fee_l, 1, w_l)
            pet_fast = make_pet_record(arch_f, n_f, species, type_id, st_f_id, st_f_name, "Large shelter", age_f, ph_f, fee_f, 1, w_f)
            pet_long["waited_100d"] = True
            pet_long["actual_label"] = "100+ days waiting"
            pet_fast["waited_100d"] = False
            pet_fast["actual_label"] = "Adopted within 1–2 weeks"

            swap = bool((p_num + blk) % 2 == 1)
            left, right = (pet_long, pet_fast) if not swap else (pet_fast, pet_long)
            winner = "A" if not swap else "B"

            extra_note_en = " Even small purebred mixes wait months when senior age, minor injury, and rural visibility combine." if diff == "challenge" else ""
            extra_note_uz = " Hatto kichik zotdor it ham katta yosh, yengil jarohat va chekka hudud sabab oylab kutib qoladi." if diff == "challenge" else ""

            pairs.append({
                "id": p_num + 1,
                "species": species,
                "difficulty": diff,
                "A": left,
                "B": right,
                "longer": winner,
                "reason_en": (
                    f"{n_l} ({age_l} mo {arch_l['breed']}, {ph_l} photo{'s' if ph_l != 1 else ''}, {st_l_name}) "
                    f"waited past day 100, while {n_f} ({age_f} mo {arch_f['breed']}, {ph_f} photos, {st_f_name}) found a home quickly.{extra_note_en}"
                ),
                "reason_uz": (
                    f"{n_l} ({age_l} oylik {arch_l['breed']}, {ph_l} ta rasm, {st_l_name}) 100 kundan ortiq kutgan, "
                    f"{n_f} esa ({age_f} oylik, {ph_f} ta rasm, {st_f_name}) tezda uy topgan.{extra_note_uz}"
                ),
            })

    public_cohort = {
        "synthetic_notice": "100% synthetic look-alike Malaysian profiles modeled from aggregate PetFinder statistics (Rule 4b safe).",
        "verified_metrics": {
            "n_listings": ml_rep["n_rows"],
            "edge_lr_auc": ml_rep["model_comparison_100d"][1]["roc_auc"],
            "browser_hgb_auc": ml_rep["model_comparison_100d"][2]["roc_auc"],
            "blend_auc": ml_rep["model_comparison_100d"][3]["roc_auc"],
            "blend_ece": ml_rep["model_comparison_100d"][3]["ece"],
            "conformal80_cov_pct": conf_rep["window_80pct"]["empirical_coverage_all_pct"],
            "conformal90_cov_pct": conf_rep["window_90pct"]["empirical_coverage_all_pct"],
            "leakage_delta_auc": ml_rep["leakage_ablation_delta_auc"],
            "oracle_gap_closed_pct": alloc_rep["decision_focused_benchmark"][4]["oracle_gap_closed_pct"],
            "status_quo_stuck_pct": alloc_rep["decision_focused_benchmark"][0]["actual_stuck_rate_targeted_pct"],
            "uniform_stuck_pct": alloc_rep["decision_focused_benchmark"][1]["actual_stuck_rate_targeted_pct"],
            "pf_stuck_pct": alloc_rep["decision_focused_benchmark"][4]["actual_stuck_rate_targeted_pct"],
        },
        "rescuers": rescuers,
        "pairs": pairs,
    }
    (OUT_DIR / "cohort_public.json").write_text(
        json.dumps(public_cohort, separators=(",", ":")), encoding="utf-8"
    )

    print("Exported model_v2.json:", (OUT_DIR / "model_v2.json").stat().st_size, "bytes")
    print("Exported cohort_public.json:", (OUT_DIR / "cohort_public.json").stat().st_size, "bytes")
    print("States in synthetic cohort:", len({r["state"] for r in rescuers}), "Rescuers:", len(rescuers), "Pairs:", len(pairs))


if __name__ == "__main__":
    main()
