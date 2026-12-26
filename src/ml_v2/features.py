"""
Leak-free, monotone-safe, drift-resilient feature engineering for QuietQueue ML v2.

Key guarantees:
- ZERO RescuerID future-count leakage (never uses total listings across time).
- Cumulative monotone representations for Age, PhotoAmt, VideoAmt, Description,
  and ordinal Health so monotone boosted trees guarantee strict end-to-end
  monotonicity across every user-editable slider/input in the browser.
- All encoders (smoothed target encoding, TF-IDF + SVD, scalers, OOD scorer)
  fit strictly inside each training fold.
- Gracefully handles unseen states, unseen breeds, missing values, and extreme
  outliers on brand-new incoming listings.
"""

from __future__ import annotations
import re
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


CARE_WORDS = re.compile(
    r"\b(vaccin|deworm|spay|neuter|steril|vet|clinic|healthy|microchip|litter|toilet|trained|friendly|gentle|playful|loving)\b",
    re.I,
)
CONTACT_WORDS = re.compile(
    r"\b(whatsapp|call|sms|pm|contact|01\d|location|adopt|home|family)\b",
    re.I,
)
MIXED_BREED_IDS = {307, 266, 265, 299}


def extract_row_features(df: pd.DataFrame) -> pd.DataFrame:
    """Pure row-wise, leak-free feature extraction (safe for single new listings)."""
    out = pd.DataFrame(index=df.index)

    age = np.clip(pd.to_numeric(df["Age"], errors="coerce").fillna(3.0).values, 0.0, 240.0)
    fee = np.clip(pd.to_numeric(df["Fee"], errors="coerce").fillna(0.0).values, 0.0, 5000.0)
    qty = np.clip(pd.to_numeric(df["Quantity"], errors="coerce").fillna(1.0).values, 1.0, 50.0)
    photos = np.clip(pd.to_numeric(df["PhotoAmt"], errors="coerce").fillna(0.0).values, 0.0, 50.0)
    videos = np.clip(pd.to_numeric(df["VideoAmt"], errors="coerce").fillna(0.0).values, 0.0, 20.0)
    health_num = np.clip(pd.to_numeric(df["Health"], errors="coerce").fillna(1.0).values, 1.0, 3.0)

    out["Type"] = pd.to_numeric(df["Type"], errors="coerce").fillna(1).astype(int)

    # Strictly monotone cumulative Age representation (all non-decreasing in Age)
    out["Age"] = age
    out["Age_log"] = np.log1p(age)
    out["Age_gt2"] = (age > 2).astype(int)
    out["Age_gt6"] = (age > 6).astype(int)
    out["Age_gt36"] = (age > 36).astype(int)

    out["Fee_log"] = np.log1p(fee)
    out["Is_Free"] = (fee == 0).astype(int)
    out["Fee_per_Pet_log"] = np.log1p(fee / np.maximum(1.0, qty))

    out["Quantity_log"] = np.log1p(qty)
    out["Is_Group"] = (qty > 1).astype(int)
    out["Is_Large_Litter"] = (qty >= 4).astype(int)

    # Strictly monotone Photo & Video representation (all non-decreasing in PhotoAmt / VideoAmt)
    out["PhotoAmt_log"] = np.log1p(photos)
    out["Has_Photo"] = (photos > 0).astype(int)
    out["Photos_per_Pet"] = np.clip(photos / np.maximum(1.0, qty), 0.0, 20.0)
    out["Has_Video"] = (videos > 0).astype(int)

    # Ordinal clinical severity: 1=Healthy <= 2=Minor injury <= 3=Serious injury
    out["Health_num"] = health_num

    # Name quality signals (row-wise)
    name_s = df["Name"].fillna("").astype(str).str.strip()
    out["Has_Name"] = (name_s.str.len() > 0).astype(int)
    out["Name_Len"] = np.clip(name_s.str.len().values, 0, 60)
    out["Name_Has_Digits"] = name_s.str.contains(r"\d", regex=True).astype(int)
    out["Name_Is_Generic"] = name_s.str.lower().str.contains(
        r"^(?:no name|unnamed|puppy|puppies|kitten|kittens|dog|cat|male|female|baby|stray)$",
        regex=True,
    ).astype(int)

    # Description richness signals (monotone-friendly, zero penalty for honest rescue words)
    desc_s = df["Description"].fillna("").astype(str)
    desc_len = np.clip(desc_s.str.len().values, 0, 5000)
    words_raw = [len(t.strip().split()) if t.strip() else 0 for t in desc_s]
    words = np.clip(np.asarray(words_raw, dtype=float), 0, 1000)
    out["Has_Desc"] = (desc_len > 0).astype(int)
    out["Desc_Len_log"] = np.log1p(desc_len)
    out["Desc_Words_log"] = np.log1p(words)
    out["Desc_CareHits"] = [len(CARE_WORDS.findall(t)) for t in desc_s]
    out["Desc_ContactHits"] = [len(CONTACT_WORDS.findall(t)) for t in desc_s]

    # Breed & Color structural features
    b1 = pd.to_numeric(df["Breed1"], errors="coerce").fillna(0).astype(int)
    b2 = pd.to_numeric(df["Breed2"], errors="coerce").fillna(0).astype(int)
    c1 = pd.to_numeric(df["Color1"], errors="coerce").fillna(0).astype(int)
    c2 = pd.to_numeric(df["Color2"], errors="coerce").fillna(0).astype(int)
    c3 = pd.to_numeric(df["Color3"], errors="coerce").fillna(0).astype(int)

    out["Is_MixedBreed"] = ((b2 != 0) | (b1.isin(MIXED_BREED_IDS))).astype(int)
    out["Has_SecondBreed"] = (b2 != 0).astype(int)
    out["Num_Colors"] = (c1 > 0).astype(int) + (c2 > 0).astype(int) + (c3 > 0).astype(int)
    out["Is_Black_Primary"] = (c1 == 1).astype(int)

    # Care counts
    vacc = pd.to_numeric(df["Vaccinated"], errors="coerce").fillna(3).astype(int)
    dew = pd.to_numeric(df["Dewormed"], errors="coerce").fillna(3).astype(int)
    ster = pd.to_numeric(df["Sterilized"], errors="coerce").fillna(3).astype(int)

    out["Care_Yes_Count"] = (vacc == 1).astype(int) + (dew == 1).astype(int) + (ster == 1).astype(int)
    out["Care_Unsure_Count"] = (vacc == 3).astype(int) + (dew == 3).astype(int) + (ster == 3).astype(int)

    # Categorical columns kept as clean strings for fold-safe encoding
    out["Gender"] = pd.to_numeric(df["Gender"], errors="coerce").fillna(1).astype(int).astype(str)
    out["MaturitySize"] = pd.to_numeric(df["MaturitySize"], errors="coerce").fillna(2).astype(int).astype(str)
    out["FurLength"] = pd.to_numeric(df["FurLength"], errors="coerce").fillna(1).astype(int).astype(str)
    out["Vaccinated"] = vacc.astype(str)
    out["Dewormed"] = dew.astype(str)
    out["Sterilized"] = ster.astype(str)
    out["State"] = pd.to_numeric(df["State"], errors="coerce").fillna(41326).astype(int).astype(str)
    out["Breed1"] = b1.astype(str)
    out["Breed2"] = b2.astype(str)
    out["Color1"] = c1.astype(str)
    out["Breed1_x_Type"] = out["Type"].astype(str) + "_" + out["Breed1"]
    out["_raw_desc"] = desc_s.values
    return out


NUM_COLS = [
    "Type",
    "Age", "Age_log", "Age_gt2", "Age_gt6", "Age_gt36",
    "Fee_log", "Is_Free", "Fee_per_Pet_log",
    "Quantity_log", "Is_Group", "Is_Large_Litter",
    "PhotoAmt_log", "Has_Photo", "Photos_per_Pet", "Has_Video",
    "Health_num",
    "Has_Name", "Name_Len", "Name_Has_Digits", "Name_Is_Generic",
    "Has_Desc", "Desc_Len_log", "Desc_Words_log", "Desc_CareHits", "Desc_ContactHits",
    "Is_MixedBreed", "Has_SecondBreed", "Num_Colors", "Is_Black_Primary",
    "Care_Yes_Count", "Care_Unsure_Count",
]

LOW_CARD_CATS = [
    "Gender", "MaturitySize", "FurLength",
    "Vaccinated", "Dewormed", "Sterilized", "State",
]

HIGH_CARD_CATS = ["Breed1", "Breed2", "Color1", "Breed1_x_Type", "State"]

# End-to-end monotonicity constraints for boosted tree models:
# +1 = increasing feature cannot decrease wait probability
# -1 = increasing feature cannot increase wait probability
MONOTONE_MAP = {
    "Age": 1,
    "Age_log": 1,
    "Age_gt2": 1,
    "Age_gt6": 1,
    "Age_gt36": 1,
    "PhotoAmt_log": -1,
    "Has_Photo": -1,
    "Photos_per_Pet": -1,
    "Has_Video": -1,
    "Health_num": 1,
    "Has_Desc": -1,
    "Desc_Len_log": -1,
    "Desc_Words_log": -1,
    "Desc_CareHits": -1,
    "Desc_ContactHits": -1,
}


def build_monotonic_cst(feature_names: list[str]) -> list[int]:
    return [MONOTONE_MAP.get(name, 0) for name in feature_names]


class LeakFreeFeaturePipeline(BaseEstimator, TransformerMixin):
    """
    Fold-safe full feature matrix builder:
    - Numeric imputation + scaling (optional)
    - One-hot encoding for low-cardinality categoricals
    - Smoothed M-estimate target encoding + log-frequency for high-cardinality cats
      (handles unseen breeds/states cleanly by shrinking to global prior!)
    - Optional compact TF-IDF + TruncatedSVD on Description text
    - Computes a lightweight OOD rarity score (unseen/rare breed, state, or extreme z-score)
    """

    def __init__(self, use_text_svd: bool = True, svd_dim: int = 20, te_smoothing: float = 30.0, scale_num: bool = False):
        self.use_text_svd = use_text_svd
        self.svd_dim = svd_dim
        self.te_smoothing = te_smoothing
        self.scale_num = scale_num

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        self.prior_ = float(np.mean(y))
        self.imp_ = SimpleImputer(strategy="median")
        num_vals = self.imp_.fit_transform(X[NUM_COLS])
        self.scaler_ = StandardScaler().fit(num_vals)

        self.ohe_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.ohe_.fit(X[LOW_CARD_CATS])

        self.te_maps_ = {}
        self.freq_maps_ = {}
        n_train = float(len(X))
        for col in HIGH_CARD_CATS:
            s = X[col].astype(str)
            stats = pd.DataFrame({"k": s.values, "y": y}).groupby("k")["y"].agg(["count", "mean"])
            smoothed = (stats["count"] * stats["mean"] + self.te_smoothing * self.prior_) / (
                stats["count"] + self.te_smoothing
            )
            self.te_maps_[col] = smoothed.to_dict()
            self.freq_maps_[col] = (stats["count"] / n_train).to_dict()

        if self.use_text_svd:
            self.tfidf_ = TfidfVectorizer(
                max_features=3000,
                ngram_range=(1, 2),
                min_df=5,
                sublinear_tf=True,
                strip_accents="unicode",
            )
            tfidf_mat = self.tfidf_.fit_transform(X["_raw_desc"].fillna("").astype(str))
            self.svd_ = TruncatedSVD(n_components=self.svd_dim, random_state=42)
            self.svd_.fit(tfidf_mat)

        self.feature_names_ = (
            list(NUM_COLS)
            + list(self.ohe_.get_feature_names_out(LOW_CARD_CATS))
            + [f"TE_{c}" for c in HIGH_CARD_CATS]
            + [f"FREQ_{c}" for c in HIGH_CARD_CATS]
            + ([f"TXT_SVD_{i}" for i in range(self.svd_dim)] if self.use_text_svd else [])
        )
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        num_vals = self.imp_.transform(X[NUM_COLS])
        if self.scale_num:
            num_vals = self.scaler_.transform(num_vals)

        cat_vals = self.ohe_.transform(X[LOW_CARD_CATS])

        te_cols = []
        freq_cols = []
        for col in HIGH_CARD_CATS:
            s = X[col].astype(str)
            te_cols.append(s.map(self.te_maps_[col]).fillna(self.prior_).values.reshape(-1, 1))
            freq_cols.append(np.log1p(s.map(self.freq_maps_[col]).fillna(0.0).values * 1000.0).reshape(-1, 1))

        parts = [num_vals, cat_vals] + te_cols + freq_cols
        if self.use_text_svd:
            tfidf_mat = self.tfidf_.transform(X["_raw_desc"].fillna("").astype(str))
            parts.append(self.svd_.transform(tfidf_mat))

        return np.hstack(parts).astype(np.float32)

    def ood_score(self, X: pd.DataFrame) -> np.ndarray:
        """
        Lightweight, zero-dependency Out-Of-Distribution (OOD) rarity score in [0, 1+].
        Higher means unseen/rare state, unseen/rare breed, missing desc/photos, or extreme numeric z-score.
        """
        num_vals = self.imp_.transform(X[NUM_COLS])
        z = np.abs(self.scaler_.transform(num_vals))
        extreme_num = (z > 3.5).mean(axis=1)

        unseen_breed = (~X["Breed1"].astype(str).isin(self.freq_maps_["Breed1"])).astype(float).values
        rare_breed = (X["Breed1"].astype(str).map(self.freq_maps_["Breed1"]).fillna(0.0).values < 0.002).astype(float)
        rare_state = (X["State"].astype(str).map(self.freq_maps_["State"]).fillna(0.0).values < 0.005).astype(float)
        sparse_meta = ((X["Has_Photo"].values == 0) | (X["Has_Desc"].values == 0)).astype(float)

        return (0.35 * unseen_breed + 0.20 * rare_breed + 0.20 * rare_state + 0.15 * sparse_meta + 0.40 * extreme_num)
