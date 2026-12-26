# QuietQueue: Fund the Pets Nobody Sees

*Leak-free survival modeling, calibrated conformal wait windows, and scale-invariant fair micro-fundraising for overlooked Malaysian solo rescuers — running on static edge files with an RM 0 server and AI bill.*

**Tracks:** Main Track · Budget Deployment Award · Community Engagement Award · Premium Feature Award

- **Live Web App:** https://quietqueue-demo.pages.dev
- **1-Line PetFinder.my Add-On:** https://quietqueue-demo.pages.dev/widget
- **Walkthrough Video (YouTube):** https://www.youtube.com/watch?v=WDhV5T4uPxA
- **Public Kaggle Notebook:** https://www.kaggle.com/code/dosjannazirbayev/quietqueue-fund-the-pets-nobody-sees
- **Open-Source Code (Apache 2.0):** https://github.com/SilentKaze06/quietqueue-petfinder

---

## 1. The Problem: Why a Plain "Donate" Button Misses Solo Rescuers

Most PetFinder.my rescuers are independent volunteers paying for food, deworming, and boarding out of pocket. Across `14,993` historical Malaysian listings (`5,595` rescuers across `14` states), **`67.6%` of rescuers posted only one pet**, and **`43.67%` of their animals waited `100+` days** without recorded adoption — more than double the **`17.82%`** rate at large shelters (`20+` listings).

Large shelters have brand recognition, social feeds, and donor lists. Solo rescuers in Melaka, Perak, or Sarawak have none — and animal charities cannot afford cloud GPU servers or LLM API wrappers that burn more cash each month than they raise.

---

## 2. What We Built

QuietQueue is a zero-backend fundraising web app paired with a **one-line embeddable PetFinder.my listing add-on (`widget.html`)**. Feature extraction, 75-tree survival inference, counterfactual attribution, 5-rule bot filtering, KKT optimization, and ISO-18004 QR generation all execute inside the visitor's browser.

1. **Sponsored Daily Photo Check (`RM 0.05` / verified check):** Visitors compare two same-species profiles across three difficulty tiers (*clear*, *nuanced*, and *counter-stereotypical senior*) to spot which pet waited past day 100. Our browser model scores both listings live, tracks human vs. model accuracy, and highlights top wait drivers. Answers passing our 5-rule behavioral bot filter unlock `RM 0.05` from a capped CSR pool.
2. **Scale-Invariant Monthly Fund Ledger:** Instead of letting listing volume dominate, a strictly concave proportional-fairness solver allocates any monthly pool smoothly from `RM 100` to `RM 100,000` across all `14` Malaysian states.
3. **Inline-Sentence Survival Estimator:** Editing any detail in a plain-English sentence (*age, breed, state, photo count, health, vaccination, sterilization, fee, or story*) updates `7d`, `30d`, and `100+d` survival curves in `< 1 ms` with an out-of-fold calibrated **80% shortest conformal wait window**, and pins the pet into row `01` of the live ledger.
4. **1-Line PetFinder.my Add-On & CSR Calculator:** Most visitors browse popular puppies and kittens (`< 25%` long-wait risk). Embedded via one `<iframe>`, `widget.html` turns high-traffic puppy visits into zero-fee DuitNow QR micro-sponsorships for waiting seniors, paired with a monthly CSR cap calculator for Malaysian vet clinics and pet shops.

**Real vs. simulated:** Our 75-tree monotone survival model, conformal windows, KKT allocator, 5-rule bot shield, Malaysian gateway fee math, and scannable QR encoder are 100% real and verified end-to-end. Per Rule 4b, public profiles (`120` rescuers, `120` pairs across `16` unique documentary/CC0 photos), CSR payouts, and DuitNow checkouts are simulated locally with zero raw competition rows redistributed.

---

## 3. Who Pays, Payment Rails & How Money Reaches Rescuers

- **Everyday pet lovers** give micro-donations (`RM 5`–`RM 50`) while browsing puppy listings or completing the Daily Check.
- **Malaysian vet clinics & pet shops** sponsor capped monthly CSR batches (e.g., `RM 300/month` = `6,000` bot-filtered pet-lover checks at `RM 0.05`, or `RM 50` CPM for verified attention — `100%` routed to the rescue pool).
- **Local payment rails shaped checkout:** Standard Billplz FPX online banking charges a flat **`RM 1.35`** (`RM 1.25 + 8% SST`), taking **`27.0%` of an `RM 5` gift**. PayNet's charity/micro-merchant **DuitNow QR** tier costs **`RM 0.00`** (`1.62%` on commercial e-wallets). QuietQueue surfaces this fee gap upfront, defaults small gifts to DuitNow QR, previews the top four recipient rescuers before payment, and exports an audit CSV receipt.
- **Monthly disbursement:** At month-end, PetFinder.my runs the deterministic KKT split over KYC-verified active rescuers and sends food/vet micro-grants (`~RM 60` = 30 days of dry food) via DuitNow/bank transfer.

---

## 4. Data Science, Monotone Survival ML & Confounding Audit

We model all five `AdoptionSpeed` buckets via discrete-time survival thresholds — $P(T > 7\text{d})$, $P(T > 30\text{d})$, and $P(T \ge 100\text{d})$ — under strict **5-fold `StratifiedGroupKFold(RescuerID)`**. Every imputer, one-hot encoder, smoothed M-estimate target encoder (`Breed`, `Color`, `State`), TF-IDF SVD, and OOD scorer fits strictly inside each training fold on unseen rescuers.

| Model (5-Fold Group CV on Unseen Rescuers) | `P(100+d)` ROC-AUC (95% Cluster CI) | PR-AUC | Brier | ECE |
|---|---:|---:|---:|---:|
| Naive Base-Rate | `0.5000` | `0.2797` | `0.2016` | `0.0000` |
| Edge Logistic Regression v2 (Leak-Free) | `0.7449` (`0.736–0.752`) | `0.5322` | `0.1701` | `0.0079` |
| **Browser Monotone HGB v2 (75 Trees in JS)** | **`0.7498`** (`0.742–0.758`) | **`0.5360`** | **`0.1687`** | **`0.0115`** |
| **Full Offline Survival Blend v2 (Leak-Free)** | **`0.7556`** (`0.748–0.764`) | **`0.5450`** | **`0.1672`** | **`0.0114`** |
| *[Ablation — Leaky]* HGB + Total Rescuer Posts | *`0.7662`* (`0.759–0.775`) | *`0.5545`* | *`0.1647`* | *`0.0129`* |

- **Zero future-count leakage:** Including a rescuer's total dataset listings leaks future activity (`+0.0106` artificial AUC) and mis-scores new volunteers. Our row-wise v2 export packs `225` monotone trees into `134 KB` JSON with `< 1.7e-6` Python-to-JS parity error across 100 test vectors.
- **Monotonicity & Shortest Conformal Windows:** Enforcing `monotonic_cst` on cumulative age (`+1`), photo/video counts (`-1`), description richness (`-1`), and injury severity (`+1`) prevents counter-intuitive score flips. Inverting piecewise survival $S(t)$ for the **Shortest (HPD) Interval-Censored Split-Conformal Window** reaches **`80.00%` (`90.01%`)** empirical OOF coverage — separating young puppies (`~3–23d`) from high-risk rescues (`~94–117d`).
- **Confounding checks reshaped our UX:**
  1. *Vaccination Simpson's paradox:* Pooled data makes vaccinated pets look slower (`32.1%` vs `23.2%`) because puppies/kittens (`median age = 2m`) are unvaccinated; inside every adult band (`7m+`), unvaccinated pets wait longer (`49.1%` vs `42.3%` in `13–36m`).
  2. *Within-rescuer fixed effects:* Pooled `4+` photos correlate with `-7.93 pp` lower `100+d` wait, but comparing listings **by the same rescuer** shrinks the gap to **`-1.26 pp` (`95% CI: -3.46 to +0.93`, crossing zero)**, while `Sterilized=Yes` (`+10.31 pp`) reflects older street-rescue intake. QuietQueue therefore avoids false causal tips and routes funds to low-visibility listings.

---

## 5. Scale-Invariant Fair Allocation vs. Status Quo

Hard dollar caps fail when a fund scales from `RM 500` to `RM 50,000`. We solve $\max_{0 \le x_i \le u_i} \sum_i w_i \log(1 + x_i / b_i)$ s.t. $\sum_i x_i = F$ via 80-step $O(N)$ KKT bisection (`max share drift = 6.8e-10` across `RM 100..100,000`):

| Monthly Policy (`5,595` Rescuers, OOF Truth) | Dollars to Real `100+d` Pets | Oracle Gap Closed | Solo Share | States |
|---|---:|---:|---:|---:|
| Status Quo (By Listing Volume) | `27.99%` | `0.0%` | `25.2%` | `10 / 14` |
| Uniform (Equal per Rescuer) | `38.90%` | `15.8%` | `67.6%` | `14 / 14` |
| **QuietQueue PF + Browser HGB** | **`57.71%`** | **`43.0%`** | **`64.1%`** | **`14 / 14`** |
| **QuietQueue PF + Survival Blend** | **`58.26%`** | **`43.8%`** | **`64.0%`** | **`14 / 14`** |
| Perfect-Hindsight Oracle | `97.09%` | `100.0%` | `72.6%` | `14 / 14` |

---

## 6. Anti-Bot Shield & Unit Economics per 1,000 MAU

Our **5-rule bot shield** checks trusted DOM events, `>= 1.5s` reading time, `>= 2` physical pointer/touch/key gestures, cadence variance (`CV >= 0.12`), `< 6` same-side streaks, and a `5/day` cap. Fast scripts and zero-motion bots unlock **`0.0%`**; fixed-cadence bots stop after `3` checks; human-mimic bots cap at **`RM 0.25/day`**.

Across a **100,000-trial Monte Carlo model** per `1,000` monthly active users (`1.6%` nonprofit donor conversion ceiling, `RM 5–50` gifts, `85%` DuitNow QR / `15%` FPX, `1–8` verified CSR checks/user):

| Monthly Cashflow per 1,000 MAU | Low (`P10`) | Median (`P50`) | High (`P90`) |
|---|---:|---:|---:|
| Direct micro-gifts (net of fees) | `RM 52` | `RM 117` | `RM 270` |
| CSR daily-check sponsor pool | `RM 69` | `RM 148` | `RM 264` |
| **Hosting & ML inference cost** | **`RM 0`** | **`RM 0`** | **`RM 0`** |
| **Net monthly funds to rescuers** | **`RM 139`** | **`RM 277`** | **`RM 519`** |

At median (`RM 277/month` per `1,000` MAU), every `1,000` visitors fund **`~4.6` thirty-day food grants (`RM 60/pet`)**, while production check logs (`~115` req/day) fit `850×` inside Cloudflare Workers' free tier.

---

## 7. Limitations & Pilot Plan

- `AdoptionSpeed = 4` is right-censored at `100` days on a historical snapshot; production requires retraining on live timestamped PetFinder.my logs and rescuer KYC.
- Offline metrics prove *targeting efficiency*, not causal adoption speedup; we propose an **8-week randomized A/B pilot** embedding `widget.html` on `20%` of PetFinder.my listings with an `RM 500/month` vet CSR pool to measure live DuitNow conversion and 90-day adoption survival.
