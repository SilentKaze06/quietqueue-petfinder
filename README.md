# QuietQueue — Fund the Pets Nobody Sees

*Leak-free discrete-time survival ML, shortest conformal wait windows, and scale-invariant fair micro-fundraising for overlooked Malaysian solo rescuers — running on static edge files at RM 0 server and AI cost.*

- **Live Web App:** [https://quietqueue-demo.pages.dev](https://quietqueue-demo.pages.dev)
- **1-Line PetFinder.my Listing Add-On:** [https://quietqueue-demo.pages.dev/widget](https://quietqueue-demo.pages.dev/widget)
- **Walkthrough Video (YouTube):** [https://www.youtube.com/watch?v=WDhV5T4uPxA](https://www.youtube.com/watch?v=WDhV5T4uPxA)
- **Public Kaggle Notebook:** [https://www.kaggle.com/code/dosjannazirbayev/quietqueue-fund-the-pets-nobody-sees](https://www.kaggle.com/code/dosjannazirbayev/quietqueue-fund-the-pets-nobody-sees)
- **Competition:** [PetFinder.my — AI Fur Good (Kaggle Hackathon)](https://www.kaggle.com/competitions/petfinder-ai-fur-good)

---

## Why QuietQueue Exists

In the historical PetFinder.my dataset (`14,993` listings across `5,595` rescuers and `14` Malaysian states), **`67.6%` of rescuers posted only a single animal**, and **`43.67%` of their pets waited `100+` days** without recorded adoption — **2.45× worse** than large shelters with `20+` listings (`17.82%`). A passive *"Donate Now"* button rarely reaches these one-pet volunteers.

QuietQueue turns everyday pet-lover browsing and local veterinary/pet-brand CSR sponsorships into targeted monthly food and vet care grants for overlooked rescuers, while costing **RM 0.00/month** to host and run.

---

## What Powers QuietQueue

1. **Leak-Free 75-Tree Monotone Browser Survival HGB (`src/ml_v2/`):**
   - Cross-validated via strict **5-fold `StratifiedGroupKFold(RescuerID)`** (zero future-listing leakage): **`0.7498` ROC-AUC** right inside browser JavaScript (`131 KB` JSON, `< 1.7e-6` Python-to-JS parity error) and **`0.7556` ROC-AUC** in the full survival blend across `P(wait > 7d)`, `P(wait > 30d)`, and `P(wait >= 100d)`.
   - Enforces strict tree monotonicity across age, photo count, video presence, story richness, and injury severity so the live UI never produces counter-intuitive advice.
   - Outputs **Shortest (Minimum-Width HPD) Interval-Censored Split-Conformal Survival Windows** with exact **`80.0%` (`90.0%`)** empirical out-of-fold coverage (`~3–23 days` for fast puppies vs `~94–117 days` for high-risk adult rescues).
2. **Two-Layer Confounding & Causal Audit:**
   - Proves age-stratified **Simpson's Paradox** on vaccination (`7m+` unvaccinated adults wait longer) and **within-rescuer fixed-effects** showing why extra photos (`-7.9 pp` across rescuers → `-1.3 pp` within the same rescuer, `95% CI` crosses `0`) correlate with rescuer resources rather than acting as a magic causal fix.
3. **Scale-Invariant Concave Proportional Fairness Allocator (KKT Bisection):**
   - Solves $\max_{0 \le x_i \le u_i} \sum_i w_i \log(1 + x_i / b_i)$ s.t. $\sum_i x_i = F$ in $O(N)$ time inside the browser: more than doubles funds reaching truly `100+` day waiting pets (**`58.3%`** vs **`28.0%`** by listing volume, closing **`43.8%`** of the Perfect-Hindsight Oracle gap across all **`14 / 14` Malaysian states**) with **`< 1e-9` share drift** from `RM 100` to `RM 100,000`.
4. **1-Line PetFinder.my Add-On (`widget.html`), 5-Rule Anti-Bot Shield & Malaysian Payment Rails:**
   - Embeds below high-traffic puppy listings to channel excess visitor attention into zero-fee **DuitNow QR** (`RM 0.00` charity QR tier vs `RM 1.35` flat Billplz FPX fee) micro-gifts, paired with a `RM 0.05`/check CSR daily check protected by a 5-rule client-side behavioral bot filter.

---

## Repository Structure

| Path | Description |
|---|---|
| `dist-public/` | Production zero-backend web application & 1-line `widget.html` add-on (`100%` synthetic profiles + original documentary & CC0 photography; Rule 4b compliant) |
| `src/ml_v2/` | Leak-free survival training, KKT proportional-fairness benchmark, browser tree exporter, and Node.js parity/monotonicity test suite |
| `notebook/` | End-to-end reproducible Kaggle Notebook (`quietqueue-notebook.ipynb`) |
| `reports/ml_v2/` | Verified aggregate evaluation reports and validation figures |
| `submission/WRITEUP.md` | Competition writeup (≤ 1,500 words) |

---

## Reproduce Locally

```bash
pip install -r requirements.txt
python src/ml_v2/train_survival_ml.py
python src/ml_v2/fair_allocator.py
python src/ml_v2/export_browser_bundle.py
node src/ml_v2/browser_bundle/verify_parity.js
```

*(Place the Kaggle `petfinder-adoption-prediction` CSVs under `data/` to re-run training from scratch; no raw competition data is stored in this repository.)*

## License

- **Code:** [Apache License 2.0](./LICENSE)
- **Documentation & Writeup Text:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
