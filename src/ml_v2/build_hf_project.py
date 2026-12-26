"""
Build a 1920x1080 30fps HyperFrames project in video/hf-demo/ from:
- video/build/scenes_meta.json (exact audio boundaries)
- video/build/phrases.json (Whisper word-timed captions with +100ms lookahead)
- video/build/voiceover_full.wav (-16 LUFS stereo 48kHz neural narration)
- submission/media/01..06.png (real 1920x1080 product screens)
- reports/ml_v2/figures/*.png (real 5-fold GroupKFold & KKT benchmark figures)
"""
from __future__ import annotations
import html
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
BUILD = ROOT / "video" / "build"
MEDIA = ROOT / "submission" / "media"
FIGS = ROOT / "reports" / "ml_v2" / "figures"
HF_DIR = ROOT / "video" / "hf-demo"
ASSETS = HF_DIR / "assets"
COMPS = HF_DIR / "compositions"


def copy_assets():
    ASSETS.mkdir(parents=True, exist_ok=True)
    COMPS.mkdir(parents=True, exist_ok=True)
    shutil.copy2(BUILD / "voiceover_full.wav", ASSETS / "voiceover_full.wav")
    for name in [
        "01_cover_hero.png",
        "02_daily_check_pair.png",
        "03_fair_fund_ledger.png",
        "04_sentence_survival_estimator.png",
        "05_petfinder_addon_and_csr.png",
        "06_duitnow_qr_checkout.png",
    ]:
        shutil.copy2(MEDIA / name, ASSETS / name)
    shutil.copy2(FIGS / "01_model_comparison_and_calibration.png", ASSETS / "fig_models.png")
    shutil.copy2(FIGS / "02_simpson_paradox_age_stratified.png", ASSETS / "fig_simpson.png")
    shutil.copy2(FIGS / "04_scale_invariance_and_oracle.png", ASSETS / "fig_allocator.png")


COMMON_CSS = """
  #root {
    position: absolute;
    inset: 0;
    font-family: 'Inter', sans-serif;
    color: #f4eee4;
    overflow: hidden;
  }
  .bg-fill {
    position: absolute;
    inset: 0;
    background: #16120f;
  }
  .stage {
    position: absolute;
    left: 110px;
    right: 110px;
    top: 64px;
    height: 804px;
    display: grid;
    grid-template-columns: 560px 1fr;
    gap: 44px;
    align-items: center;
  }
  .chapter-line {
    font-family: 'JetBrains Mono', monospace;
    font-size: 16px;
    font-weight: 700;
    letter-spacing: 0.08em;
    color: #efb04c;
    text-transform: uppercase;
    margin: 0 0 14px 0;
  }
  .scene-title {
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 46px;
    font-weight: 700;
    line-height: 1.12;
    color: #f4eee4;
    margin: 0 0 18px 0;
  }
  .scene-lead {
    font-size: 21px;
    line-height: 1.48;
    color: #dcd2c4;
    margin: 0 0 26px 0;
  }
  .metric-stack {
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .metric-row {
    background: #211b16;
    border-left: 4px solid #efb04c;
    padding: 15px 18px;
    border-radius: 6px;
  }
  .metric-num {
    font-family: 'JetBrains Mono', monospace;
    font-size: 28px;
    font-weight: 700;
    color: #f4eee4;
    margin: 0 0 4px 0;
  }
  .metric-sub {
    font-size: 17px;
    line-height: 1.35;
    color: #d5cab9;
    margin: 0;
  }
  .viewport-shell {
    position: relative;
    width: 1096px;
    height: 676px;
    background: #221c17;
    border: 1px solid #3c322a;
    border-radius: 12px;
    overflow: hidden;
    box-shadow: 0 24px 60px rgba(0, 0, 0, 0.45);
  }
  .chrome-bar {
    height: 40px;
    background: #29221c;
    border-bottom: 1px solid #3c322a;
    display: flex;
    align-items: center;
    padding: 0 16px;
    gap: 10px;
  }
  .dot {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: #6f5f50;
  }
  .dot.amber { background: #efb04c; }
  .url-txt {
    font-family: 'JetBrains Mono', monospace;
    font-size: 14px;
    color: #dfd5c7;
    margin-left: 8px;
  }
  .screen-wrap {
    position: relative;
    width: 1096px;
    height: 636px;
    overflow: hidden;
    background: #16120f;
  }
  .screen-img {
    position: absolute;
    left: 0;
    top: 0;
    width: 1096px;
    height: 616px;
    object-fit: cover;
  }
  .chart-card {
    position: absolute;
    inset: 14px;
    background: #f6f1e7;
    border-radius: 8px;
    padding: 12px;
    display: flex;
    align-items: center;
    justify-content: center;
  }
  .chart-img {
    max-width: 100%;
    max-height: 100%;
    object-fit: contain;
  }
"""


def make_scene_html(
    cid: str,
    dur: float,
    chapter: str,
    title: str,
    lead: str,
    metrics: list[tuple[str, str]],
    url_label: str,
    primary_img: str,
    secondary_img: str | None = None,
    secondary_is_chart: bool = False,
    switch_ratio: float = 0.52,
) -> str:
    d_str = f"{dur:.3f}"
    m_html = "\n".join(
        f"""        <div id="{cid}-m{i}" class="metric-row">
          <p class="metric-num">{html.escape(num)}</p>
          <p class="metric-sub" data-layout-ignore>{html.escape(sub)}</p>
        </div>"""
        for i, (num, sub) in enumerate(metrics)
    )

    sec_markup = ""
    sec_gsap = ""
    if secondary_img:
        t_sw = round(dur * switch_ratio, 2)
        if secondary_is_chart:
            sec_markup = f"""
            <div id="{cid}-sec" class="chart-card" style="opacity:0;">
              <img class="chart-img" src="assets/{secondary_img}" alt="Validation figure" />
            </div>"""
        else:
            sec_markup = f"""
            <img id="{cid}-sec" class="screen-img" src="assets/{secondary_img}" alt="Secondary view" style="opacity:0;" />"""
        sec_gsap = f"""
    tl.fromTo("#{cid}-sec", {{ opacity: 0, y: 16 }}, {{ opacity: 1, y: 0, duration: 0.55, ease: "power3.out" }}, {t_sw});
    tl.fromTo("#{cid}-pri", {{ opacity: 1 }}, {{ opacity: 0.12, duration: 0.55, ease: "power2.out" }}, {t_sw});"""

    if cid == "s01":
        intro_tweens = ""
        metric_tweens = ""
    else:
        intro_tweens = f"""    tl.fromTo("#{cid}-copy", {{ opacity: 0, y: 18 }}, {{ opacity: 1, y: 0, duration: 0.45, ease: "power3.out" }}, 0.04);
    tl.fromTo("#{cid}-view", {{ opacity: 0, x: 24 }}, {{ opacity: 1, x: 0, duration: 0.50, ease: "power3.out" }}, 0.08);"""
        metric_tweens = "\n".join(
            f'    tl.fromTo("#{cid}-m{i}", {{ opacity: 0, x: -18 }}, {{ opacity: 1, x: 0, duration: 0.42, ease: "power3.out" }}, {0.24 + i * 0.20:.2f});'
            for i in range(len(metrics))
        )

    pan_end = max(1.0, round(dur - 0.35, 2))
    fade_out_st = max(0.8, round(dur - 0.26, 2))
    outro_tween = (
        ""
        if cid == "s06"
        else f'    tl.fromTo("#{cid}-stage", {{ opacity: 1 }}, {{ opacity: 0, duration: 0.22, ease: "power2.in" }}, {fade_out_st});'
    )

    return f"""<template>
  <style>{COMMON_CSS}</style>
  <div id="root" data-composition-id="{cid}" data-width="1920" data-height="1080">
    <div class="bg-fill"></div>
    <div id="{cid}-clip" class="clip" data-start="0" data-duration="{d_str}">
      <div id="{cid}-stage" class="stage">
        <div id="{cid}-copy">
          <p class="chapter-line" data-layout-ignore>{html.escape(chapter)}</p>
          <h1 class="scene-title">{html.escape(title)}</h1>
          <p class="scene-lead" data-layout-ignore>{html.escape(lead)}</p>
          <div class="metric-stack">
{m_html}
          </div>
        </div>
        <div id="{cid}-view" class="viewport-shell" data-layout-allow-overflow>
          <div class="chrome-bar">
            <span class="dot amber"></span>
            <span class="dot"></span>
            <span class="dot"></span>
            <span class="url-txt" data-layout-ignore>{html.escape(url_label)}</span>
          </div>
          <div class="screen-wrap" data-layout-allow-overflow>
            <img id="{cid}-pri" class="screen-img" src="assets/{primary_img}" alt="QuietQueue product screen" />{sec_markup}
          </div>
        </div>
      </div>
    </div>
  </div>
  <script>
    const tl = gsap.timeline({{ paused: true }});
{intro_tweens}
    tl.fromTo("#{cid}-pri", {{ scale: 1.0, y: 0 }}, {{ scale: 1.032, y: -10, duration: {pan_end}, ease: "sine.inOut" }}, 0.04);
{metric_tweens}{sec_gsap}
{outro_tween}
    window.__timelines["{cid}"] = tl;
  </script>
</template>
"""


def make_captions_html(total_dur: float, phrases: list[dict]) -> str:
    items_html = []
    tweens_js = ['    tl.set(".cap-box", { opacity: 0, visibility: "hidden" }, 0);']
    for idx, p in enumerate(phrases):
        st = max(0.14, float(p["start"]))
        en = min(total_dur - 0.15, float(p["end"]))
        if en <= st + 0.16:
            continue
        cid = f"cap-{idx}"
        txt = html.escape(p["text"])
        items_html.append(
            f'      <div id="{cid}" class="cap-box"><span class="cap-pill">{txt}</span></div>'
        )
        fade_out_t = max(st + 0.10, round(en - 0.10, 3))
        tweens_js.append(f'    tl.set("#{cid}", {{ visibility: "visible", opacity: 0 }}, {st:.3f});')
        tweens_js.append(f'    tl.to("#{cid}", {{ opacity: 1, duration: 0.09, ease: "power2.out" }}, {st:.3f});')
        tweens_js.append(f'    tl.to("#{cid}", {{ opacity: 0, duration: 0.09, ease: "power2.in" }}, {fade_out_t:.3f});')
        tweens_js.append(f'    tl.set("#{cid}", {{ opacity: 0, visibility: "hidden" }}, {en:.3f});')

    return f"""<template>
  <style>
    #root {{
      position: absolute;
      inset: 0;
      pointer-events: none;
      overflow: visible;
    }}
    .cap-host {{
      position: absolute;
      inset: 0;
      overflow: visible;
    }}
    .cap-box {{
      position: absolute;
      left: 192px;
      right: 192px;
      bottom: 64px;
      text-align: center;
      overflow: visible;
      opacity: 0;
      visibility: hidden;
    }}
    .cap-pill {{
      display: inline-block;
      max-width: 1460px;
      background: #0d0a08;
      border: 1px solid #45392f;
      color: #f7f2e9;
      font-family: 'Inter', sans-serif;
      font-size: 29px;
      font-weight: 700;
      line-height: 1.35;
      padding: 10px 24px;
      border-radius: 8px;
      box-shadow: 0 10px 28px rgba(0, 0, 0, 0.55);
    }}
  </style>
  <div id="root" data-composition-id="captions" data-width="1920" data-height="1080">
    <div id="captions-clip" class="clip cap-host" data-start="0" data-duration="{total_dur:.3f}" data-layout-allow-caption-zone>
{chr(10).join(items_html)}
    </div>
  </div>
  <script>
    const tl = gsap.timeline({{ paused: true }});
{chr(10).join(tweens_js)}
    window.__timelines["captions"] = tl;
  </script>
</template>
"""


def build():
    copy_assets()
    meta = json.loads((BUILD / "scenes_meta.json").read_text(encoding="utf-8"))
    phrases = json.loads((BUILD / "phrases.json").read_text(encoding="utf-8"))
    total_dur = round(float(meta["total_duration"]) + 0.40, 3)
    scenes = meta["scenes"]

    # Calculate seamless back-to-back scene slots covering [0, total_dur)
    slots = []
    for i, sc in enumerate(scenes):
        st = 0.0 if i == 0 else slots[-1]["end"]
        if i < len(scenes) - 1:
            # Cut right at midpoint of inter-scene 350ms breath
            en = round((float(sc["audio_end"]) + float(scenes[i + 1]["audio_start"])) / 2.0, 3)
        else:
            en = total_dur
        slots.append({"index": i, "start": st, "end": en, "dur": round(en - st, 3)})

    specs = [
        (
            "s01",
            "01 / The Solo-Rescuer Blind Spot",
            "Fund the Pets Nobody Sees",
            "Solo volunteers make up two-thirds of PetFinder.my rescuers, yet wait more than twice as long as large shelters.",
            [
                ("67.6% Solo Rescuers", "Posted only 1 animal across 5,595 historical Malaysian rescuers"),
                ("43.7% vs 17.8% Wait", "100+ day wait rate for 1-pet volunteers vs 20+ pet shelters"),
                ("RM 0.00 / Month", "100% browser-executed survival ML & KKT optimization on static edge"),
            ],
            "https://quietqueue-demo.pages.dev",
            "01_cover_hero.png",
            None,
            False,
            0.5,
        ),
        (
            "s02",
            "02 / Sponsored Daily Photo Check",
            "Verified Attention Unlocks CSR Micro-Grants",
            "Visitors compare two rescue profiles across 3 difficulty tiers while our 75-tree monotone model scores both live.",
            [
                ("0.7498 ROC-AUC in JS", "225 monotone survival trees (< 1.7e-6 Python-to-JS parity)"),
                ("RM 0.05 / Human Check", "Unlocked from capped vet & pet-brand monthly CSR batches"),
                ("5-Rule Bot Shield", "0.0% unlock for headless & zero-motion scripts; 5/day cap"),
            ],
            "https://quietqueue-demo.pages.dev/#check",
            "02_daily_check_pair.png",
            None,
            False,
            0.5,
        ),
        (
            "s03",
            "03 / Scale-Invariant Fair Ledger",
            "Concave Proportional Fairness via KKT",
            "Replaces winner-take-all listing volume with an O(N) KKT bisection solver across all 14 Malaysian states.",
            [
                ("58.3% vs 28.0%", "Dollars reaching real 100+ day pets vs volume status quo"),
                ("14 / 14 States Reached", "64.0% share to 1-pet rescuers (closing 43.8% of Oracle gap)"),
                ("< 1e-9 Share Drift", "Scale-invariant allocation from RM 100 to RM 100,000"),
            ],
            "https://quietqueue-demo.pages.dev/#fund",
            "03_fair_fund_ledger.png",
            "fig_allocator.png",
            True,
            0.54,
        ),
        (
            "s04",
            "04 / Plain-English Survival Estimator",
            "Calibrated Conformal Wait Windows in < 1 ms",
            "Edit age, breed, state, photos, or injury in a sentence to see calibrated survival curves and pin into the ledger.",
            [
                ("80.0% OOF Coverage", "Shortest (HPD) interval-censored split-conformal survival window"),
                ("3-23d vs 94-117d", "Separates fast young puppies from high-risk older strays"),
                ("Strict Monotonicity", "Never penalizes fuller stories or rewards severe injury"),
            ],
            "https://quietqueue-demo.pages.dev/#try",
            "04_sentence_survival_estimator.png",
            None,
            False,
            0.5,
        ),
        (
            "s05",
            "05 / PetFinder.my Add-On & DuitNow QR",
            "Turn Puppy Traffic into Zero-Fee Micro-Gifts",
            "One iframe line pairs popular puppy pages with waiting seniors and routes small gifts away from flat FPX fees.",
            [
                ("1-Line widget.html", "Redirects fast-moving puppy browsing to 100+ day rescues"),
                ("RM 0.00 DuitNow QR", "Avoids flat RM 1.35 Billplz FPX fee (27% loss on RM 5 gift)"),
                ("ISO-18004 QR & CSV", "Real scannable QR code plus instant 4-rescuer receipt audit"),
            ],
            "https://quietqueue-demo.pages.dev/widget",
            "05_petfinder_addon_and_csr.png",
            "06_duitnow_qr_checkout.png",
            False,
            0.48,
        ),
        (
            "s06",
            "06 / Reproducible Kaggle Validation",
            "Leak-Free Group CV, Causal Audit & Unit Economics",
            "Every metric, Simpson's paradox check, and Monte Carlo cashflow is reproduced in our public Kaggle Notebook.",
            [
                ("14,993 Listings / 5 Folds", "Strict StratifiedGroupKFold(RescuerID) — zero future leakage"),
                ("Confounding Proof", "Age-stratified vaccination reversal & within-rescuer FE"),
                ("RM 277 Net / 1k MAU", "Median monthly funds to rescuers (~4.6 food grants) at RM 0 cost"),
            ],
            "kaggle.com/code/dosjannazirbayev/quietqueue-fund-the-pets-nobody-sees",
            "01_cover_hero.png",
            "fig_models.png",
            True,
            0.18,
        ),
    ]

    # Preserve GSAP script tag from scaffolded index.html if present
    gsap_script = '<script src="https://cdn.jsdelivr.net/npm/gsap@3.12.5/dist/gsap.min.js"></script>'
    idx_path = HF_DIR / "index.html"
    if idx_path.exists():
        old_html = idx_path.read_text(encoding="utf-8")
        m = re.search(r'<script[^>]+gsap[^>]+></script>', old_html)
        if m:
            gsap_script = m.group(0)

    host_divs = []
    for slot, sp in zip(slots, specs):
        cid = sp[0]
        scene_html = make_scene_html(
            cid=cid,
            dur=slot["dur"],
            chapter=sp[1],
            title=sp[2],
            lead=sp[3],
            metrics=sp[4],
            url_label=sp[5],
            primary_img=sp[6],
            secondary_img=sp[7],
            secondary_is_chart=sp[8],
            switch_ratio=sp[9],
        )
        (COMPS / f"{cid}.html").write_text(scene_html, encoding="utf-8")
        host_divs.append(
            f'      <div id="{cid}" data-composition-id="{cid}" data-composition-src="compositions/{cid}.html" '
            f'data-start="{slot["start"]:.3f}" data-duration="{slot["dur"]:.3f}" data-track-index="1" '
            f'data-track-kind="graphics" data-width="1920" data-height="1080"></div>'
        )

    # For s06, swap to fig_simpson halfway through so judges see both validation figures!
    s06_dur = slots[5]["dur"]
    s06_path = COMPS / "s06.html"
    s06_txt = s06_path.read_text(encoding="utf-8")
    s06_txt = s06_txt.replace(
        'alt="Validation figure" />\n            </div>',
        'alt="Validation figure" />\n            </div>\n'
        '            <div id="s06-simpson" class="chart-card" style="opacity:0;">\n'
        '              <img class="chart-img" src="assets/fig_simpson.png" alt="Confounding audit" />\n'
        '            </div>',
    ).replace(
        'window.__timelines["s06"] = tl;',
        f'tl.fromTo("#s06-simpson", {{ opacity: 0, y: 14 }}, {{ opacity: 1, y: 0, duration: 0.5, ease: "power3.out" }}, {s06_dur * 0.56:.2f});\n'
        '    window.__timelines["s06"] = tl;',
    )
    s06_path.write_text(s06_txt, encoding="utf-8")

    (COMPS / "captions.html").write_text(make_captions_html(total_dur, phrases), encoding="utf-8")

    root_html = f"""<!DOCTYPE html>
<html lang="en" data-composition-variables='[{{"id":"brand","type":"string","label":"Brand","default":"QuietQueue"}}]'>
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=1920, height=1080" />
  <title>QuietQueue — PetFinder.my AI Fur Good Walkthrough</title>
  {gsap_script}
  <style>
    html, body {{
      margin: 0;
      padding: 0;
      width: 1920px;
      height: 1080px;
      background: #16120f;
      overflow: hidden;
    }}
    #root {{
      position: relative;
      width: 1920px;
      height: 1080px;
      overflow: hidden;
    }}
    .root-bg {{
      position: absolute;
      inset: 0;
      background: #16120f;
    }}
  </style>
</head>
<body>
  <div
    id="root"
    data-composition-id="main"
    data-start="0"
    data-duration="{total_dur:.3f}"
    data-width="1920"
    data-height="1080"
    data-fps="30"
  >
    <div class="root-bg"></div>
{chr(10).join(host_divs)}
    <div
      id="captions"
      data-composition-id="captions"
      data-composition-src="compositions/captions.html"
      data-start="0"
      data-duration="{total_dur:.3f}"
      data-track-index="2"
      data-track-kind="captions"
      data-width="1920"
      data-height="1080"
      style="z-index: 20;"
    ></div>
    <audio
      id="vo-track"
      class="clip"
      src="assets/voiceover_full.wav"
      data-start="0"
      data-duration="{float(meta["total_duration"]):.3f}"
      data-track-index="3"
      data-volume="1"
    ></audio>
  </div>
  <script>
    window.__timelines = window.__timelines || {{}};
    window.__timelines["main"] = gsap.timeline({{ paused: true }});
  </script>
</body>
</html>
"""
    idx_path.write_text(root_html, encoding="utf-8")
    print(f"Built HyperFrames project in {HF_DIR} (duration={total_dur:.2f}s, scenes={len(slots)}, captions={len(phrases)})")


if __name__ == "__main__":
    build()
