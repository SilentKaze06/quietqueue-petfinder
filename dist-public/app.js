/*
 * QuietQueue Editorial Interactive App (EN / UZ)
 * Powered by QuietQueueEngine:
 * - 75-tree Monotone Browser Survival HGB + Shortest Conformal Windows
 * - Live Counterfactual Feature Attribution (explainPet)
 * - 5-Rule Behavioral Anti-Bot Verifier (judgeCheck)
 * - Scale-Invariant Concave Proportional Fairness KKT Allocator
 * - Standards-Compliant Scannable ISO-18004 QR SVG Generator
 */
(function () {
  'use strict';

  const LANG = document.documentElement.dataset.lang === 'uz' ? 'uz' : 'en';
  const REDUCED_MOTION = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  const DRIVER_NAMES = {
    en: {
      age: 'Age',
      breed: 'Breed mix',
      state: 'State reach',
      photos: 'Photo count',
      story: 'Story detail',
      health: 'Injury / health',
      fee_qty: 'Litter / fee',
      care: 'Vet status',
    },
    uz: {
      age: 'Yoshi',
      breed: 'Zoti',
      state: 'Hudud qamrovi',
      photos: 'Rasmlar soni',
      story: 'Tavsif tafsiloti',
      health: 'Sog‘lig‘i',
      fee_qty: 'Soni / to‘lov',
      care: 'Emlanish holati',
    },
  }[LANG];

  const T = {
    en: {
      dog: 'Dog',
      cat: 'Cat',
      headingDog: 'Which dog sat past day 100?',
      headingCat: 'Which cat sat past day 100?',
      months: 'mo',
      photos: (n) => (n === 1 ? '1 photo' : `${n} photos`),
      pickBtn: 'Waited longer',
      correctPaid: (rm, reason) => `Spot on — +RM ${rm.toFixed(2)} in verified CSR sponsor credit added to the fund. ${reason}`,
      wrongPaid: (rm, reason) => `The other animal waited longer, though your verified human check still unlocked +RM ${rm.toFixed(2)} for the pool. ${reason}`,
      heldNotice: (why, reason) => `${why} ${reason}`,
      botReasons: {
        untrusted: 'Scripted DOM click detected — sponsor credit held.',
        too_fast: 'Answered in under 1.5s — bot shield held sponsor credit.',
        no_motion: 'No pointer, touch, or keyboard motion detected — sponsor credit held.',
        robotic_cadence: 'Fixed-interval timing detected across checks — sponsor credit held.',
        same_side: 'Repeated single-side clicking detected — sponsor credit held.',
        daily_cap: 'Daily cap of 5 sponsored checks reached.',
      },
      mlCompare: (nA, pA, nB, pB, modelRight, topStr) =>
        `Browser ML scored ${nA} at ${pA}% vs ${nB} at ${pB}% (${modelRight ? 'model right' : 'model missed'}${topStr ? ' · key gap: ' + topStr : ''}).`,
      dailyCap: 'All 5 sponsored checks for today are complete. Reset preview or return tomorrow.',
      metaHtml: (idx, total, hRight, mRight, played, credits) =>
        `<span>Pair <strong>${idx} / ${total}</strong></span><span>You <strong>${hRight}/${played}</strong> · Model <strong>${mRight}/${played}</strong></span><span>Sponsor <strong>+RM ${credits.toFixed(2)}</strong></span>`,
      copied: 'Copied to clipboard.',
      shareText: (hRight, mRight, played, credits) =>
        `QuietQueue Daily Check: I spotted ${hRight}/${played} overlooked Malaysian rescue pets (ML model: ${mRight}/${played}, +RM ${credits.toFixed(2)} unlocked for solo rescuers).`,
      solo: 'Solo rescuer',
      small: 'Small group',
      large: 'Large shelter',
      customTag: 'Your preview',
      allStates: 'All 14 Malaysian states',
      oodMsg: (lo, hi, lo90, hi90) =>
        `Uncommon or sparse profile (rare breed, smaller state, or missing media). The 80% conformal window is ${lo}–${hi} days (90% window: ${lo90}–${hi90} days).`,
      driversPrefix: 'Model wait drivers vs typical young pet: ',
      driversBalanced: 'Profile sits near a typical young Malaysian adoption listing.',
      tipObservationalPhotos: 'Across rescuers, 0–1 photo posts waited longer; within the same rescuer extra photos shifted wait risk by only ~1 percentage point — funding visibility matters most.',
      tipSterilizedCaseMix: 'Note on "sterilized": in historical PetFinder data, adult street strays rescued by volunteers are sterilized more often than private puppy rehomings (case-mix correlation, not causal delay).',
      tipGeneral: 'Predictions reflect out-of-fold historical patterns on unseen rescuers and prioritize monthly food grants without hiding any pet.',
      addedToPool: (name, rm) => `${name} pinned to the monthly ledger — estimated share RM ${rm.toFixed(2)}.`,
      viewInLedger: 'View in ledger ↑',
      negClamped: 'Out-of-range number adjusted automatically.',
      fpxMinWarn: 'Billplz FPX carries a flat RM 1.35 fee. Enter at least RM 2, cover the fee, or use zero-fee DuitNow QR.',
      giveDone: (net, id, soloCount) =>
        `Receipt ${id}: added RM ${net.toFixed(2)} net to the live rescue pool, lifting ${soloCount} solo rescuers across all 14 states.`,
      giveSummaryDuitNow: (amt) => `DuitNow QR · RM 0.00 charity QR fee · <strong>RM ${amt.toFixed(2)}</strong> enters the rescue fund.`,
      giveSummaryFpx: (pay, fee, net) =>
        `FPX (Billplz) · RM ${pay.toFixed(2)} paid · RM ${fee.toFixed(2)} flat fee · <strong>RM ${net.toFixed(2)}</strong> enters the rescue fund.`,
      recipientsTitle: 'First 4 rescuers lifted by this gift:',
      waited100: 'Waited 100+ days',
      adoptedFast: 'Adopted in 1–2 weeks',
      daysSummary: (d, lo, hi) => `~${Math.round(d)} days · 80% window ${lo}–${hi} days`,
      csrChecks: (n) => `${n.toLocaleString('en-MY')} verified checks`,
      csrPets: (p) => `${p.toFixed(1)} overlooked pets / mo`,
      csrAdded: (rm) => `+RM ${rm.toLocaleString('en-MY')} CSR batch added to monthly ledger.`,
      embedCopied: '1-line embed copied',
      embedCopyDefault: 'Copy 1-line code',
    },
    uz: {
      dog: 'It',
      cat: 'Mushuk',
      headingDog: 'Bu ikki itdan qaysi biri 100 kundan ortiq kutgan?',
      headingCat: 'Bu ikki mushukdan qaysi biri 100 kundan ortiq kutgan?',
      months: 'oy',
      photos: (n) => `${n} ta rasm`,
      pickBtn: 'Shu uzoqroq kutgan',
      correctPaid: (rm, reason) => `To‘g‘ri — fondga +RM ${rm.toFixed(2)} tasdiqlangan CSR homiy ulushi qo‘shildi. ${reason}`,
      wrongPaid: (rm, reason) => `Ikkinchisi uzoqroq kutgan, biroq haqiqiy inson tekshiruvingiz fondga +RM ${rm.toFixed(2)} ochdi. ${reason}`,
      heldNotice: (why, reason) => `${why} ${reason}`,
      botReasons: {
        untrusted: 'Avtomatik skript bosishi aniqlandi — homiy ulushi yozilmadi.',
        too_fast: '1.5 soniyadan tez bosildi — anti-bot himoyasi homiy ulushini ushlab qoldi.',
        no_motion: 'Sichqoncha yoki sensor harakati sezilmadi — homiy ulushi yozilmadi.',
        robotic_cadence: 'Bir xil robotik vaqt oralig‘i aniqlandi — homiy ulushi yozilmadi.',
        same_side: 'Ketma-ket bir tomonni bosish aniqlandi — homiy ulushi yozilmadi.',
        daily_cap: 'Bugungi 5 ta homiylik tekshiruvi limiti tugadi.',
      },
      mlCompare: (nA, pA, nB, pB, modelRight, topStr) =>
        `Brauzer ML modeli: ${nA} ${pA}% vs ${nB} ${pB}% (${modelRight ? 'model topdi' : 'model adashdi'}${topStr ? ' · asosiy omil: ' + topStr : ''}).`,
      dailyCap: 'Bugungi 5 ta tekshiruv yakunlandi. Sinovni yangilang yoki ertaga qayting.',
      metaHtml: (idx, total, hRight, mRight, played, credits) =>
        `<span>Juftlik <strong>${idx} / ${total}</strong></span><span>Siz <strong>${hRight}/${played}</strong> · Model <strong>${mRight}/${played}</strong></span><span>Homiy <strong>+RM ${credits.toFixed(2)}</strong></span>`,
      copied: 'Nusxalandi.',
      shareText: (hRight, mRight, played, credits) =>
        `QuietQueue kunlik tekshiruvi: ${hRight}/${played} topdim (ML modeli: ${mRight}/${played}, yakka qutqaruvchilar uchun +RM ${credits.toFixed(2)} ochildi).`,
      solo: 'Yakka qutqaruvchi',
      small: 'Kichik guruh',
      large: 'Yirik boshpana',
      customTag: 'Sizning sinovingiz',
      allStates: 'Barcha 14 Malayziya shtati',
      oodMsg: (lo, hi, lo90, hi90) =>
        `Noyob yoki kam ma’lumotli e’lon (noyob zot yoki chekka hudud). 80% conformal oraliq: ${lo}–${hi} kun (90% oraliq: ${lo90}–${hi90} kun).`,
      driversPrefix: 'Model aniqlagan asosiy omillar: ',
      driversBalanced: 'Ushbu e’lon odatiy yosh hayvon ko‘rsatkichlariga yaqin.',
      tipObservationalPhotos: 'Barcha e’lonlarda 0–1 rasmli postlar uzoqroq kutgan, ammo bitta qutqaruvchi ichida qo‘shimcha rasm farqi atigi ~1 foiz band — asosiy masala ko‘rinuvchanlik va ozuqa yordamida.',
      tipSterilizedCaseMix: '«Sterilizatsiya» izohi: tarixiy ma’lumotda ko‘ngillilar qutqargan katta yoshli ko‘cha hayvonlari ko‘proq sterilizatsiya qilingan (sabab-oqibat emas, e’lon turi farqi).',
      tipGeneral: 'Model notanish qutqaruvchilarda tekshirilgan bo‘lib, hech bir hayvonni yashirmasdan oylik ozuqa yordamini taqsimlaydi.',
      addedToPool: (name, rm) => `${name} oylik daftarning yuqorisiga biriktirildi — ulushi RM ${rm.toFixed(2)}.`,
      viewInLedger: 'Daftarda ko‘rish ↑',
      negClamped: 'Chegaradan tashqari son avtomatik to‘g‘rilandi.',
      fpxMinWarn: 'Billplz FPX komissiyasi RM 1.35. Kamida RM 2 kiriting, komissiyani qoplang yoki bepul DuitNow QR tanlang.',
      giveDone: (net, id, soloCount) =>
        `Kvitansiya ${id}: fondga RM ${net.toFixed(2)} sof xayriya qo‘shildi — 14 shtatdagi ${soloCount} nafar yakka qutqaruvchi ulushi oshdi.`,
      giveSummaryDuitNow: (amt) => `DuitNow QR · RM 0.00 komissiya · <strong>RM ${amt.toFixed(2)}</strong> to‘liq qutqaruv fondiga tushadi.`,
      giveSummaryFpx: (pay, fee, net) =>
        `FPX (Billplz) · RM ${pay.toFixed(2)} to‘lov · RM ${fee.toFixed(2)} komissiya · <strong>RM ${net.toFixed(2)}</strong> fondga kiradi.`,
      recipientsTitle: 'Ushbu xayriyadan eng ko‘p ulush oluvchi 4 qutqaruvchi:',
      waited100: '100+ kun kutgan',
      adoptedFast: '1–2 haftada uy topgan',
      daysSummary: (d, lo, hi) => `~${Math.round(d)} kun · 80% oraliq: ${lo}–${hi} kun`,
      csrChecks: (n) => `${n.toLocaleString('en-MY')} ta tekshiruv`,
      csrPets: (p) => `oyiga ${p.toFixed(1)} ta hayvon`,
      csrAdded: (rm) => `+RM ${rm.toLocaleString('en-MY')} CSR homiy paketi oylik daftarga qo‘shildi.`,
      embedCopied: '1-qator kod nusxalandi',
      embedCopyDefault: '1-qator kodni nusxalash',
    },
  }[LANG];

  const STORAGE_KEY = 'quietqueue_v7_verified';
  const DAILY_LIMIT = 5;
  const CREDIT_PER_CHECK = 0.05;
  const FPX_FLAT_FEE = 1.35; // Billplz standard RM 1.25 + 8% SST

  let MODEL = null;
  let COHORT = null;
  let RESCUERS = [];
  let PAIRS = [];

  const state = {
    budget: 1000,
    equity: 0.6,
    sharpness: 2.2,
    stateFilter: 'ALL',
    soloOnly: false,
    sortMode: 'quietqueue',
    pairOffset: 0,
    playedToday: 0,
    correctToday: 0,
    modelCorrectToday: 0,
    creditsUnlocked: 0,
    checkHistory: [],
    answeredCurrent: false,
    pairShownAt: 0,
    inputMoves: 0,
    giftAmount: 10,
    giftRail: 'duitnow',
    coverFee: false,
    receipts: [],
    widgetMode: 'current',
    csrBudget: 300,
  };

  function $(id) { return document.getElementById(id); }

  function formatRM(x) {
    return 'RM ' + Number(x).toLocaleString('en-MY', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  }

  function formatRMInt(x) {
    return 'RM ' + Math.round(Number(x)).toLocaleString('en-MY');
  }

  function tierLabel(tier) {
    if (tier === 'Solo') return T.solo;
    if (tier === 'Small group') return T.small;
    return T.large;
  }

  function rescuerText(r) {
    return LANG === 'uz' ? (r.rescuer === 'Solo rescuer' ? T.solo : T.large) : r.rescuer;
  }

  function loadSaved() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (!raw) return;
      const saved = JSON.parse(raw);
      const today = new Date().toISOString().slice(0, 10);
      if (saved.day === today) {
        state.playedToday = Math.min(DAILY_LIMIT, Number(saved.playedToday || 0));
        state.correctToday = Math.min(state.playedToday, Number(saved.correctToday || 0));
        state.modelCorrectToday = Math.min(state.playedToday, Number(saved.modelCorrectToday || 0));
        state.creditsUnlocked = Number(saved.creditsUnlocked || 0);
        state.pairOffset = Number(saved.pairOffset || 0);
        state.checkHistory = Array.isArray(saved.checkHistory) ? saved.checkHistory.slice(-20) : [];
      }
    } catch (_) {}
  }

  function saveState() {
    try {
      const today = new Date().toISOString().slice(0, 10);
      localStorage.setItem(STORAGE_KEY, JSON.stringify({
        day: today,
        playedToday: state.playedToday,
        correctToday: state.correctToday,
        modelCorrectToday: state.modelCorrectToday,
        creditsUnlocked: state.creditsUnlocked,
        pairOffset: state.pairOffset,
        checkHistory: state.checkHistory,
      }));
    } catch (_) {}
  }

  async function loadData() {
    if (window.__QQ_MODEL__ && window.__QQ_COHORT__) {
      MODEL = window.__QQ_MODEL__;
      COHORT = window.__QQ_COHORT__;
      return;
    }
    const [mRes, cRes] = await Promise.all([
      fetch('./data/model_v2.json'),
      fetch('./data/cohort_public.json'),
    ]);
    MODEL = await mRes.json();
    COHORT = await cRes.json();
  }

  function setupReveal() {
    if (REDUCED_MOTION || !('IntersectionObserver' in window)) return;
    document.documentElement.classList.add('js-motion');
    const els = document.querySelectorAll('.reveal');
    const io = new IntersectionObserver((entries) => {
      entries.forEach((en) => {
        if (en.isIntersecting) {
          en.target.classList.add('is-visible');
          io.unobserve(en.target);
        }
      });
    }, { threshold: 0.08 });
    els.forEach((el) => {
      const rect = el.getBoundingClientRect();
      if (rect.top < window.innerHeight * 0.95) {
        el.classList.add('is-visible');
      } else {
        io.observe(el);
      }
    });
  }

  /* ---------- CHAPTER 2: FULL-BLEED PHOTO PAIR + LIVE ML & 5-RULE BOT SHIELD ---------- */
  function setupInputActivityTracker() {
    ['pointermove', 'pointerdown', 'touchstart', 'keydown', 'wheel'].forEach((ev) => {
      window.addEventListener(ev, () => { state.inputMoves += 1; }, { passive: true });
    });
  }

  function currentPair() {
    return PAIRS[state.pairOffset % PAIRS.length];
  }

  function renderPair(animateEntrance) {
    const pair = currentPair();
    state.answeredCurrent = false;
    state.pairShownAt = performance.now();
    state.inputMoves = 0;
    $('pairHeading').textContent = pair.species === 'Dog' ? T.headingDog : T.headingCat;

    function fillFrame(el, pet) {
      el.classList.remove('is-dimmed');
      if (animateEntrance && !REDUCED_MOTION) el.classList.add('entering');
      el.disabled = state.playedToday >= DAILY_LIMIT;
      el.innerHTML = `
        <div class="pair-photo-bg" style="background-image:url('./${pet.img}')"></div>
        <div class="pair-stamp"></div>
        <div class="pair-content">
          <div>
            <p class="pair-loc">${pet.state} · ${rescuerText(pet)}</p>
            <h3>${pet.name}</h3>
            <p class="pair-facts">${pet.breed} · ${pet.age_months} ${T.months} · ${T.photos(pet.photos)}</p>
          </div>
          <span class="pair-pick-cue">${T.pickBtn}</span>
        </div>
      `;
      if (animateEntrance && !REDUCED_MOTION) {
        requestAnimationFrame(() => {
          requestAnimationFrame(() => el.classList.remove('entering'));
        });
      }
    }

    fillFrame($('pairA'), pair.A);
    fillFrame($('pairB'), pair.B);

    const displayNum = Math.min(DAILY_LIMIT, state.playedToday + 1);
    $('pairMeta').innerHTML = T.metaHtml(
      displayNum, DAILY_LIMIT, state.correctToday, state.modelCorrectToday, state.playedToday, state.creditsUnlocked
    );
    $('nextPairBtn').style.display = 'none';
    $('checkMlLine').textContent = '';
    $('checkFeedback').textContent = state.playedToday >= DAILY_LIMIT
      ? T.dailyCap
      : ($('checkFeedback').dataset.defaultText || '');
  }

  function formatDriversShort(drivers) {
    if (!drivers || !drivers.length) return '';
    return drivers.slice(0, 2).map((d) => {
      const sign = d.deltaPp >= 0 ? '+' : '';
      return `${DRIVER_NAMES[d.key] || d.key} ${sign}${Math.round(d.deltaPp)}pp`;
    }).join(', ');
  }

  function handlePick(side, evt) {
    if (state.answeredCurrent || state.playedToday >= DAILY_LIMIT) return;

    const pair = currentPair();
    const elapsedSec = (performance.now() - state.pairShownAt) / 1000;
    const entry = {
      isTrusted: !(evt && evt.isTrusted === false),
      elapsedSec,
      moves: state.inputMoves,
      side,
    };
    const verdict = window.QuietQueueEngine.judgeCheck(state.checkHistory, entry, DAILY_LIMIT);
    entry.verified = verdict.verified;
    state.checkHistory.push(entry);

    // Live browser ML inference on both pets!
    const predA = pair.A.raw_input ? window.QuietQueueEngine.predictPet(pair.A.raw_input, MODEL) : { p100: pair.A.waited_100d ? 0.72 : 0.16 };
    const predB = pair.B.raw_input ? window.QuietQueueEngine.predictPet(pair.B.raw_input, MODEL) : { p100: pair.B.waited_100d ? 0.72 : 0.16 };
    const modelPick = predA.p100 >= predB.p100 ? 'A' : 'B';
    const modelRight = (modelPick === pair.longer);
    const longerPet = pair.longer === 'A' ? pair.A : pair.B;
    const topDrivers = longerPet.raw_input ? window.QuietQueueEngine.explainPet(longerPet.raw_input, MODEL) : [];

    state.answeredCurrent = true;
    state.playedToday += 1;
    const isCorrect = (side === pair.longer);
    if (isCorrect) state.correctToday += 1;
    if (modelRight) state.modelCorrectToday += 1;

    if (verdict.verified) {
      state.creditsUnlocked = Math.round((state.creditsUnlocked + CREDIT_PER_CHECK) * 100) / 100;
      state.budget = Math.round((state.budget + CREDIT_PER_CHECK) * 100) / 100;
      syncBudgetUI();
      renderSplit(false);
    }
    saveState();

    const elA = $('pairA');
    const elB = $('pairB');
    (pair.longer === 'A' ? elB : elA).classList.add('is-dimmed');

    const stA = elA.querySelector('.pair-stamp');
    const stB = elB.querySelector('.pair-stamp');
    stA.textContent = `${pair.A.waited_100d ? T.waited100 : T.adoptedFast} · ML ${Math.round(predA.p100 * 100)}%`;
    stB.textContent = `${pair.B.waited_100d ? T.waited100 : T.adoptedFast} · ML ${Math.round(predB.p100 * 100)}%`;
    if (!pair.A.waited_100d) stA.classList.add('fast');
    if (!pair.B.waited_100d) stB.classList.add('fast');
    stA.classList.add('visible');
    stB.classList.add('visible');

    const reason = LANG === 'uz' ? pair.reason_uz : pair.reason_en;
    if (verdict.verified) {
      $('checkFeedback').innerHTML = isCorrect
        ? `<strong>${T.correctPaid(CREDIT_PER_CHECK, reason)}</strong>`
        : T.wrongPaid(CREDIT_PER_CHECK, reason);
    } else {
      const why = T.botReasons[verdict.reasonCode] || T.botReasons.too_fast;
      $('checkFeedback').innerHTML = `<strong>${why}</strong> ${reason}`;
    }

    $('checkMlLine').textContent = T.mlCompare(
      pair.A.name, Math.round(predA.p100 * 100),
      pair.B.name, Math.round(predB.p100 * 100),
      modelRight, formatDriversShort(topDrivers)
    );

    $('pairMeta').innerHTML = T.metaHtml(
      state.playedToday, DAILY_LIMIT, state.correctToday, state.modelCorrectToday, state.playedToday, state.creditsUnlocked
    );
    if (state.playedToday < DAILY_LIMIT) {
      $('nextPairBtn').style.display = 'inline-flex';
    }
  }

  /* ---------- CHAPTER 3: ARCHIVAL PAPER LEDGER ---------- */
  function syncBudgetUI() {
    $('budgetSlider').value = Math.min(100000, Math.round(state.budget));
    const txt = state.budget % 1 === 0 ? formatRMInt(state.budget) : formatRM(state.budget);
    $('budgetVal').textContent = txt;
    $('headingBudget').textContent = txt;
    document.querySelectorAll('.preset-tab').forEach((b) => {
      b.classList.toggle('active', Math.abs(Number(b.dataset.budget) - state.budget) < 0.5);
    });
  }

  let lastAllocations = [];
  function renderSplit(staggerRows) {
    const cmp = window.QuietQueueEngine.comparePolicies(RESCUERS, {
      budget: state.budget,
      equityWeight: state.equity,
      needSharpness: state.sharpness,
      maxRescuerShare: 0.05,
      baselineStrength: 0.15,
      stateBalance: 0.25,
    });
    lastAllocations = cmp.allocations;

    const qq = cmp.quietQueue;
    $('ribHigh').style.width = `${qq.highPct.toFixed(1)}%`;
    $('ribMed').style.width = `${qq.medPct.toFixed(1)}%`;
    $('ribLow').style.width = `${qq.lowPct.toFixed(1)}%`;

    $('legHighPct').textContent = `${qq.highPct.toFixed(1)}% (${formatRMInt(state.budget * qq.highPct / 100)})`;
    $('legMedPct').textContent = `${qq.medPct.toFixed(1)}% (${formatRMInt(state.budget * qq.medPct / 100)})`;
    $('legLowPct').textContent = `${qq.lowPct.toFixed(1)}% (${formatRMInt(state.budget * qq.lowPct / 100)})`;

    $('cmpStatusQuo').textContent = `${cmp.statusQuo.stuckTargetedPct.toFixed(1)}%`;
    $('cmpUniform').textContent = `${cmp.uniform.stuckTargetedPct.toFixed(1)}%`;
    $('cmpQuietQueue').textContent = `${qq.stuckTargetedPct.toFixed(1)}%`;
    $('statesCount').textContent = `${qq.statesReached} / 14`;
    $('heroHighShare').textContent = `${Math.round(qq.highPct)}%`;

    const sumL = RESCUERS.reduce((a, r) => a + Math.max(1, r.listings), 0);
    let rows = RESCUERS.map((r, i) => ({
      ...r,
      allocQQ: cmp.allocations[i],
      allocUsual: state.budget * (Math.max(1, r.listings) / sumL),
    }));

    if (state.stateFilter !== 'ALL') rows = rows.filter((r) => r.state === state.stateFilter);
    if (state.soloOnly) rows = rows.filter((r) => r.listings === 1);

    // Keep user's added preview pet pinned visibly at top when present in filtered view
    rows.sort((a, b) => {
      if (Boolean(a.isCustom) !== Boolean(b.isCustom)) return a.isCustom ? -1 : 1;
      if (state.sortMode === 'quietqueue') {
        return (b.risk - a.risk) || (b.allocQQ - a.allocQQ);
      }
      return (b.listings - a.listings) || (b.risk - b.risk);
    });

    const list = $('ledgerBody');
    const topRows = rows.slice(0, 9);
    list.innerHTML = topRows.map((r, idx) => {
      const pct = Math.round(r.risk * 100);
      const rCls = r.risk >= 0.40 ? 'r-risk-hi' : (r.risk >= 0.25 ? 'r-risk-md' : 'r-risk-lo');
      const money = state.sortMode === 'quietqueue' ? r.allocQQ : r.allocUsual;
      const rank = String(idx + 1).padStart(2, '0');
      const nameHtml = r.isCustom
        ? `${r.customName} · ${r.state} (${T.customTag})`
        : `${r.state} · ${tierLabel(r.tier)}`;
      const rowCls = r.isCustom ? 'archival-row is-custom-row' : 'archival-row';
      const styleInit = (staggerRows && !REDUCED_MOTION)
        ? `style="opacity:0.25;transform:translateY(6px);transition-delay:${Math.min(150, idx * 18)}ms"`
        : '';
      return `
        <li class="${rowCls}" ${styleInit}>
          <span>${rank}</span>
          <span class="r-name">${nameHtml}</span>
          <span class="col-pets">${r.listings}</span>
          <span class="${rCls}">${pct}%</span>
          <span class="col-wait">~${Math.round(r.exp_days)} d</span>
          <span class="r-rm">${formatRM(money)}</span>
        </li>
      `;
    }).join('');

    if (staggerRows && !REDUCED_MOTION) {
      requestAnimationFrame(() => {
        list.querySelectorAll('.archival-row').forEach((row) => {
          row.style.opacity = '1';
          row.style.transform = 'translateY(0)';
        });
      });
    }
    renderRecipientPreview();
  }

  /* ---------- CHAPTER 4: INLINE SENTENCE ESTIMATOR + WIDGET SYNC ---------- */
  function populateEstimatorOptions() {
    $('estState').innerHTML = MODEL.ui_options.states
      .map((s) => `<option value="${s.id}" ${s.id === 41324 ? 'selected' : ''}>${s.name}</option>`)
      .join('');
    updateBreedOptions();
  }

  function updateBreedOptions() {
    const isDog = Number($('estType').value) === 1;
    const list = isDog ? MODEL.ui_options.dog_breeds : MODEL.ui_options.cat_breeds;
    $('estBreed').innerHTML = list
      .map((b) => `<option value="${b.id}">${b.name}</option>`)
      .join('');
  }

  function readEstimatorInput() {
    let warn = '';
    function cleanNum(id, minVal, maxVal, fallback) {
      const el = $(id);
      let v = Number(el.value);
      if (!Number.isFinite(v)) v = fallback;
      if (v < minVal) {
        v = minVal;
        el.value = String(minVal);
        warn = T.negClamped;
      } else if (v > maxVal) {
        v = maxVal;
        el.value = String(maxVal);
      }
      return v;
    }

    const age = cleanNum('estAge', 0, 240, 36);
    const photos = cleanNum('estPhotos', 0, 30, 1);
    const fee = cleanNum('estFee', 0, 2000, 0);
    const qty = cleanNum('estQty', 1, 20, 1);
    $('estWarn').textContent = warn;

    return {
      Type: Number($('estType').value),
      Age: age,
      Fee: fee,
      Quantity: qty,
      PhotoAmt: photos,
      VideoAmt: 0,
      Name: ($('estName').value || 'Kopi').trim() || 'Kopi',
      Description: $('estDesc').value || '',
      Breed1: Number($('estBreed').value),
      Breed2: 0,
      Color1: Number($('estColor').value),
      Color2: 0,
      Color3: 0,
      Gender: Number($('estGender').value),
      MaturitySize: Number($('estSize').value),
      FurLength: 1,
      Vaccinated: Number($('estVacc').value),
      Dewormed: Number($('estVacc').value),
      Sterilized: Number($('estSter').value),
      Health: Number($('estHealth').value),
      State: Number($('estState').value),
    };
  }

  function fitInlineSelects() {
    const measurer = document.createElement('span');
    measurer.style.cssText = 'position:absolute;visibility:hidden;white-space:pre;pointer-events:none;';
    document.body.appendChild(measurer);
    document.querySelectorAll('.inline-slot select').forEach((sel) => {
      const opt = sel.options[sel.selectedIndex];
      if (!opt) return;
      const cs = getComputedStyle(sel);
      measurer.style.font = cs.font;
      measurer.style.fontWeight = cs.fontWeight;
      measurer.textContent = opt.text;
      sel.style.width = `${Math.ceil(measurer.getBoundingClientRect().width) + 24}px`;
    });
    measurer.remove();
  }

  let lastEstimate = null;

  function syncWidgetPreview() {
    const box = $('widgetPreview');
    const codeEl = $('embedCodeInput');
    if (!box || !codeEl || !lastEstimate) return;

    const srcObj = state.widgetMode === 'puppy'
      ? {
          Type: 1, Age: 2, Breed1: 109, State: 41326, PhotoAmt: 6,
          Health: 1, Vaccinated: 1, Sterilized: 2, Fee: 0, Quantity: 1, Name: 'Sunny',
          Description: 'Friendly vaccinated Golden Retriever puppy in Selangor.',
        }
      : {
          Type: lastEstimate.raw.Type,
          Age: lastEstimate.raw.Age,
          Breed1: lastEstimate.raw.Breed1,
          State: lastEstimate.raw.State,
          PhotoAmt: lastEstimate.raw.PhotoAmt,
          Health: lastEstimate.raw.Health,
          Vaccinated: lastEstimate.raw.Vaccinated,
          Sterilized: lastEstimate.raw.Sterilized,
          Fee: lastEstimate.raw.Fee,
          Quantity: lastEstimate.raw.Quantity,
          Name: lastEstimate.raw.Name,
          Description: lastEstimate.raw.Description,
        };

    const wRes = window.QuietQueueEngine.predictPet({
      ...srcObj,
      VideoAmt: 0, Breed2: 0, Color1: 2, Color2: 0, Color3: 0,
      Gender: 1, MaturitySize: 2, FurLength: 1, Dewormed: srcObj.Vaccinated,
    }, MODEL);

    const pct = Math.round(wRes.p100 * 100);
    const lo = Math.round(wRes.conf80Lo);
    const hi = Math.round(wRes.conf80Hi);
    const stObj = (MODEL.ui_options.states || []).find((s) => s.id === srcObj.State);
    const stName = stObj ? stObj.name : 'Malaysia';
    const isFast = wRes.p100 < 0.25;
    const leftPct = Math.min(95, Math.max(0, (wRes.conf80Lo / 120) * 100));
    const widthPct = Math.max(4, Math.min(100 - leftPct, ((wRes.conf80Hi - wRes.conf80Lo) / 120) * 100));

    const kindEn = srcObj.Type === 2 ? 'cats' : 'dogs';
    const kindUz = srcObj.Type === 2 ? 'mushuklar' : 'itlar';
    const titleTxt = LANG === 'uz'
      ? (isFast ? `${srcObj.Name} tez uy topadi — uzoq kutayotganlarga ham ulashing` : `${srcObj.Name} kabi hayvonlar eng uzoq kutadi`)
      : (isFast ? `${srcObj.Name} will likely find a home fast — back one who waits` : `Help bridge a long wait for ${srcObj.Name} in ${stName}`);
    const badgeTxt = LANG === 'uz'
      ? `${pct}% 100+ kun xavfi · ${lo}–${hi} kun`
      : `${pct}% 100+d risk · ${lo}–${hi}d window`;
    const bodyTxt = LANG === 'uz'
      ? (isFast
          ? `${srcObj.Name} kabi yosh ${kindUz} odatda ${lo}–${hi} kunda uy topadi (atigi ${pct}% i 100+ kun qoladi). Shu sahifada turib, 100+ kun kutayotgan yakka qutqaruvchilarga DuitNow QR orqali yordam bering.`
          : `${stName} hududidagi bunday e’lonlarning ${pct}% i 100 kundan ortiq kutadi (~${Math.round(wRes.expDays)} kun, 80% oraliq ${lo}–${hi} kun). Kichik xayriya uzoq kutayotgan qutqaruvchilarga boradi.`)
      : (isFast
          ? `Listings like ${srcObj.Name} typically find homes in ${lo}–${hi} days (only ${pct}% wait past day 100). While you browse, chip in via zero-fee DuitNow QR for solo rescuers caring for older ${kindEn} past day 100.`
          : `About ${pct}% of ${kindEn} listed like this in ${stName} wait past day 100 (~${Math.round(wRes.expDays)} days, 80% conformal window ${lo}–${hi} days). A small gift supports the rescuers waiting longest.`);
    const footTxt = LANG === 'uz'
      ? 'QuietQueue vidjeti · Brauzerda hisoblandi (RM 0 server)'
      : 'QuietQueue add-on · Scored locally in browser (RM 0 server)';

    box.innerHTML = `
      <div class="w-head-row tabular">
        <h3>${titleTxt}</h3>
        <span class="w-risk-tag${isFast ? ' is-fast' : ''}">${badgeTxt}</span>
      </div>
      <p class="w-body tabular">${bodyTxt}</p>
      <div class="w-bar-track" aria-hidden="true">
        <div class="w-bar-win${isFast ? ' is-fast' : ''}" style="left:${leftPct.toFixed(1)}%;width:${widthPct.toFixed(1)}%"></div>
      </div>
      <div class="w-actions tabular">
        <div class="w-gifts">
          ${[5, 10, 25].map((v) => `<button type="button" class="w-gift-btn" data-wgive="${v}">DuitNow · RM ${v}</button>`).join('')}
        </div>
        <span class="w-foot">${footTxt}</span>
      </div>
    `;
    box.querySelectorAll('.w-gift-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const amt = Number(btn.dataset.wgive);
        $('giftCustom').value = String(amt);
        document.querySelectorAll('.amt-tab').forEach((b) => {
          b.classList.toggle('active', Number(b.dataset.amt) === amt);
        });
        updateGiveSummary();
        $('give').scrollIntoView({ behavior: REDUCED_MOTION ? 'auto' : 'smooth' });
      });
    });

    const q = new URLSearchParams();
    ['Type', 'Age', 'Breed1', 'State', 'PhotoAmt', 'Health', 'Vaccinated', 'Sterilized', 'Fee', 'Quantity', 'Name']
      .forEach((k) => q.set(k, String(srcObj[k])));
    const publicBase = window.location.href.startsWith('http')
      ? window.location.href.replace(/[#?].*$/, '').replace(/[^/]*$/, '')
      : 'https://quietqueue-demo.pages.dev/';
    codeEl.value = `<iframe src="${publicBase}widget.html?${q.toString()}" width="100%" height="215" style="border:0" loading="lazy" title="QuietQueue PetFinder.my add-on"></iframe>`;
  }

  function runEstimate() {
    fitInlineSelects();
    const raw = readEstimatorInput();
    const res = window.QuietQueueEngine.predictPet(raw, MODEL);
    const drivers = window.QuietQueueEngine.explainPet(raw, MODEL);
    lastEstimate = { raw, res, drivers };

    const pct100 = Math.round(res.p100 * 100);
    const big = $('estBigPct');
    big.textContent = `${pct100}%`;
    big.classList.remove('is-high', 'is-low');
    if (res.tier === 'high') big.classList.add('is-high');
    if (res.tier === 'lower') big.classList.add('is-low');

    const pinPct = Math.min(100, Math.max(0, (res.expDays / 120) * 100));
    const loPct = Math.min(98, Math.max(0, (res.conf80Lo / 120) * 100));
    const hiPct = Math.min(100, Math.max(loPct + 2.5, (res.conf80Hi / 120) * 100));
    $('horizonPin').style.left = `${pinPct.toFixed(1)}%`;
    $('horizonRange').style.left = `${loPct.toFixed(1)}%`;
    $('horizonRange').style.width = `${(hiPct - loPct).toFixed(1)}%`;

    $('hP7').textContent = `${Math.round(res.p7 * 100)}%`;
    $('hP30').textContent = `${Math.round(res.p30 * 100)}%`;
    $('estDaysLabel').textContent = T.daysSummary(res.expDays, Math.round(res.conf80Lo), Math.round(res.conf80Hi));

    const drvEl = $('estDrivers');
    if (drvEl) {
      if (drivers.length) {
        drvEl.textContent = T.driversPrefix + drivers.map((d) => {
          const sign = d.deltaPp >= 0 ? '+' : '';
          return `${DRIVER_NAMES[d.key] || d.key} (${sign}${d.deltaPp.toFixed(1)} pp)`;
        }).join(' · ');
      } else {
        drvEl.textContent = T.driversBalanced;
      }
    }

    const oodBox = $('oodBox');
    if (res.isOod) {
      oodBox.style.display = 'block';
      oodBox.textContent = T.oodMsg(
        Math.round(res.conf80Lo), Math.round(res.conf80Hi),
        Math.round(res.conf90Lo), Math.round(res.conf90Hi)
      );
    } else {
      oodBox.style.display = 'none';
    }

    if (raw.Sterilized === 1 && raw.Age >= 12) {
      $('estTip').textContent = T.tipSterilizedCaseMix;
    } else if (raw.PhotoAmt <= 1) {
      $('estTip').textContent = T.tipObservationalPhotos;
    } else {
      $('estTip').textContent = T.tipGeneral;
    }

    syncWidgetPreview();
  }

  /* ---------- CHAPTER 5: CSR MICRO-SPONSOR CALCULATOR ---------- */
  function updateCsrUI() {
    const rm = state.csrBudget;
    $('csrVal').textContent = formatRMInt(rm);
    const checks = Math.round(rm / CREDIT_PER_CHECK);
    const pets = rm / 60.0;
    $('csrChecks').textContent = T.csrChecks(checks);
    $('csrPetsFunded').textContent = T.csrPets(pets);
  }

  /* ---------- CHAPTER 6: GIVING SLIP, SCANNABLE QR & AUDIT CSV ---------- */
  function computeGiftNumbers() {
    let amt = Number($('giftCustom').value);
    if (!Number.isFinite(amt) || amt < 1) {
      amt = 1;
      $('giftCustom').value = '1';
    }
    state.giftAmount = amt;
    const isFpx = state.giftRail === 'fpx';
    const fee = isFpx ? FPX_FLAT_FEE : 0.0;
    const pay = isFpx && state.coverFee ? amt + fee : amt;
    const net = isFpx ? (state.coverFee ? amt : Math.max(0, amt - fee)) : amt;
    return { amt, isFpx, fee, pay, net };
  }

  function renderRecipientPreview() {
    const ul = $('giveRecipients');
    if (!ul || !lastAllocations.length) return;
    const g = computeGiftNumbers();
    if (g.net < 0.5) {
      ul.innerHTML = '';
      return;
    }
    const total = lastAllocations.reduce((a, b) => a + b, 0) || 1;
    const top4 = RESCUERS.map((r, i) => ({ r, share: g.net * (lastAllocations[i] / total) }))
      .sort((a, b) => b.share - a.share)
      .slice(0, 4);
    ul.innerHTML = `<li class="rec-head">${T.recipientsTitle}</li>` + top4.map((item) => {
      const lbl = item.r.isCustom ? `${item.r.customName} (${item.r.state})` : `${item.r.state} · ${tierLabel(item.r.tier)}`;
      return `<li><span>${lbl}</span><strong>${formatRM(item.share)}</strong></li>`;
    }).join('');
  }

  function updateGiveSummary() {
    const g = computeGiftNumbers();
    $('fpxFeeRow').style.display = g.isFpx ? 'block' : 'none';
    $('giveWarn').textContent = (g.isFpx && g.net < 1) ? T.fpxMinWarn : '';
    $('giveSubmit').disabled = (g.isFpx && g.net < 1);
    $('giveSummary').innerHTML = g.isFpx
      ? T.giveSummaryFpx(g.pay, g.fee, g.net)
      : T.giveSummaryDuitNow(g.amt);

    const qrText = `QuietQueue Demo (${g.isFpx ? 'FPX' : 'DuitNow QR'}) · Net RM ${g.net.toFixed(2)} · 14 MY States`;
    $('qrPlate').innerHTML = window.QuietQueueEngine.makeQrSvg(qrText, 74, '#16120e', '#faf4eb');
    renderRecipientPreview();
  }

  /* ---------- INIT ---------- */
  async function init() {
    loadSaved();
    setupInputActivityTracker();
    await loadData();
    RESCUERS = COHORT.rescuers.slice();
    PAIRS = COHORT.pairs.slice();

    const states = Array.from(new Set(RESCUERS.map((r) => r.state))).sort();
    $('stateFilter').innerHTML = `<option value="ALL">${T.allStates}</option>` +
      states.map((s) => `<option value="${s}">${s}</option>`).join('');

    // Wire Chapter 2
    $('pairA').addEventListener('click', (e) => handlePick('A', e));
    $('pairB').addEventListener('click', (e) => handlePick('B', e));
    $('nextPairBtn').addEventListener('click', () => {
      state.pairOffset += 1;
      saveState();
      renderPair(true);
    });
    $('shareCheckBtn').addEventListener('click', () => {
      const played = Math.max(1, state.playedToday);
      const txt = T.shareText(state.correctToday, state.modelCorrectToday, played, state.creditsUnlocked);
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(txt).catch(() => {});
      }
      $('shareToast').textContent = T.copied;
      setTimeout(() => { $('shareToast').textContent = ''; }, 3500);
    });
    $('resetDemoBtn').addEventListener('click', () => {
      state.playedToday = 0;
      state.correctToday = 0;
      state.modelCorrectToday = 0;
      state.creditsUnlocked = 0;
      state.checkHistory = [];
      state.pairOffset = (state.pairOffset + 1) % PAIRS.length;
      saveState();
      renderPair(true);
    });

    // Wire Chapter 3
    $('budgetSlider').addEventListener('input', (e) => {
      state.budget = Number(e.target.value);
      syncBudgetUI();
      renderSplit(false);
    });
    document.querySelectorAll('.preset-tab').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.budget = Number(btn.dataset.budget);
        syncBudgetUI();
        renderSplit(false);
      });
    });
    $('equitySlider').addEventListener('input', (e) => {
      state.equity = Number(e.target.value);
      $('equityVal').textContent = state.equity.toFixed(2);
      renderSplit(false);
    });
    $('sharpSlider').addEventListener('input', (e) => {
      state.sharpness = Number(e.target.value);
      $('sharpVal').textContent = state.sharpness.toFixed(1);
      renderSplit(false);
    });
    $('stateFilter').addEventListener('change', (e) => {
      state.stateFilter = e.target.value;
      renderSplit(true);
    });
    $('soloToggle').addEventListener('change', (e) => {
      state.soloOnly = e.target.checked;
      renderSplit(true);
    });
    $('sortQQ').addEventListener('click', () => {
      state.sortMode = 'quietqueue';
      $('sortQQ').classList.add('active');
      $('sortUsual').classList.remove('active');
      renderSplit(true);
    });
    $('sortUsual').addEventListener('click', () => {
      state.sortMode = 'usual';
      $('sortUsual').classList.add('active');
      $('sortQQ').classList.remove('active');
      renderSplit(true);
    });

    // Wire Chapter 4
    populateEstimatorOptions();
    $('estType').addEventListener('change', () => {
      updateBreedOptions();
      runEstimate();
    });
    ['estAge', 'estPhotos', 'estFee', 'estQty', 'estBreed', 'estColor', 'estGender', 'estSize', 'estVacc', 'estSter', 'estHealth', 'estState', 'estName', 'estDesc']
      .forEach((id) => {
        $(id).addEventListener('input', runEstimate);
        $(id).addEventListener('change', runEstimate);
      });
    $('addPoolBtn').addEventListener('click', () => {
      if (!lastEstimate) return;
      const stObj = MODEL.ui_options.states.find((s) => s.id === lastEstimate.raw.State);
      const stName = stObj ? stObj.name : 'Melaka';
      const customRec = {
        id: 'CUSTOM-PREVIEW',
        isCustom: true,
        customName: lastEstimate.raw.Name,
        label: `${lastEstimate.raw.Name} (${stName})`,
        state: stName,
        tier: 'Solo',
        listings: Math.max(1, Math.round(lastEstimate.raw.Quantity)),
        risk: lastEstimate.res.p100,
        actual_stuck: lastEstimate.res.p100,
        avg_photos: lastEstimate.raw.PhotoAmt,
        exp_days: lastEstimate.res.expDays,
      };
      const existingIdx = RESCUERS.findIndex((r) => r.isCustom);
      if (existingIdx >= 0) RESCUERS.splice(existingIdx, 1);
      RESCUERS.unshift(customRec);

      if (state.stateFilter !== 'ALL' && state.stateFilter !== stName) {
        state.stateFilter = 'ALL';
        $('stateFilter').value = 'ALL';
      }
      renderSplit(true);
      $('addPoolNote').innerHTML = `${T.addedToPool(lastEstimate.raw.Name, lastAllocations[0])} <a href="#split" class="jump-ledger-link">${T.viewInLedger}</a>`;
    });

    // Wire Chapter 5 (PetFinder Add-On & CSR Pool)
    $('widgetModeCurrent').addEventListener('click', () => {
      state.widgetMode = 'current';
      $('widgetModeCurrent').classList.add('active');
      $('widgetModePuppy').classList.remove('active');
      syncWidgetPreview();
    });
    $('widgetModePuppy').addEventListener('click', () => {
      state.widgetMode = 'puppy';
      $('widgetModePuppy').classList.add('active');
      $('widgetModeCurrent').classList.remove('active');
      syncWidgetPreview();
    });
    $('copyEmbedBtn').addEventListener('click', () => {
      const code = $('embedCodeInput').value;
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(code).catch(() => {});
      }
      $('copyEmbedBtn').textContent = T.embedCopied;
      setTimeout(() => { $('copyEmbedBtn').textContent = T.embedCopyDefault; }, 2200);
    });
    $('csrSlider').addEventListener('input', (e) => {
      state.csrBudget = Number(e.target.value);
      updateCsrUI();
    });
    $('addCsrBtn').addEventListener('click', () => {
      state.budget += state.csrBudget;
      syncBudgetUI();
      renderSplit(true);
      $('csrConfirm').textContent = T.csrAdded(state.csrBudget);
    });

    // Wire Chapter 6 (Giving Slip & CSV Receipt)
    document.querySelectorAll('.amt-tab').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.amt-tab').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        $('giftCustom').value = btn.dataset.amt;
        updateGiveSummary();
      });
    });
    $('giftCustom').addEventListener('input', () => {
      document.querySelectorAll('.amt-tab').forEach((b) => b.classList.remove('active'));
      updateGiveSummary();
    });
    document.querySelectorAll('input[name="rail"]').forEach((r) => {
      r.addEventListener('change', (e) => {
        state.giftRail = e.target.value;
        updateGiveSummary();
      });
    });
    $('coverFeeCheck').addEventListener('change', (e) => {
      state.coverFee = e.target.checked;
      updateGiveSummary();
    });
    $('giveSubmit').addEventListener('click', () => {
      const g = computeGiftNumbers();
      if (g.net < 1) return;
      const recId = 'QQ-' + Date.now().toString(36).toUpperCase().slice(-6);
      state.receipts.push({
        id: recId,
        timestamp: new Date().toISOString(),
        rail: g.isFpx ? 'FPX_Billplz' : 'DuitNow_QR',
        paid_rm: g.pay,
        fee_rm: g.fee,
        net_fund_rm: g.net,
      });
      state.budget = Math.round((state.budget + g.net) * 100) / 100;
      syncBudgetUI();
      renderSplit(true);
      const soloCount = RESCUERS.filter((r) => r.listings === 1).length;
      $('giveConfirm').textContent = T.giveDone(g.net, recId, soloCount);
      $('downloadReceiptBtn').style.display = 'inline-flex';
    });
    $('downloadReceiptBtn').addEventListener('click', () => {
      if (!state.receipts.length) return;
      const lines = ['receipt_id,timestamp_utc,payment_rail,paid_rm,gateway_fee_rm,net_to_rescuers_rm'];
      state.receipts.forEach((r) => {
        lines.push(`${r.id},${r.timestamp},${r.rail},${r.paid_rm.toFixed(2)},${r.fee_rm.toFixed(2)},${r.net_fund_rm.toFixed(2)}`);
      });
      const blob = new Blob([lines.join('\n') + '\n'], { type: 'text/csv;charset=utf-8' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'quietqueue-simulated-receipts.csv';
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1200);
    });

    // Support ?give=AMOUNT deep link from widget.html
    const urlGive = Number(new URLSearchParams(window.location.search).get('give'));
    if (Number.isFinite(urlGive) && urlGive >= 1 && urlGive <= 50000) {
      $('giftCustom').value = String(urlGive);
      document.querySelectorAll('.amt-tab').forEach((b) => {
        b.classList.toggle('active', Number(b.dataset.amt) === urlGive);
      });
    }

    renderPair(false);
    syncBudgetUI();
    renderSplit(false);
    runEstimate();
    updateCsrUI();
    if (document.fonts && document.fonts.ready) {
      document.fonts.ready.then(fitInlineSelects);
    }
    updateGiveSummary();
    setupReveal();
  }

  document.addEventListener('DOMContentLoaded', init);
})();
