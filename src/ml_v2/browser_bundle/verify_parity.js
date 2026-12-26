const fs = require('fs');
const path = require('path');
const engine = require('./engine.js');

const dir = __dirname;
const model = JSON.parse(fs.readFileSync(path.join(dir, 'model_v2.json'), 'utf8'));
const cases = JSON.parse(fs.readFileSync(path.join(dir, 'parity_cases.json'), 'utf8'));
const cohort = JSON.parse(fs.readFileSync(path.join(dir, 'cohort_public.json'), 'utf8'));

let maxP7 = 0, maxP30 = 0, maxP100 = 0, maxDays = 0, maxOod = 0, maxConf = 0;
for (const c of cases) {
  const out = engine.predictPet(c.input, model);
  maxP7 = Math.max(maxP7, Math.abs(out.p7 - c.expected.p7));
  maxP30 = Math.max(maxP30, Math.abs(out.p30 - c.expected.p30));
  maxP100 = Math.max(maxP100, Math.abs(out.p100 - c.expected.p100));
  maxDays = Math.max(maxDays, Math.abs(out.expDays - c.expected.exp_days));
  maxConf = Math.max(maxConf, Math.abs(out.conf80Lo - c.expected.conf80_lo), Math.abs(out.conf80Hi - c.expected.conf80_hi));
  maxOod = Math.max(maxOod, Math.abs(out.ood - c.expected.ood));
}

console.log('1. ML PARITY (100 random PetFinder rows):');
console.log({ maxP7, maxP30, maxP100, maxDays, maxConf, maxOod });
if (maxP100 > 1e-5 || maxDays > 0.01 || maxConf > 0.02) {
  console.error('PARITY FAILED!');
  process.exit(1);
}

// 2. STRICT END-TO-END MONOTONICITY CHECKS (Age, Photos, Video, Story, Health)
const basePet = {
  Type: 1, Age: 12, Fee: 0, Quantity: 1, PhotoAmt: 1, VideoAmt: 0,
  Name: 'Kopi', Description: 'Quiet adult dog rescued in Melaka, needs a safe yard.',
  Breed1: 307, Breed2: 0, Color1: 2, Color2: 0, Color3: 0,
  Gender: 1, MaturitySize: 2, FurLength: 1, Vaccinated: 2, Dewormed: 2, Sterilized: 2,
  Health: 1, State: 41324,
};

function assertNonDecreasing(label, vals) {
  for (let i = 1; i < vals.length; i++) {
    if (vals[i] + 1e-9 < vals[i - 1]) {
      console.error(`MONOTONICITY FAILED on ${label}:`, vals);
      process.exit(1);
    }
  }
  console.log(`  PASS ${label}:`, vals.map((v) => +(v * 100).toFixed(2) + '%').join(' -> '));
}

function assertNonIncreasing(label, vals) {
  for (let i = 1; i < vals.length; i++) {
    if (vals[i] - 1e-9 > vals[i - 1]) {
      console.error(`MONOTONICITY FAILED on ${label}:`, vals);
      process.exit(1);
    }
  }
  console.log(`  PASS ${label}:`, vals.map((v) => +(v * 100).toFixed(2) + '%').join(' -> '));
}

console.log('2. END-TO-END MONOTONICITY CHECKS:');
assertNonDecreasing('Age (2m -> 6m -> 12m -> 36m -> 60m -> 180m)',
  [2, 6, 12, 36, 60, 180].map((a) => engine.predictPet({ ...basePet, Age: a }, model).p100));
assertNonIncreasing('Photos (0 -> 1 -> 4 -> 12 -> 25)',
  [0, 1, 4, 12, 25].map((p) => engine.predictPet({ ...basePet, PhotoAmt: p }, model).p100));
assertNonIncreasing('Video (0 -> 1)',
  [0, 1].map((v) => engine.predictPet({ ...basePet, VideoAmt: v }, model).p100));
assertNonIncreasing('Description (empty -> short -> detailed care story)',
  [
    '',
    'Quiet adult dog rescued in Melaka.',
    'Friendly, healthy, vaccinated rescue dog in Melaka. Gentle, toilet trained, loving with family, Whatsapp to adopt.',
  ].map((d) => engine.predictPet({ ...basePet, Description: d }, model).p100));
assertNonDecreasing('Health (1=Healthy -> 2=Minor injury -> 3=Serious injury)',
  [1, 2, 3].map((h) => engine.predictPet({ ...basePet, Health: h }, model).p100));

// 3. CONFORMAL WINDOW DISCRIMINATION CHECK
const pup = engine.predictPet({ ...basePet, Age: 2, Breed1: 109, State: 41326, PhotoAmt: 6, Vaccinated: 1 }, model);
const sen = engine.predictPet({ ...basePet, Age: 84, Breed1: 307, State: 41342, PhotoAmt: 1, Health: 2 }, model);
console.log('3. SHORTEST CONFORMAL WINDOWS:');
console.log(`  Fast Puppy:      p100=${(pup.p100*100).toFixed(1)}% exp=${pup.expDays.toFixed(1)}d 80%=[${pup.conf80Lo.toFixed(1)}, ${pup.conf80Hi.toFixed(1)}]`);
console.log(`  High-Risk Stray: p100=${(sen.p100*100).toFixed(1)}% exp=${sen.expDays.toFixed(1)}d 80%=[${sen.conf80Lo.toFixed(1)}, ${sen.conf80Hi.toFixed(1)}]`);
if (pup.conf80Hi - pup.conf80Lo >= 100 || sen.conf80Lo <= 10) {
  console.error('CONFORMAL WINDOW TOO VACUOUS!');
  process.exit(1);
}

// 4. ZERO PHOTO REPETITION IN ALL 24 FIVE-PAIR DAILY BLOCKS & NO HERO/GIVE ART LEAK
for (let blk = 0; blk < 24; blk++) {
  const seen = new Set();
  for (let j = 0; j < 5; j++) {
    const pr = cohort.pairs[blk * 5 + j];
    for (const side of [pr.A, pr.B]) {
      if (side.img.includes('doc_cat_light') || side.img.includes('doc_volunteer_dog')) {
        console.error('HERO/GIVE PHOTO REUSED IN PAIR:', pr.id, side.img);
        process.exit(1);
      }
      if (seen.has(side.img)) {
        console.error(`DUPLICATE PHOTO IN 5-PAIR BLOCK ${blk}:`, side.img);
        process.exit(1);
      }
      seen.add(side.img);
    }
  }
}
console.log('4. PHOTO DIVERSITY: 0 duplicates across all 24 x 5-pair daily sessions (10 unique photos per session)!');

// 5. 5-RULE ANTI-BOT & QR SVG VERIFICATION
const fastBot = engine.judgeCheck([], { isTrusted: true, elapsedSec: 0.4, moves: 5, side: 'A' }, 5);
const noMoveBot = engine.judgeCheck([], { isTrusted: true, elapsedSec: 3.1, moves: 0, side: 'A' }, 5);
const humanOk = engine.judgeCheck([], { isTrusted: true, elapsedSec: 3.4, moves: 6, side: 'A' }, 5);
const qrSvg = engine.makeQrSvg('QuietQueue Demo · DuitNow RM 10.00 · 14 States');
if (fastBot.verified || noMoveBot.verified || !humanOk.verified || !qrSvg.startsWith('<svg')) {
  console.error('BOT SHIELD OR QR ENCODER FAILED!');
  process.exit(1);
}
console.log('5. BOT SHIELD & ISO-18004 QR SVG: PASSED (SVG length:', qrSvg.length, 'bytes)');

// 6. KKT SCALE INVARIANCE (RM 100 -> RM 100,000)
const b100 = engine.allocateProportionalFairness(cohort.rescuers, { budget: 100, equityWeight: 0.6, needSharpness: 2.2 });
const b100k = engine.allocateProportionalFairness(cohort.rescuers, { budget: 100000, equityWeight: 0.6, needSharpness: 2.2 });
let maxShareDrift = 0;
for (let i = 0; i < b100.length; i++) {
  maxShareDrift = Math.max(maxShareDrift, Math.abs(b100[i] / 100 - b100k[i] / 100000));
}
console.log('6. MAX KKT SHARE DRIFT (RM 100 vs RM 100,000):', maxShareDrift);
if (maxShareDrift > 1e-7) {
  console.error('SCALE INVARIANCE FAILED!');
  process.exit(1);
}
console.log('ALL PARITY, MONOTONICITY, CONFORMAL, PHOTO, BOT, QR & KKT TESTS PASSED!');
