"""
Generate studio neural English voiceover (edge-tts), loudness-normalized WAV (-16 LUFS),
exact word-timed captions (faster-whisper in video-tools venv, +100ms lookahead -> .json & .srt),
and 1920x1080 Kaggle Media Gallery screenshots of QuietQueue v8.
"""
from __future__ import annotations
import asyncio
import json
import subprocess
from pathlib import Path
import edge_tts
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent.parent
BUILD = ROOT / "video" / "build"
MEDIA = ROOT / "submission" / "media"
BUILD.mkdir(parents=True, exist_ok=True)
MEDIA.mkdir(parents=True, exist_ok=True)

WHISPER_PY = Path(r"C:\Users\Dosjan\AppData\Local\video-tools\.venv\Scripts\python.exe")
IMPECCABLE_CMD = Path(r"C:\Users\Dosjan\.gemini\config\skills\impeccable\scripts\impeccable.cmd")
VOICE_CANDIDATES = [
    "en-US-BrianMultilingualNeural",
    "en-US-GuyNeural",
    "en-US-ChristopherNeural",
    "en-US-AndrewMultilingualNeural",
]

SCENES = [
    (
        "s01_hook",
        "On PetFinder dot my, sixty-eight percent of rescuers post just a single animal — "
        "and forty-four percent of their pets wait past day one hundred, more than double the rate at large shelters. "
        "A plain Donate button misses these solo volunteers. We built QuietQueue to fund them automatically, with zero server or A.I. bill.",
    ),
    (
        "s02_check",
        "First, the Daily Check. Visitors compare two rescue profiles and spot which animal waited past day one hundred. "
        "Our seventy-five-tree monotone model scores both pets right inside the browser and highlights the main wait drivers. "
        "Each answer verified by our five-rule behavioral bot filter unlocks five sen from a local sponsor pool, while fast scripts and headless bots earn nothing.",
    ),
    (
        "s03_ledger",
        "Second, the Monthly Fund Ledger. Instead of letting listing volume decide, QuietQueue solves a concave proportional-fairness program in the browser via K.K.T. bisection. "
        "Tested out-of-fold across all five thousand five hundred ninety-five rescuers, it more than doubles funds reaching pets that truly waited past day one hundred, reaches all fourteen Malaysian states, and scales smoothly from one hundred to one hundred thousand ringgit.",
    ),
    (
        "s04_estimator",
        "Third, any fresh listing can be tested in plain English. Changing age, breed, state, photos, or injury updates our monotone survival model in under a millisecond, "
        "displaying an out-of-fold calibrated eighty percent shortest conformal wait window — from three to twenty-three days for a young puppy up to ninety-four to one hundred seventeen days for an older Melaka rescue — and pins the pet straight into the live ledger.",
    ),
    (
        "s05_addon_qr",
        "Fourth, a one-line embeddable PetFinder add-on turns popular puppy traffic into micro-sponsorships for waiting seniors, backed by a transparent monthly C.S.R. cap for Malaysian vet clinics and pet shops. "
        "At checkout, we compare zero-fee charity DuitNow Q.R. against flat one-ringgit-thirty-five F.P.X. fees that take twenty-seven percent of a five-ringgit gift, render a real scannable Q.R. code, and export an audit receipt C.S.V.",
    ),
    (
        "s06_validation",
        "Every result is reproduced end-to-end in our public Kaggle Notebook across fourteen thousand nine hundred ninety-three listings grouped by rescuer: "
        "point-seven-five R.O.C. A.U.C. with zero future-count leakage, Simpson's paradox and within-rescuer fixed-effects checks, and about two hundred seventy-seven ringgit netted per thousand monthly users at zero hosting cost. QuietQueue funds the pets nobody sees.",
    ),
]


async def synth_segments():
    seg_meta = []
    concat_lines = []
    silence_wav = BUILD / "pause_350ms.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono", "-t", "0.35", str(silence_wav)],
        check=True,
    )

    cur_time = 0.25
    lead_wav = BUILD / "lead_250ms.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono", "-t", "0.25", str(lead_wav)],
        check=True,
    )
    concat_lines.append(f"file '{lead_wav.as_posix()}'")

    chosen_voice = VOICE_CANDIDATES[0]
    for idx, (sid, text) in enumerate(SCENES):
        raw_mp3 = BUILD / f"{sid}_raw.mp3"
        trim_wav = BUILD / f"{sid}.wav"
        if not (trim_wav.exists() and trim_wav.stat().st_size > 20000):
            voices_to_try = [chosen_voice] + [v for v in VOICE_CANDIDATES if v != chosen_voice]
            saved = False
            last_err = None
            for v_name in voices_to_try:
                for attempt in range(4):
                    try:
                        if raw_mp3.exists():
                            raw_mp3.unlink()
                        comm = edge_tts.Communicate(text, v_name, rate="-3%")
                        await asyncio.wait_for(comm.save(str(raw_mp3)), timeout=25.0)
                        if raw_mp3.exists() and raw_mp3.stat().st_size > 1000:
                            chosen_voice = v_name
                            saved = True
                            break
                    except Exception as exc:
                        last_err = exc
                        print(f"  retry {sid} ({v_name}, attempt {attempt+1}): {exc}", flush=True)
                        await asyncio.sleep(1.5 * (attempt + 1))
                if saved:
                    break
            if not saved:
                raise RuntimeError(f"TTS failed for {sid}: {last_err}")

            # Trim leading/trailing silence and convert to 24kHz mono WAV
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error", "-i", str(raw_mp3),
                    "-af", "silenceremove=start_periods=1:start_silence=0.05:start_threshold=-45dB,areverse,silenceremove=start_periods=1:start_silence=0.08:start_threshold=-45dB,areverse",
                    "-ar", "24000", "-ac", "1", str(trim_wav),
                ],
                check=True,
            )
        probe = subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(trim_wav)],
            text=True,
        ).strip()
        dur = float(probe)
        start_t = cur_time
        end_t = start_t + dur
        seg_meta.append({
            "id": sid,
            "index": idx,
            "text": text,
            "audio_start": round(start_t, 3),
            "audio_end": round(end_t, 3),
            "duration": round(dur, 3),
        })
        concat_lines.append(f"file '{trim_wav.as_posix()}'")
        concat_lines.append(f"file '{silence_wav.as_posix()}'")
        cur_time = end_t + 0.35
        print(f"VO {sid}: {dur:.2f}s ({start_t:.2f}s -> {end_t:.2f}s)")

    tail_wav = BUILD / "tail_600ms.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono", "-t", "0.60", str(tail_wav)],
        check=True,
    )
    concat_lines.append(f"file '{tail_wav.as_posix()}'")

    list_txt = BUILD / "concat_list.txt"
    list_txt.write_text("\n".join(concat_lines), encoding="utf-8")

    merged_raw = BUILD / "vo_merged_raw.wav"
    vo_final = BUILD / "voiceover_full.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(list_txt), "-c", "copy", str(merged_raw)],
        check=True,
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-i", str(merged_raw),
            "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
            "-ar", "48000", "-ac", "2", str(vo_final),
        ],
        check=True,
    )
    total_dur = float(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(vo_final)],
            text=True,
        ).strip()
    )
    print(f"TOTAL VOICEOVER DURATION: {total_dur:.2f}s")
    (BUILD / "scenes_meta.json").write_text(json.dumps({"total_duration": round(total_dur, 3), "scenes": seg_meta}, indent=2), encoding="utf-8")
    return vo_final


def transcribe_word_captions(vo_final: Path):
    """Run faster-whisper inside dedicated video-tools venv for exact word timestamps + +100ms lookahead."""
    whisper_code = r"""
import json, subprocess, sys
import numpy as np
from pathlib import Path
from faster_whisper import WhisperModel

wav_path = Path(sys.argv[1])
out_json = Path(sys.argv[2])
out_srt  = Path(sys.argv[3])

pcm = subprocess.check_output(
    ["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav_path), "-ar", "16000", "-ac", "1", "-f", "s16le", "-"]
)
audio_np = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0

model = WhisperModel("base.en", device="cpu", compute_type="int8")
segments, _ = model.transcribe(audio_np, word_timestamps=True, vad_filter=True)

words_out = []
for seg in segments:
    for w in (seg.words or []):
        txt = w.word.strip()
        if not txt:
            continue
        # +100ms lookahead (subtract 0.10s from start) so captions never lag behind speech
        st = max(0.0, float(w.start) - 0.10)
        en = max(st + 0.12, float(w.end) - 0.04)
        words_out.append({
            "text": " " + txt if words_out else txt,
            "startMs": round(st * 1000),
            "endMs": round(en * 1000),
            "timestampMs": round(st * 1000),
            "confidence": round(float(w.probability), 3),
        })

out_json.write_text(json.dumps(words_out, indent=2), encoding="utf-8")

# Group into crisp 7-9 word subtitle phrases for .srt and video overlay
phrases = []
buf = []
for w in words_out:
    buf.append(w)
    clean = w["text"].strip()
    dur_ms = buf[-1]["endMs"] - buf[0]["startMs"]
    if len(buf) >= 8 or (len(buf) >= 4 and clean.endswith((".", "—", "?", "!", ":"))) or dur_ms >= 3200:
        phrases.append({
            "start": round(buf[0]["startMs"] / 1000.0, 3),
            "end": round(buf[-1]["endMs"] / 1000.0, 3),
            "text": "".join(x["text"] for x in buf).strip(),
        })
        buf = []
if buf:
    phrases.append({
        "start": round(buf[0]["startMs"] / 1000.0, 3),
        "end": round(buf[-1]["endMs"] / 1000.0, 3),
        "text": "".join(x["text"] for x in buf).strip(),
    })

# Ensure non-overlapping sequential subtitle cues
for i in range(len(phrases) - 1):
    if phrases[i]["end"] > phrases[i + 1]["start"]:
        phrases[i]["end"] = round(max(phrases[i]["start"] + 0.2, phrases[i + 1]["start"] - 0.02), 3)

def fmt_srt(sec):
    ms = int(round(sec * 1000))
    h = ms // 3600000; ms %= 3600000
    m = ms // 60000; ms %= 60000
    s = ms // 1000; ms %= 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

srt_lines = []
for idx, p in enumerate(phrases, 1):
    srt_lines.append(f"{idx}\n{fmt_srt(p['start'])} --> {fmt_srt(p['end'])}\n{p['text']}\n")
out_srt.write_text("\n".join(srt_lines), encoding="utf-8")
(out_json.parent / "phrases.json").write_text(json.dumps(phrases, indent=2), encoding="utf-8")
print(f"Transcribed {len(words_out)} words -> {len(phrases)} caption cues")
"""
    script_file = BUILD / "_run_whisper.py"
    script_file.write_text(whisper_code, encoding="utf-8")
    subprocess.run(
        [
            str(WHISPER_PY),
            str(script_file),
            str(vo_final),
            str(ROOT / "video" / "quietqueue-captions.json"),
            str(ROOT / "video" / "quietqueue-demo.srt"),
        ],
        check=True,
    )
    # Move phrases.json to BUILD
    phr = ROOT / "video" / "phrases.json"
    if phr.exists():
        phr.replace(BUILD / "phrases.json")


def capture_1080p_gallery_screens():
    """Capture crisp 1920x1080 full-page render of dist-public/index.html and slice clean 16:9 section screenshots."""
    subprocess.run(
        [
            str(IMPECCABLE_CMD), "shot", str(ROOT / "dist-public" / "index.html"),
            "--viewport", "1920x1080", "--full", "--out", str(BUILD),
        ],
        check=True,
    )
    full_img = Image.open(BUILD / "1920x1080-full.png").convert("RGB")
    W, H = full_img.size
    print(f"Captured 1920px full-page master: {W}x{H}")

    # Find exact vertical transitions by background luminance (Dark Hero/Check -> Paper Ledger -> Dark Estimator -> Paper Addon -> Dark Give)
    arr = full_img.resize((64, H)).convert("L")
    row_means = [sum(arr.getpixel((x, y)) for x in range(64)) / 64.0 for y in range(H)]
    # Identify light paper bands (mean luminance > 170)
    light_rows = [y for y, m in enumerate(row_means) if m > 170]
    # Split light_rows into Chapter 3 (Ledger) and Chapter 5 (Add-on & CSR)
    gaps = [i for i in range(1, len(light_rows)) if light_rows[i] - light_rows[i - 1] > 50]
    if gaps:
        p1_start, p1_end = light_rows[0], light_rows[gaps[0] - 1]
        p2_start, p2_end = light_rows[gaps[0]], light_rows[-1]
    else:
        p1_start, p1_end, p2_start, p2_end = 1900, 3200, 4200, 5000

    print(f"Detected Paper Chapter 3: y={p1_start}..{p1_end}, Paper Chapter 5: y={p2_start}..{p2_end}")

    def crop_1080(y0: int, name: str):
        y0_c = max(0, min(H - 1080, int(y0)))
        crop = full_img.crop((0, y0_c, 1920, y0_c + 1080))
        crop.save(MEDIA / name, "PNG", optimize=True)
        crop.save(BUILD / name, "JPEG", quality=92)
        print(f"Saved 1920x1080 gallery frame: {name} (y={y0_c}..{y0_c+1080})")

    crop_1080(0, "01_cover_hero.png")
    crop_1080(max(0, p1_start - 1040), "02_daily_check_pair.png")
    crop_1080(p1_start + 20, "03_fair_fund_ledger.png")
    crop_1080(p1_end + 30, "04_sentence_survival_estimator.png")
    crop_1080(p2_start, "05_petfinder_addon_and_csr.png")
    crop_1080(p2_end + 10, "06_duitnow_qr_checkout.png")


if __name__ == "__main__":
    vo = asyncio.run(synth_segments())
    transcribe_word_captions(vo)
    capture_1080p_gallery_screens()
