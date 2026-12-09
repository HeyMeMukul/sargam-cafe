# Sargam Cafe

> Raga-aware transcription: find the Sa and the thaat, lift the sung line out of the mix, keep the meend and the kan, play it back on a piano. MIT licensed.

[![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE) [![python](https://img.shields.io/badge/audio-CREPE_%2B_Demucs-blue)](backend/) [![piano](https://img.shields.io/badge/piano-Tone.js-blue)](main.js)

I play bansuri. The transcription tools I tried handle Western pop well and Indian film music badly: they hear the harmonium, flatten a glide into one note, and return MIDI that sounds like typing.

So the method is the reverse of theirs: **separate the voice, trace f0 every 5 ms, decode notes from measured pitch, and only then name them against a thaat.**

## Contents

- [Output](#what-comes-out) · [Why naive fails](#why-the-naive-approach-fails) · [Pipeline](#how-it-works) · [Note event](#one-note-event) · [Run it](#run-it) · [Limits](#what-it-does-not-do) — 60-second version: **backend separates voice → traces pitch → decodes notes with cents kept; frontend plays Faithful (audit) vs Song-like (ornaments) on piano.**

The played pitch is never snapped to the scale. A note's `midi` is `round(median(raw curve))`, and `raw_midi_float` and `cents_deviation` keep what the rounding discarded, so a singer who sits 40 cents flat stays visibly flat instead of being corrected.

## What comes out

`root`, `thaat` (a Hindustani parent scale) and a confidence; a chord track with left-hand voicings; a monophonic melody, one event per sung note; and a piano arrangement of melody, bass, inner tones and fills. The melody is the contract, so it gets a schema below.

## Why the naive approach fails

- **The harmonium wins the chroma.** A whole-track chroma is dominated by whatever is loudest and most constant, and in a film mix that is the harmonium, not the voice. Key detection on chroma alone reports the accompaniment's key and calls it decisive. The fix is a second opinion from the voice: a 12-bin histogram of how long each pitch class is held, since phrases tend to resolve onto the tonic.
- **A glide is flattened into a note.** A meend is continuous movement; a note event is a number. Quantise it and you get either the starting pitch with the travel deleted, or a staircase the piano plays as a run. Onsets do not rescue this: in the repo's 30-second E1 clip (`evaluation/e1_tum_se_hi_summary.json`), 74 of 76 librosa onsets had no pitch change within 100 ms — they were consonants, breath or vibrato. So boundaries come from a 0.7-semitone move held for 60 or 120 ms, with gaps under 90 ms bridged as breath.
- **MIDI has no gesture, so it types.** A gamak is a fast oscillation and a kan lasts about a tenth of a second. Time-quantised, the first becomes repeated attacks; pitch-quantised, the second is merged into its neighbour or deleted as noise. Velocity is one number per attack, with no brightness, pressure or release. That is the typing sound.

The contrast, field by field:

| dimension | A note-and-velocity transcriber | This repo |
| --- | --- | --- |
| pitch | nearest semitone or scale degree | median of the measured curve; cents kept |
| ornament | one note, or a run of equal notes | `ornament` and `glide_to`, with the raw curve behind them |
| boundary | onset time | 0.7-semitone persistence, with onsets as weak evidence |
| key | whole-track chroma | chroma plus the vocal pitch-class histogram |

## How it works

This is the order `backend/agent_runner.py` runs, not an idealised one. Chords are detected before the melody — the arranger needs both, and the melody does not need the chords.

```text
audio --POST /upload--> backend/uploads/<name>
   |
   +- 1  vocal_melody.py --pitch-classes-only
   |       Demucs htdemucs --> vocals.wav
   |       cache: $TMPDIR/sargamking_stems/<name>-<sha256[:16]>/htdemucs/
   |       CREPE full, 16 kHz, hop 80 (5 ms) --> 12-bin duration histogram
   |
   +- 2  key_detection.py
   |       HPSS --> chroma_cqt --> Krumhansl-Kessler at all 12 tonics
   |       + histogram + bass + scale fit --> root, thaat, margin
   |
   +- 3  chord_detection.py
   |       2 s chroma windows; maj/min/dim/7th on 12 roots + thaat degrees
   |       bass support, Viterbi 0.08 --> left-hand voicing 36-48 / 48-60
   |
   +- 4  vocal_melody.py
   |       Demucs stem (cache hit) --> CREPE full, 5 ms --> boundary decoder
   |       onsets need >= 0.30 (weak); 0.7 st held 60/120 ms; 90 ms gaps bridged
   |       --> note list: median pitch, sargam label, ornament evidence
   |       optional: opencode review, <= 16 sections, 6.0 s target, <= 10 at once
   |
   +- 5  pianist_v2/arranger.py     melody + bass + inner + fills
   +- 6  pianist_v2/performance.py  phrase arch, +/-80 ms clamp, pedal markers
   |
   +- 7  main.py --> __TRANSCRIPTION__ + __SOLO__ over ws://.../ws/agent
              +--> main.js --> Tone.Sampler piano in the browser
```

Each DSP stage is a separate process under `backend/venv/bin/python3` that prints one JSON object. If a stage fails it comes back empty, and the melody path tries ROSVOT first, then CREPE, then Basic-Pitch, then chroma. Demucs is the slow stage, so its cache key is the file's SHA-256, not the filename: two uploads both called `song.mp3` cannot share a voice. Separation retries once with a shorter segment, then falls back to the mono mix and reports `source_separation: "mixture_fallback"`.

Key confidence is the margin over the runner-up, `0.5 + 3 × margin` clipped to `[0, 1]` — a winner's lead, not a probability. Above `0.65` the LLM key agent is skipped.

The optional section review runs after the note list and is capped at `MAX_SECTIONS = 16`, aimed at `TARGET_SECTION_LEN = 6.0` s each, with `MAX_CONCURRENCY = 10` at a time. It reviews a score that already exists; it does not transcribe, and it fails softly. The command in **Run it** turns it off.

## One note event

`backend/vocal_melody.py` emits this per sung note. Times are seconds, and everything is JSON.

| Field | Type | Meaning |
| --- | --- | --- |
| `start` | float, 3 dp | note onset from the boundary decoder |
| `end` | float, 3 dp | release; breath gaps under 90 ms are already bridged |
| `note` | string | chromatic name and octave from the measured MIDI, enharmonic-aware (`E#4`, not `F4`, in F# major) |
| `midi` | int | `round(median(raw curve))`, kept only in MIDI 48–83 |
| `sargam` | string | soft label relative to Sa (the tonic), from the scale-quantised pitch; komal in lower case (`re ga dha ni`), tivra Ma as `ma` |
| `velocity` | float, 0.35–1.0 | mean RMS inside the note, normalised across the take |
| `ornament` | string, optional | `meend`, `gamak` or `kan`, set only with supporting evidence |
| `glide_to` | int MIDI, optional | measured destination of a slide |
| `raw_midi_float` | float, 3 dp | median of the raw chromatic curve — unquantised, lightly smoothed, never scale-snapped |
| `cents_deviation` | float, 1 dp | `(raw_midi_float - midi) * 100` |

`pitch_confidence`, `voicing_confidence`, `attack_energy` and `brightness` ride along and are what the renderer gates and shapes with. After the note list is merged, a non-mutating pass adds `possible_chromatic_tone` and `possible_octave_error` to `review_flags`; it does not rewrite the pitch.

## Two renderings of one score

The melody can be rendered two ways: how much should the piano believe what the tracker inferred?

| aspect | `Faithful` | `Song-like` |
| --- | --- | --- |
| what plays | one piano event per decoded note | the score after held-note collapse and short `kan` grace attachment |
| timing | measured score plus the fixed phrase arch; browser rubato at 25% | the same score; browser rubato at 100% with a longer cadence breath |
| dynamics | measured velocity, scaled by the expression control | phrase swell plus attack and brightness terms, scaled by the same control |
| ornaments | ignored; labels are hypotheses, not extra attacks | `meend` as semitone steps (last at full velocity, the rest at 30%), `gamak` alternating with the scale neighbour, `kan` 60 ms early |
| weak notes | every detected event renders | events under 0.28 s with weak pitch and voicing are skipped |

`Faithful` is the audit view: a false ornament would be an audible stray tap, so the default plays the decoded notes and none of the inferred gestures. `pianist_v2/performance.py` still shifts starts by a phrase arch of ±6% of a beat, +25 ms at cadence, −10 ms at peak and ±8 ms seeded jitter, clamped to ±80 ms. The piano cannot bend pitch — `Tone.Sampler` bends nothing — so a meend in `Song-like` is discrete semitones pretending to be a slide. Fixing that needs a pitch-capable instrument, not a flag.

## Run it

Python 3.10+, Node `^20.19.0 || >=22.12.0` (what Vite 8.2.1 declares in `package-lock.json`), `ffmpeg` for compressed uploads, and optionally a CUDA GPU. No demo is hosted; this runs locally, and the first run downloads the Demucs and CREPE weights.

### Backend

```bash
cd backend
python3 -m venv venv
source venv/bin/activate
pip install torch torchaudio       # match your CUDA/CPU build from pytorch.org first
pip install -r requirements.txt
./venv/bin/python -m uvicorn main:app --port 8000
```

The venv path is load-bearing: `agent_runner.py` runs every stage as `backend/venv/bin/python3`, so a venv elsewhere fails at the first stage. Run uvicorn from `backend/` too; uploads land in the relative `uploads/` directory.

To skip the two review agents, which default to on, start from `backend/` with:

```bash
SARGAM_SECTION_REVIEW=off SARGAM_PIANIST_AGENT=off \
  ./venv/bin/python -m uvicorn main:app --port 8000
```

With them on, a missing `opencode` CLI is not fatal: the agents fail softly and the deterministic score is kept.

### Frontend

In a second terminal, from the repository root:

```bash
npm install
npm run dev        # Vite, http://localhost:5173
```

The root `index.html`, `main.js` and `style.css` are the application; `src/` is unused Vite scaffolding. `main.js` hard-codes `http://localhost:8000`, so the backend port is not configurable from the UI. Press **Load Track**, then **Start Agent**.

## What it does not do

It is a heuristic transcriber — thresholds and templates over a pitch curve, not an end-to-end learned model.

- **Monophonic, by construction.** One median pitch per frame. Two singers, stacked harmonies or a lead instrument doubling the voice produce one wrong line, not two lines.
- **Ornaments are evidence, not synthesis.** `meend`, `gamak` and `kan` are inferred from extrema, span and duration thresholds. Slow vibrato can read as a meend and a fast ornament as a gamak. The curve and cents are stored so a label can be corrected without re-running the tracker; the gesture itself is approximated at playback.
- **No live demo.** You clone it, install torch and run it.
- **No accuracy number I can defend.** `evaluation/annotations/*.template.json` are empty templates, and `evaluation/ground_truth/` holds a README and no annotations. The metric scripts run, but there is nothing adjudicated to score against.
- **One register.** Notes outside MIDI 48–83 are dropped, and CREPE is bounded to 80–800 Hz, so a low verse or a high soprano note can vanish.
- **The piano samples are remote.** `Tone.Sampler` loads the Salamander grand from `tonejs.github.io`; offline use needs a local pack.
- **A local tool.** CORS is `*`, uploads are one shared directory, filenames are used as given, and nothing is authenticated.

## Evaluation

```bash
python evaluation/benchmark.py estimate.json reference.json
python evaluation/strict_sequence.py reference.json estimate.json
python evaluation/gate_v2.py --reference reference.json --estimate estimate.json
```

`benchmark.py` reports onset F1, note F1 with and without offsets, and octave-error rate through `mir_eval`, plus a note-count ratio. `strict_sequence.py` is the one to trust: it aligns the whole sequence and reports missing and extra events, so it cannot hide an omission by picking a favourable window the way `validate_phrases.py` can. Fill a template from `evaluation/annotations/` and validate it before quoting any number from this repo.

## Licence

MIT. See `LICENSE`.

Built by Mukul Joshi — cyb3rfy.me
