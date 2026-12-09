# सरगम कैफ़े · Sargam Cafe

Sargam Cafe listens to a recording, works out the Sa and the thaat, lifts the sung line
out of the mix, and plays it back on a piano with the meend, kan and gamak left in.

I play bansuri. The tools I tried handle Western pop well and Indian film music badly:
they hear the harmonium, flatten a glide into one note, and return MIDI that sounds like typing.

## What comes out

- Sa, thaat, nearest Western mode name, and a confidence score.
- A chord track: two-second slices with root, quality, left-hand voicing, confidence.
- A monophonic melody, one event per sung note, with `start`, `end`, `note`, `midi`, `sargam`,
  `velocity`, `ornament`, `glide_to`, `raw_midi_float` and `cents_deviation`.
- A piano part: melody, bass, inner harmony and short fills.
- Playback in `Faithful` (measured timing) or `Song-like` (phrase arches, ornaments) mode.

## Pipeline

The order `backend/agent_runner.py` runs it, one subprocess per stage.

1. **Upload.** `POST /upload` writes to `backend/uploads/`; the browser opens
   `ws://localhost:8000/ws/agent` and sends that filename. `main.py` streams log lines and
   prefixed messages: `__TRANSCRIPTION__`, `__SOLO__`, `__PLAY_NOTE__`, `__MEDIA__`, `__COST__`.
2. **Tonic evidence, before the key is known.** `vocal_melody.py --pitch-classes-only`
   runs Demucs and CREPE with no root assumption and returns a 12-bin histogram of how
   long the voice holds each pitch class. Phrases resolve onto the tonic, so sustained
   classes are evidence for Sa. It also warms the Demucs stem cache.
3. **Key and thaat.** `key_detection.py` splits harmonic from percussive content (HPSS),
   folds octaves into 12 pitch classes (chroma), and correlates that against the
   Krumhansl-Kessler profiles at all twelve transpositions. Each (tonic, mode) pair scores
   `0.5*correlation + 0.4*melodic_duration + 0.2*bass + 0.3*scale_fit`; the winning family
   shortlists thaats and the best in-scale energy ratio wins. Confidence is `0.5 + 3*(best
   minus runner-up)`, clipped — a margin, not a probability. Above 0.65 the LLM agent is skipped.
4. **Chords.** `chord_detection.py` averages chroma over two-second windows and matches
   major, minor, dim, maj7, min7 and dom7 templates on every root and the thaat's degrees.
   Bass chroma adds root support and a 0.08-penalty Viterbi pass suppresses flicker.
   Voicings sit in the left hand (bass 36–48, inner 48–60), moving least between chords.
5. **Vocal stem.** `vocal_melody.py` runs Demucs `htdemucs` and keeps `vocals.wav`,
   cached by a SHA-256 of the contents, not the filename, so two songs uploaded as
   `song.mp3` cannot share a stem. Separation retries once with a shorter chunk; if both
   fail it runs on the mono mix and reports `source_separation: "mixture_fallback"`.
6. **Pitch curve.** `torchcrepe` runs at 16 kHz, hop 80 (5 ms), `fmin=80`, `fmax=800`,
   `full` model, giving a MIDI-valued f0 and periodicity per frame, plus frame RMS,
   spectral flux and a normalised centroid for the brightness term in the expression model.
7. **Boundaries.** Onsets are what fails here: in the repo's own E1 measurement, 74 of 76
   librosa onsets on one clip had no pitch change within 100 ms, so they are weak evidence.
   A boundary opens when an onset clears an adaptive attack gate (onset envelope normalised
   between its 35th and 85th percentiles, gate 0.30), or when raw pitch moves more than
   0.7 semitones and stays moved — 60 ms after a release, strong attack or wide leap,
   120 ms otherwise. Vibrato and one-frame octave flips do not qualify. Gaps under 90 ms
   are bridged as breath, not rests; a two-to-three-semitone slide with no release is a glide.
8. **Note values.** Pitch is the median of the measured chromatic curve, not a quantized
   value. Scale is a soft label afterwards: `sargam` is the interval against Sa, komal
   lowercase (`re ga dha ni`), shuddha uppercase, tivra Ma as `ma`. Velocity is mean RMS,
   normalised across the take to 0.35–1.0.
9. **Cleanup and flags.** Notes with pitch confidence under 0.30 are dropped, as are notes
   over four seconds under 0.35. Short notes without onset support merge into a neighbour;
   a note twelve semitones off both neighbours is pulled into their register. One narrow
   scale rule survives: an out-of-scale event of at most 0.28 s between two in-scale
   neighbours exactly two semitones apart, with measured pitch between them, becomes
   `glide_to` plus `ornament: "meend"` on the preceding note (`SARGAM_CHROMATIC_BRIDGE=off`
   disables it). Other chromatic notes survive, and a final pass flags
   `possible_chromatic_tone` / `possible_octave_error` without rewriting the measured pitch.
10. **Arrangement, performance, delivery.** `pianist_v2/arranger.py` lifts melody below C4,
    adds bass on chord starts (capped at 0.6 s), inner tones and fills below the softest
    melody note. `pianist_v2/performance.py` applies a phrase arch: ±6% of a beat, +25 ms at
    cadence, −10 ms at peak, ±8 ms seeded jitter, clamped to ±80 ms, pedal markers at phrase
    boundaries. Then one `__TRANSCRIPTION__` payload and one `__SOLO__` in seconds from the
    solo start, scheduled in `main.js` with `setTimeout` and, with the song, a
    `requestAnimationFrame` look-ahead on the audio clock.

## What "ornament" means here

An ornament or articulation is a property of one decoded note, inferred from the pitch curve
inside its span (`segment_notes` in `vocal_melody.py`):

| Label | Measured condition | Song-like playback |
| --- | --- | --- |
| `meend` | span ≥ 2.5 st, ≥ 0.18 s, ≤ 3 turns | chromatic steps to `glide_to`, last at full velocity |
| `gamak` | ≥ 6 turns, span ≥ 2.5 st, mean dev ≥ 1 st, ≥ 0.25 s | alternate with scale upper neighbour, 0.22 s per half |
| `kan` | shorter than 0.09 s | grace note a scale step below, 60 ms early, 0.05 s, velocity 0.3 |
| `retrigger` | same pitch, gap < 0.09 s, release + attack | a second attack on the same key |

A MIDI note is a pitch number, an on time, an off time and a velocity. That is the wrong
shape for these gestures. A meend is continuous movement between pitches and MIDI has no
event for "between", so a converter writes either the starting pitch with no travel or a
staircase of notes the piano plays as a run. A gamak is a fast oscillation: time-quantized
it becomes repeated attacks, pitch-quantized one averaged note, and both lose the rate and
the fact that pressure never fully releases. A kan lasts about a tenth of a second, so it
is merged into the next note or deleted as noise — and as its own note it reads as wrong.
Velocity is one number per attack: no slide, no brightness, no decay.

So the pipeline keeps evidence, not the symbol: `raw_midi_float`, `cents_deviation`, an
ornament label and a destination pitch, and the browser rebuilds the gesture at playback.
`Faithful` ignores labels and plays the decoded notes, because a false kan is an audible stray
tap. The renderer cannot bend pitch — a meend is discrete semitones at 30% velocity, an
approximation. That needs a pitch-capable instrument (roadmap M7), not a setting.

## Install

Prerequisites: Python 3.10+, Node 20.19+/22.12+ (what Vite 8 declares in
`package-lock.json`), `ffmpeg` for compressed uploads, optionally a CUDA GPU.

### Backend

```bash
cd backend
python3 -m venv venv          # must be backend/venv; see below
source venv/bin/activate
pip install torch torchaudio  # match your CUDA/CPU build from pytorch.org first
pip install -r requirements.txt
./venv/bin/python -m uvicorn main:app --port 8000
```

The venv location is load-bearing: `agent_runner.py` runs every stage as
`backend/venv/bin/python3`, so a venv elsewhere fails at the first stage. Run uvicorn from
`backend/` too; `uploads/` is relative to the working directory.

### Frontend

```bash
npm install
npm run dev        # Vite, default http://localhost:5173
npm run build      # static build in dist/
```

The root `index.html` and `main.js` are the application; `src/` is unused Vite scaffolding.
Open the dev URL, press **Load Track**, then **Start Agent**. Backend host and port are
hard-coded in `main.js`.

### Optional: LLM layer and ROSVOT

`SARGAM_SECTION_REVIEW` and `SARGAM_PIANIST_AGENT` default to `on` and spawn `opencode`;
without the CLI they fail softly and the deterministic result is kept. Start uvicorn with
`SARGAM_SECTION_REVIEW=off SARGAM_PIANIST_AGENT=off` for a clean run. Agent prompts live in
`.opencode/agent/`, the controller in `backend/agentic/`, priors in `backend/skills/`.
ROSVOT needs `SARGAM_ROSVOT_DIR` and `SARGAM_ROSVOT_CKPT_DIR` (with `rosvot/model.pt` and
`rwbd/model.pt`); `SARGAM_TRANSCRIBER=auto` uses it when ready and falls back to CREPE.

## Limitations

- **One voice at a time.** The decoder takes a median pitch per window. Two singers,
  stacked harmonies or a lead instrument doubling the vocal produce one wrong line.
- **Demucs bleed.** Reverb tails, backing vocals and distorted guitars leak into
  `vocals.wav`; the tracker follows them when they are louder than the singer.
- **Register clamp.** Notes outside MIDI 48–83 (C3–B5) are dropped and CREPE is bounded
  to 80–800 Hz, so a low verse or a high soprano note can vanish.
- **No weights are bundled.** Demucs and CREPE download theirs at first run; the torch install dominates setup.
- **Ten thaats, not the same ten everywhere.** `key_detection.py` knows ten, `vocal_melody.py`
  also lists Yaman, `chord_detection.py` knows eight. Marwa and Poorvi get non-mode labels.
- **Chords are chunked, not heard.** Fixed two-second windows smear changes that land
  mid-window; slow harmonic rhythm is not modelled.
- **Confidence is a margin, not a probability.** A high number means the winner beat the
  runner-up, nothing more.
- **Ornament labels are heuristics.** Slow vibrato can read as meend, a fast ornament as
  gamak. The evidence is kept so labels can be corrected later.
- **No ground truth is shipped.** `evaluation/annotations/*.template.json` are empty.
  There is no accuracy number in this repo I can defend.
- **The piano samples are remote.** `Tone.Sampler` loads the Salamander grand from
  `tonejs.github.io`; offline use needs a local pack.
- **Local tool, no auth.** CORS is `*`, one shared `uploads/` directory, filenames used as-is.

## Evaluation

```bash
python evaluation/benchmark.py extracted_melody.json reference.json
python evaluation/strict_sequence.py reference.json extracted_melody.json
python evaluation/gate_v2.py --reference reference.json --estimate extracted_melody.json
```

`benchmark.py` reports onset F1, note F1 with and without offsets, octave-error rate and
note-count ratio through `mir_eval`; omit the reference for self-consistency only.
`strict_sequence.py` reports missing and extra events and is the one to trust;
`validate_phrases.py` can hide omissions by picking a favourable window. Fill a template in
`evaluation/annotations/` and check it with `validate.py`; until then, numbers are unmeasured.

## License

No licence file is included. All rights reserved by the repository owner.
