# Sign imitation web experiment

Participants watch a sign video and then copy it in front of their camera. MediaPipe (Tasks Vision
PoseLandmarker + HandLandmarker) tracks the body and both hands in the browser. **Only landmarks are
stored.** A short clip is kept temporarily in page memory so participants can review each attempt, and it is discarded on
Start over or Submit. At the end, each item gets a similarity score (0–100) against the
model signer, and the movements can be replayed as skeletons (reference vs. participant). The layout
works in laptop and iPad browsers (Chrome, Safari, Edge; portrait or landscape).

Stimuli: the 12 NGT signs from Wagner et al. 2024 (`stimuli/*.mp4`, converted from the original `.mov`
files to H.264 MP4 at 640×360, 25 fps, with no audio).

## Run it

```bash
cd web_experiment
python3 -m http.server 8000        # then open http://localhost:8000
```

- The camera only works on `https://` or `http://localhost`. To run on an iPad, host the folder over
  HTTPS, for example on GitHub Pages from this repo, or through a tunnel such as `cloudflared tunnel --url http://localhost:8000`.
- By default, MediaPipe loads from its CDN, so an internet connection is needed. For offline lab use, run
  `bash tools/fetch_mediapipe_assets.sh` once and set `mediapipe.source: 'local'` in `js/config.js`.

### One-time step: build the reference landmarks
Open `http://localhost:8000/precompute.html` and click **Build references**. It runs the *same*
tracker as the experiment over every frame of each stimulus and shows per-item detection rates.
Download `references.json` and save it as `data/references.json`. Rebuild it whenever the stimuli
or the MediaPipe settings change. If the file is missing, the experiment computes the references
while it loads (this works, but it is slower).

### Demo version
Send people **`demo.html`**, which opens `index.html?demo=1`. The demo runs the same trials as the real study
(practice, then 1 telic + 1 atelic sign drawn at random, with meaning pages), but it skips the participant-ID
prompt and makes the data download optional.

### Session structure
Camera check → instructions → **2 practice trials** (*laugh*, then *zip up*; ASL clips in `stimuli/practice/`,
always shown with their correct meaning, landmarks saved, **not scored**, not on the results page) →
"Practice complete" → **2 critical trials**: 1 telic and 1 atelic sign drawn at random from the 12, in random
order (`itemOrder: 'balanced'`, `critical: { nTelic, nAtelic }` in `js/config.js`) → results.

### Meaning condition
Before each sign, a separate page shows *"The next sign means: …"* with a **Continue** button, then the video page.
Each participant is randomly assigned **one condition for all critical items**:

| condition | meaning shown | CSV column |
|---|---|---|
| `correct` | the sign's own meaning | `sign` |
| `same` | a wrong meaning of the **same** telicity | `same_telicity` |
| `opposite` | a wrong meaning of the **opposite** telicity | `opposite_telicity` |

Meanings come from `data/sign_meanings.csv`, a copy of `asl_production_data_sign_multiple_meanings.csv`
read when the page loads, so you can edit it without touching the code. Set `meanings.columns: 'random'`
(or `?columns=random`) to use `random_same_telicity` / `random_opposite_telicity` instead. Assignment is
simple random (no server), so group sizes are only balanced on average; for exact counterbalancing, give
participants links with `?cond=correct`, `?cond=same` or `?cond=opposite`.

### URL options
| | |
|---|---|
| `?demo=1` | demo version (same as opening `demo.html`) |
| `?cond=correct` / `same` / `opposite` | force the meaning condition (default: random per participant) |
| `?columns=random` | use the `random_*` meaning columns |
| `?pid=P01` | participant ID (otherwise the start screen asks for it) |
| `?list=1` … `?list=4` | all 12 items in a Wagner Exp. 1A order (default: 1 telic + 1 atelic at random) |
| `?n=6` | only the first *n* items |
| `?plays=2` | stimulus player in **fixed** mode: every item plays exactly 2 times, with no replays |
| `?replays=3` / `?replays=inf` | stimulus player in **replay** mode, with a replay limit |
| `?mock=1` | synthetic landmarks instead of MediaPipe (for testing the flow) |

Everything else is in `js/config.js`: item order, stimulus policy, countdown, maximum recording
duration, MediaPipe model size (`lite` is faster on older iPads), similarity settings, and whether
participants see their results.

## Camera check
A centered box is drawn over the camera preview. **Continue** unlocks only when both shoulders are inside the
box at a reasonable distance (shoulder width 15–50% of the image) and both raised hands are inside it, held
for 1 s. The thresholds are in `CONFIG.framing`. Before each recording the same box and hints are shown again
as advice only. Face landmarks are tracked and saved but never drawn on screen.

### If tracking fails on a device
If MediaPipe's GPU mode crashes on some graphics hardware or browsers, the tracker switches to CPU mode
automatically after 3 failed frames (slower but more compatible). If tracking still hasn't started after 10 s, the
camera-check screen shows a box with the browser, tracker mode, frame and error counts, and the last error message,
so testers can send a screenshot.
MediaPipe's web tasks need **WebGL** even in CPU mode. If the browser has none (graphics acceleration
switched off, a blocklisted GPU driver, some remote desktops or VMs), the start page detects this and shows
step-by-step fix instructions instead of starting (`?mock=1&mockfail=nowebgl` simulates it). The final tracker state is saved in the data file (`trackerStatus`). For testing:
`?mock=1&mockfail=gpu` simulates a GPU failure, and `?mock=1&mockfail=all` a total failure.

## Trial flow
0. **Meaning page** (see above): its own screen with **Continue**. The time spent on it is saved (`meaning.rtMs`).
1. **Watch** (`js/stimulusPlayer.js`): a standalone module that knows nothing about the camera or
   the experiment. Policy `replay` (one automatic play, then optional replays) or `fixed`
   (*k* automatic plays, which gives every participant equal exposure). Every play is logged.
2. **Sign** (`js/recorder.js`): a live mirrored preview with the skeleton overlay, then **Start recording**,
   a 3-2-1 countdown, recording, and **Stop** (or auto-stop at `maxDurationSec`). The screen then shows
   their own clip, replayed mirrored and on a loop (in memory only, never saved or sent, and discarded on the next button
   press; `recording.reviewVideo: false` turns this off), followed by **Start over** or **Confirm & submit**.
   Browsers without MediaRecorder show "Recorded x s" instead.
   The skeleton is hidden during trials unless `recording.showSkeleton: true`. Discarded attempts are counted;
   their landmarks are kept only if `saveDiscardedAttempts: true`.
3. *(Optional)* post-trial question: set `postTrialQuestion` in the config (off by default).

The data is backed up to the browser's IndexedDB after every trial. If the page is reloaded by
accident, the start screen offers to download the unfinished session.

## Results page
No scores are shown (they are still computed and saved). For each critical sign, labelled *Sign 1* / *Sign 2* so
the real meaning is not given away, the page shows the model video next to the overlay of the model's and the
participant's movements, grouped into Set 1 (telic) and Set 2 (atelic) without naming them.
**Want to know more?** explains the telic/atelic difference, describes the three meaning groups and which one the
participant was in, and lists for each sign the meaning shown next to its actual meaning. All participant-facing
text is in `TEXT` at the top of `js/results.js`.

## Hosting on GitHub Pages
In the repo, go to Settings → Pages → *Deploy from a branch* → `main` / `(root)` → Save. After about a minute the
experiment is at `https://<user>.github.io/<repo>/web_experiment/`, and the demo at `…/web_experiment/demo.html`.
Pages uses HTTPS, so the camera works on iPads and phones. An empty `.nojekyll` file at the repo root
stops GitHub from running Jekyll on the folder.

## Data file (`<study>_<pid>_<time>.json`)
Session-level: `meaningCondition`, `meaningColumns`, `itemOrder` (critical items), `practiceItems`.
Per trial: `block` (`practice` / `critical`), `blockIndex`, and `meaning` = `{ condition, shown, correct, column, rtMs }`.
Practice trials have no `similarity`. `tools/load_results.py` writes these as CSV columns and names practice
pickles `<pid>_practice_<telicity>_<item>.pkl`; `tools/rescore.mjs` skips practice trials.

One file per session, with the session info, device, camera resolution, tracker and model versions,
the full config, and for each trial:
`item`, `stimulus` (play log), `recording` (`frames`, `attempts`, `discarded`, `durationMs`,
`poseRatio`, `handRatio`, `width`, `height`) and `similarity`.

Each frame has the same structure as `processed_data/asl_pkl`:
`{t, pose: [[x,y,z,visibility]×33], left_hand: [[x,y,z]×21] | null, right_hand: … }`.
Since Dec 2026 (`mediapipe.saveWorld`, on by default) each frame also has MediaPipe's 3D world landmarks in metres:
`pose_world: [[x,y,z]×33]` (origin between the hips) and `left_hand_world` / `right_hand_world: [[x,y,z]×21]`
(origin at the hand's centre). This roughly doubles the data-file size. `tools/endpoint_features.py --world auto`
uses them for handshape and orientation; re-run precompute.html so `data/references.json` has them too.

Coordinates are normalized to the **unmirrored** camera image. Left and right are the signer's own
hands, matched to pose wrists 15 and 16, as Holistic does.

```bash
python tools/load_results.py results/*.json --csv scores.csv --pkl-dir ../processed_data/imitation_pkl
node   tools/rescore.mjs data/references.json results/*.json --tau 0.6 > rescored.csv
```
`load_results.py` writes one pickle per trial in the asl_telicity format (a list of dicts of numpy
arrays), so your existing scripts can read participant productions directly.

## Similarity score (`js/similarity.js`)
1. Normalize each sequence: center on the shoulder midpoint and scale by the median shoulder width.
   Shoulders are used instead of the torso because the NGT videos are cropped above the hips.
2. Per-frame features: both wrist positions, both elbows, and each hand's shape (20 finger joints relative
   to the wrist, scaled by hand size).
3. Trim the idle start and end. By default (`trim: 'hands'`) only the frames from the first to the last frame with
   a tracked hand are kept (plus 3 frames of padding), for both the model and the participant. If no hand is ever
   tracked, it falls back to the "wrist raised" rule. Other modes: `'hands+height'`, `'height'`, `'none'`.
   Then resample to 25 Hz.
4. Run DTW (so speed differences don't count). The per-frame cost is a weighted wrist + elbow + hand-shape
   distance, with a penalty when one side sees a hand and the other doesn't.
5. Run it both **directly** and **mirrored** (left and right swapped, as when a participant mirrors the
   model). The better result is kept as `score`, and both are saved (`direct`, `mirror`, `mirrored`).
6. `score = 100 · exp(−distance / τ)`, with τ = 0.6. The raw `distance` and its components are also
   saved, so you can recalibrate τ with `tools/rescore.mjs` once you have pilot data.

Sanity check on the asl_telicity pickles (`node test/similarity_test.mjs pkl_seqs.json`):
AUC ≈ 0.98 for same-sign vs. different-sign pairs. Identical input scores 100, a simulated imitation
(different speed, size, position and noise) scores about 66, and a different sign about 28.

## Files
```
index.html          experiment
precompute.html     builds data/references.json
js/config.js        all settings          js/stimuli.js        items + Wagner lists
js/stimulusPlayer.js  watch module        js/recorder.js       record / start over / submit
js/tracker.js       MediaPipe wrapper     js/similarity.js     normalization + DTW score
js/skeleton.js      drawing/animation     js/results.js        end-of-study results view
js/camera.js, js/references.js, js/data.js, js/experiment.js
tools/              asset fetcher, Python loader, offline re-scorer
```
