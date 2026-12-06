# Game Analyzer: Papa's Pizzeria

**Question it answers:** *How well did the player bake and cut each pizza?*
For every order in a gameplay recording it measures how long the pizza stayed in the
oven and how evenly it was cut, then checks both against the scores the game itself
shows after the order is served. The recording is the only source of game data.

Built for players and reviewers who want feedback on a run. Papa's Pizzeria is a
time-management game: take an order, build the pizza, bake it, cut it, serve it.

## Requirements
- Python 3.12, `pip install -r requirements.txt` (numpy, opencv-python, winocr on Windows, pytest)
- `ffmpeg` on the PATH
- Windows for reading the game's on-screen scores (it uses the built-in Windows OCR
  engine). On other systems add `--no-game-scores`; baking and cutting are still analysed.
- No API keys or network access are needed.

## Run
```
python -m game_analyzer first-game-clip.mp4
python -m game_analyzer https://example.com/run.mp4 --start 30 --duration 180
python -m game_analyzer --help
```
**Input:** a local video file (`.mp4 .mkv .webm .mov .avi`) or a direct `http(s)` link to
one of those files (downloaded into `work/downloads`). Links to video *pages* (for
example YouTube watch pages) are not supported: download the video first and pass the
file. `--start` / `--duration` select an excerpt.

**Output:** a summary in the terminal and a JSON report in `work/reports/`. The report
lists the detected segments, and per order the oven times, cut measurements and the
timestamps to replay when checking (oven in/out, the frame the cuts were measured on,
and where the game's scores appear).

Settings used in the demo: the defaults (1 fps for stage detection, 4 fps inside the
oven and cutting segments, `work/` as scratch folder). Thresholds live at the top of
`game_analyzer/stages.py`, `bake.py` and `cut.py`.

## How it works
1. **Stages** (`stages.py`): each second is labelled scene / build / oven / cut / end
   with colour rules (dark grill, tan board, blue "Finish Order" button, station buttons).
2. **Baking** (`bake.py`): the pizza looks the same in the oven whatever the bake time,
   so colour is useless. The analyzer measures the time between "pizza in the oven" and
   "pizza gone" (4 fps) and maps it to a baking score with a fitted line.
3. **Cutting** (`cut.py`): fits the pizza circle, finds the cut slits with a Hough
   transform on the last frame where both cuts are drawn, and reports angle between cuts,
   offsets and slice shares, with an even/uneven verdict.
4. **Game scores** (`scores.py`): finds the four score tiles (waiting, topping, baking,
   cutting) after serving and reads them with the Windows OCR (digits repeated three
   times and voted across frames, because the engine is unreliable on lone numbers).

## Results on the two recordings (4 orders)
| Check | Result |
|---|---|
| Stage detection vs hand labels (70 frames) | 70/70 (thresholds were chosen on these frames) |
| Game score tiles read vs read by eye | 4/4 serve windows exact |
| Baking: oven time -> score, leave-one-out | mean error 1.6 points (largest 4.0) |
| Cutting: verdict | all 4 rated even; game scores were 97, 99, 100, 100 |

## Limitations (please read)
- **Four orders only.** The baking line (`score = 148.5 - 2.22 * seconds`, 100 at about
  21.8 s) was fitted on them. All four bakes lasted 22 s or more, so shorter (under-baked)
  pizzas are extrapolated and a very short bake would wrongly score 100.
- **Cutting is a geometry check, not a score predictor.** All four recorded cuts were
  near perfect (97-100). None of the measured quantities explained the small differences,
  and the even/uneven thresholds were set so these four count as even; they were never
  tested on a bad cut.
- Only pepperoni orders with two cuts were recorded; other toppings and slice counts are untested.
- The layout constants assume the game's standard screen layout with black bars at the sides.
- Recordings are not part of the repository.

## Tests and evaluation
```
python -m pytest                      # unit tests, synthetic frames, no recordings needed
python -m game_analyzer clip.mp4 --work-dir work   # then the scripts below reuse work/frames
python scripts/eval_stages.py         # needs labels/ and work/frames/<clip>/
python scripts/eval_scores.py
python scripts/eval_bake.py first-game-clip.mp4 second-game-clip.mp4
python scripts/eval_cut.py  first-game-clip.mp4 second-game-clip.mp4
```
`labels/*.csv` hold the hand labels (stage every 5 s) used by `eval_stages.py`.
