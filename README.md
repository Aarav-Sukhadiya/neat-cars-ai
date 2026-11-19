# NEAT Cars AI

A GPU-accelerated neuroevolution (NEAT) environment where AI cars learn to drive around custom-built, highly complex race tracks using raycast sensors.

Each car sees the world through 7 distance sensors and picks one of 4 actions (left, right, accelerate, brake) every frame. A population of 4096 networks is evolved with [neat-python](https://github.com/CodeReclaimers/neat-python), and fitness is measured by progress through the track's checkpoints.

📖 **Docs:** [User guide](docs/USER_GUIDE.md) · [Architecture & internals](docs/ARCHITECTURE.md) · [Track authoring guide](docs/TRACKS.md) · [Code audit: bugs fixed & optimisations](docs/AUDIT.md)

## Setup

Python 3.11+ is required. Install the dependencies into a virtual environment:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt          # add -r requirements-dev.txt for the test suite
```

* **GPU acceleration is optional.** Without PyTorch the networks run through neat-python, and without CuPy the sensors are raycast with NumPy. `requirements.txt` installs `cupy-cuda13x`; change it to the wheel matching your CUDA version (`cupy-cuda12x`, `cupy-cuda11x`, ...).
* **pygame must have PNG support.** Check with `python -c "import pygame; print(pygame.image.get_extended())"`. `requirements.txt` installs `pygame-ce` (imported as `pygame`), whose prebuilt wheels include PNG support. If it prints `False`, you probably have plain `pygame` compiled from source: `pip uninstall pygame pygame-ce && pip install pygame-ce`.
* If your Python install changes (for example a version manager moves "latest"), recreate the venv: it pins the interpreter it was created with.

## Launcher (GUI)

```bash
python launcher.py
```

Pick training and held-out tracks, set the number of cars, generations, headless or window mode and the other options, then start and stop training, all from one window. The **Tracks** tab shows every track with its thumbnail and validator status, and lets you rename, test-drive, diagnose, rebuild or edit checkpoints, remove, draw, import and generate tracks. See [docs/USER_GUIDE.md](docs/USER_GUIDE.md#the-launcher).

## Running the Simulation

```bash
python main.py
```
*Trains with the GUI on the `current_track` from `config/track_config.json`.*

### Command Line Arguments

| Flag | Meaning |
|---|---|
| `--track <id>` | Track index in `config/track_config.json` (see `python main.py --help`). |
| `--headless` | No window: progress is printed to the terminal, and generations run much faster. |
| `--visual` | GUI mode (the default). |
| `--infinite` | No generation limit and no 50-generation stagnation stop. Good for overnight runs. |
| `--target-survival <pct>` | Stop once a generation's survival rate reaches this percentage, and save the best brain. |
| `--tracks <ids>` | Train on several tracks every generation, e.g. `4,5,6` (instead of `--track`). Each track's fitness is scaled to roughly laps (÷ 1000 × checkpoints) and a brain scores its **worst** track, so it must handle all of them. |
| `--eval-tracks <ids>` | Held-out tracks: every `--eval-every` generations (default 5) the top 16 genomes drive them. Reported and logged to `data/validation/<run>.csv`; never used for fitness. |
| `--normalize-inputs` | Networks see sensor distance ÷ 1920 instead of raw pixels, and ties between outputs are broken at random. Uses its own Hall of Fame (old brains are not compatible). |
| `--random-start` | Each generation, cars start just behind a random checkpoint of each track (the same one for the whole population). |
| `--seed <n>` | Seed for `--random-start` and tie-breaking. |
| `--pop <n>` | Cars per generation (default: `pop_size` in `config/neat_config.ini`). |
| `--generations <n>` | Generation limit (default 1000). |
| `--reference-brain <pkl>` | Drive this brain (e.g. `data/edited/fixed_brain.pkl`) every generation, unchanged, on each training track next to the generation's best car, as a fixed yardstick. It is never part of the population and doesn't affect training. |

Default tracks:

| ID | Name | Notes |
|---|---|---|
| `0` | Massive Loop | Long straights, smooth curves, round obstacles. |
| `1` | Intersection Loop | A 90° four-way crossroad that tests intersection handling. |
| `2` | Super Hard | Narrow roads, two hairpins, two intersections, physical obstacles. |
| `3` | NoLoopNoObstacle | Imported real-world-style circuit. Its checkpoint data needs cleanup (see [AUDIT](docs/AUDIT.md#known-issues)). |
| `4`–`9` | Generated Easy/Medium/Hard | Random loops from `tools/generate_tracks.py`: easy = wide, no obstacles; medium/hard = narrower, varying width, 2–8 round obstacles. |

### Examples

```bash
python main.py --track 1                                  # watch the AI learn the intersection map
python main.py --track 2 --headless --target-survival 40  # train fast until 40% survive
python main.py --track 2 --headless --infinite            # leave it running overnight

# Generalisation: train on generated tracks, watch held-out ones (see docs/USER_GUIDE.md)
python main.py --headless --infinite --tracks 4,5,6,7,8 --eval-tracks 0,9 --normalize-inputs --random-start
```

### Outputs

| File | Written |
|---|---|
| `data/hall_of_fame/<track>.pkl` | After every generation: the 16 best distinct genomes ever seen **on that track**. Loaded at start-up and injected into generation 0. (The old shared `data/hall_of_fame.pkl` is no longer loaded.) |
| `data/best_car_brain.pkl` | When training ends (generation limit, target reached, stagnation), or when you stop it with Ctrl+C or by closing the window. |
| `data/neat_checkpoints/` | GUI mode only: neat-python checkpoints every 5 generations. |

## Manual Driving Mode

```bash
python play.py --track 3           # god mode (no crashes)
python play.py --track 2 --crash   # with wall collisions; press R to respawn
```
* **W / A / S / D** to drive, and the **scroll wheel** to zoom.
* The sidebar shows your fitness and checkpoint count, scored the same way as the AI. The next checkpoint is highlighted in yellow.

## Track Creation & Tools

See the **[track authoring guide](docs/TRACKS.md)** for the file formats and the full workflow.

| Tool | Purpose |
|---|---|
| `tools/track_editor.py` | Draw an 8000×8000 track from scratch with Catmull-Rom splines; auto-generates checkpoints and registers the `custom` track. |
| `tools/manual_checkpoint_tool.py <image>` | Place checkpoints by hand on any track image (WASD pan, +/- length, hold right-click to rotate, left-click to place, U undo, **ENTER** save). |
| `tools/auto_import.py <image>` | Click along the road; nodes snap to the centre and wall-to-wall checkpoints are generated automatically. |
| `tools/generate_tracks.py [--count N] [--difficulty easy\|medium\|hard\|mixed]` | Procedurally generates random closed-loop training tracks (varying width, round obstacles on medium/hard), with checkpoints, and registers them as `gen_<difficulty>_<seed>`. |
| `tools/validate_track.py [ids...]` | Checks registered tracks: start pose vs. walls, checkpoint gaps, misplaced, crossed or oversized checkpoints (checkpoints through an obstacle in the road are only noted). **Run it after creating a track.** |
| `tools/rebuild_checkpoints.py <id> [--dry-run] [--preview PNG]` | Re-lays a track's checkpoints from its image: traces the road's centreline from the start pose and places wall-to-wall checkpoints every 150 px. For simple loops; refuses tracks with crossings. Keeps the old file as `.bak`. |
| `tools/diagnose_tracks.py [ids...] [--generations N] [--pop N]` | Trains a fresh population on each track and follows every car: survival, wall crashes vs. starvation, how far cars get and the checkpoints where they die, per generation. Writes `data/diagnostics/stats.json` and a death map per track. |
| `tools/edit_brain.py list\|set\|drive <brain.pkl>` | Lists a trained brain's weights by name, hand-edits them into a new file, and test-drives a brain on any track. |
| `tools/tune_brain.py --out <pkl> [--start <pkl>] [--mode safe\|fast]` | Hand-designs and tunes a **fixed** brain (7 sensors -> 4 actions, never evolves), e.g. for `--reference-brain`. `data/edited/fixed_brain.pkl` was made with it. |
| `tools/create_*.py` | Scripts that generated the built-in tracks. |

## Testing

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```
The suite runs headless (SDL dummy driver). The GPU tests need CUDA and fail without it.

## Technical Architecture & Optimizations

* **Vectorized Physics:** All cars live in flat NumPy arrays (`src/ai/vector_physics.py`), and one frame for the whole population is a handful of array operations.
* **GPU Vision:** A custom CuPy/CUDA kernel (`src/gpu/gpu_raycast.py`) marches all `cars × 7` rays in parallel, with one thread per ray and a single device→host copy per frame.
* **GPU Brains:** All networks of a generation are packed into one dense tensor and evaluated with batched matmuls (`src/gpu/gpu_inference.py`). This is mathematically exact versus neat-python, and runs only as many iterations as the deepest network needs.
* **Subsurface Rendering:** Huge maps are never scaled in full. Only the visible viewport is drawn, and off-screen cars are culled.
* **Data-Driven Configuration:** Every per-track setting lives in `config/track_config.json`.

Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
