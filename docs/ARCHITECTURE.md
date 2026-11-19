# Architecture

## Overview

```
main.py ──► Engine (src/render/engine.py)
              │  loads tracks via TrackCatalog (src/tracks.py): image, collision
              │  mask, wall map, checkpoints, start pose;
              │  Hall of Fame (data/hall_of_fame/<track>.pkl)
              ▼
            neat.Population.run(run_simulation, max_generations)
              │
              ▼  once per generation
            run_simulation(genomes)
              ├─ run_episode(genomes, track, start)   src/ai/episode.py   (one per training track)
              │    ├─ CarAI(genomes)                       src/ai/car_ai.py
              │    │    ├─ PopulationBrain (all networks)   src/ai/brain.py
              │    │    │    └─ backend: torch (GPUBatchInference) | neat (neat-python)
              │    │    ├─ GPURaycast (sensors)             src/gpu/gpu_raycast.py
              │    │    └─ VectorizedPhysics (world rules)  src/ai/vector_physics.py
              │    ├─ loop until all cars dead or the track's max_frames:
              │    │    CarAI.compute()  ── raycast → infer → act → physics → fitness
              │    │    observer.on_frame(): WindowDisplay | TerminalDisplay | EventPump
              │    └─ EpisodeResult (per-car fitness, alive, distance, checkpoints)
              │
              └─ memory.end_generation(): records, Hall of Fame, termination   src/ai/run_memory.py
```

## Module map

| Module | Responsibility |
|---|---|
| `main.py` | CLI parsing and building the `Engine`. |
| `launcher.py`, `src/launcher/` | The launcher GUI: `settings.py` (options -> the `main.py` command), `runner.py` (runs training / tools as a subprocess, captures output, Stop = Ctrl+C), `track_admin.py` (track info, thumbnails, validation, edit / remove), `app.py` (the window). Widgets in `src/ui/widgets.py`. |
| `play.py` | Manual driving mode: `HumanDriver`, analog keyboard handling plugged into the same world rules, hitbox and raycaster as training. |
| `src/tracks.py` | The track catalog (`config/track_config.json`: id ↔ key, entry defaults, `register_track`) and `LoadedTrack` (images, mask, checkpoints, start pose, `wall_pixels`). Owns the wall rule. Used by training, `play.py` and the tools. |
| `src/render/engine.py` | The NEAT run loop: picks the tracks, runs each generation's episodes (multi-track fitness, random starts, held-out evaluation) and owns the window. |
| `src/ai/run_memory.py` | A run's memory: all-time records, the stop decision (target survival, stagnation), the Hall of Fame and the run's files (`<data_dir>/hall_of_fame/<run key>.pkl`, `best_car_brain.pkl`, `validation/<run key>.csv`), all under one `data_dir`. |
| `src/ai/episode.py` | `run_episode`: one episode of every genome on one track (frame loop, episode length, `EpisodeResult`), with an `EpisodeObserver` called between frames. |
| `src/ai/car_ai.py` | The cars of one episode: steps every car one frame (`compute`): raycast, brain, world rules. |
| `src/ai/brain.py` | `PopulationBrain`: sensor inputs → chosen actions (input scaling, inference, argmax / random tie-breaking). Two backends with identical outputs: `"torch"` (`GPUBatchInference`) and `"neat"` (neat-python, CPU); `CarAI(backend=...)` picks one, default torch if installed. |
| `src/ai/vector_physics.py` | The world rules for every car, AI or human (NumPy arrays): the 30×30 hitbox, movement, swept collisions, checkpoints, starvation, fitness, `pose_is_clear`. The control models plug in at `apply_actions` (AI) or by setting `speed`/`angle` before `advance` (human). |
| `src/render/displays.py` | Episode observers: `WindowDisplay` (pygame), `TerminalDisplay` (headless dashboard), `EventPump` (held-out evaluation in GUI mode). |
| `src/gpu/gpu_raycast.py` | Sensor raycasting: a CUDA kernel via CuPy, or a chunked NumPy fallback (`GPURaycast(use_gpu=...)`, default CUDA if CuPy is installed). |
| `src/gpu/gpu_inference.py` | Batched, exact evaluation of every genome's feed-forward network with PyTorch. |
| `src/render/car.py` | `Car`: what is drawn for one car (synced from the world rules). Re-exports the size/speed constants and defines `SENSOR_ANGLES`. |
| `src/render/displays.py`, `hud.py`, `brain_view.py`, `theme.py` | Training window: episode observers (window / terminal), top bar and sidebar, the live network view, and the shared look (colours, fonts, drawing helpers). |
| `src/render/camera.py`, `minimap.py` | Camera and minimap. |
| `src/render/track.py` | Holds the visual `surface` and the collision `mask_surface`. |
| `src/track_geometry.py` | Track-authoring geometry shared by the tools and random starts: headings, checkpoints across the road (wall to wall), checkpoints every N px along a spline, spawning N px behind a checkpoint. Pure functions, no pygame. |
| `tools/` | Track authoring and validation (see [TRACKS.md](TRACKS.md)): UI loops and file handling on top of `src/track_geometry.py`, `src/spline.py` and `src/tracks.py`. |

## Per-frame pipeline (`CarAI.compute`)

1. **Raycast.** For each alive car, 7 rays are cast at `Car.SENSOR_ANGLES = (-90, -45, -20, 0, 20, 45, 90)`° relative to its heading. Each ray steps 1px at a time from the car centre and stops at the first wall pixel, at the first step off the map, or after 1920 steps. The distances are written straight into the network input buffer.
2. **Inference.** The networks of the alive cars are evaluated in one batched call.
3. **Action.** `argmax` over the 4 outputs gives `0` = turn left, `1` = turn right, `2` = accelerate, `3` = brake.
4. **Physics** (`VectorizedPhysics.step`):
   * Turning changes heading by ±10° per frame. Accelerating adds +1 px/frame, and braking subtracts 1 but never goes below 10 px/frame (`Car.MINIMUM_SPEED`). Cars therefore always move.
   * Position advances by `speed` along the heading.
   * **Death:** any of the 4 corners of the 30×30 collision box is on a wall pixel or off the map, **or** 300 frames pass without crossing a checkpoint (starvation). Cars faster than 10 px/frame (`COLLISION_SUBSTEP_PX`) also have their corners tested at evenly spaced points ≤10px apart along the frame's path, so they can't jump over walls.
5. **Fitness** (`update_fitness`), see below.
6. **Sync.** Array state is copied onto the `Car` objects of cars alive this frame, for rendering. Each surviving car's fitness is written to its genome, and the best car (first index on ties) gets its network visualiser.

### Conventions

* `angle` is in degrees, counter-clockwise, with **0 = facing +x (right) and 90 = facing up**. Screen y grows downward, so motion uses `radians(360 - angle)`.
* `start_pos` in the track config is the **car centre**. The physics stores the top-left corner (`centre - 15`).
* **Wall rule:** a mask pixel is a wall if its **red channel > 200** (`src/tracks.py`: `WALL_RED_THRESHOLD`, `is_wall_color`, `wall_map`). White and pure red are walls; black, grey and blue are road. Each `LoadedTrack` computes its wall map once (`wall_pixels`), and `CarAI.compute` takes that array.

## Fitness

With checkpoints (the normal case):

```
crossing checkpoint k:    cp_fitness += 1000 + max(0, 500 - frames_since_previous_checkpoint)
every frame:              current = cp_fitness - distance(car centre, next checkpoint segment)
fitness (genome):         max(current) over the car's life   (never decreases; frozen at death)
```

A car must cross checkpoints **in order**. Only the next checkpoint (`cp_index % N`) is tested, and the index wraps around, so laps keep scoring.

Without checkpoints (a fallback ported from `Car.get_reward`):
`(driven_distance / (diag/2) + sqrt(speed / (diag/100)) - brake_penalty / (diag/1000)) * (1 + min(1, driven_distance / (0.75·diag)))`.

## GPU inference: why it's exact

`GPUBatchInference` packs genome *i* into `W[i, to, from]` with the node layout `[inputs | outputs | hidden]`, and iterates

```
X ← tanh(2.5 · (B + R ⊙ (W X)))       (input columns re-clamped every iteration)
```

This is neat-python's `tanh_activation(bias + response · Σ w·x)`. After *k* iterations, every node whose longest incoming path has ≤ *k* edges holds its exact feed-forward value. The tensor is iterated exactly `max_depth` = the longest path over the whole population, so all outputs are exact. Input-less nodes (neat-python's "bias neurons") settle after one iteration, and dead-end hidden nodes that neat-python prunes cannot reach an output. This assumes every node uses `tanh` / `sum`, as configured in `config/neat_config.ini`. `tests/test_optimisations.py` checks the equivalence on deeply mutated genomes.

## Raycasting

The CUDA kernel uses one thread per (car, ray) and writes `[distances | hit_x | hit_y]` into one buffer, so each frame needs a single device→host copy. The wall map is uploaded once, and again only when a different array is passed (an identity check that holds a reference to the cached array). The NumPy fallback computes the same values, chunked to 1024 rays at a time to bound memory.

## Generation lifecycle (`Engine`)

* **Generation 0 only:** Hall-of-Fame genomes replace the first population members, the population is re-speciated, and the node-id counter is advanced past every id loaded from disk.
* **Episode length:** `max_frames` from the track config, in simulated frames at 60 per virtual second.
* **End of generation** records:
  * *Best fitness*: best genome among **survivors** (a car must survive the timer to set a record).
  * *Peak median*: the highest median fitness of the whole population seen during the generation.
  * *Survival rate*: % of cars alive when the timer ends.
  * *Avg speed*: driven distance / frames alive of the generation's fittest car, in px/s.
* **Hall of Fame:** previous HoF plus all genomes, sorted by fitness (stable, so older entries win ties), de-duplicated by brain signature (enabled connection keys and weights rounded to 2 d.p.), top 16 kept. Only genomes that make the cut are deep-copied. Saved every generation.
* **Termination:**
  * the generation limit (1000, or none with `--infinite`);
  * `--target-survival` reached (`SuccessTermination`);
  * the fitness, median and survival records all older than 50 generations (`StagnationTermination`, disabled by `--infinite`).

  In each case, and when training is stopped with Ctrl+C or by closing the window, the best Hall-of-Fame genome is saved to `data/best_car_brain.pkl`. The Hall of Fame and best brain are written atomically (temp file + rename), and a Hall-of-Fame file that can't be read is moved to `hall_of_fame.pkl.corrupt` instead of being overwritten.

## Training options (opt-in)

All off by default; then a generation is exactly the classic single-track episode.

* **Several training tracks** (`--tracks`): `run_simulation` runs one episode per track
  (`run_episode`); the generation number comes from the NEAT population, so it advances
  once per generation. Each track's fitness is scaled to
  laps (`max_fitness / LoadedTrack.lap_scale`, `1000 × checkpoints`); genome fitness is the
  **minimum** over tracks plus `0.001 ×` the mean (tie-break). A plain mean was tried and
  rejected: brains raced 40–50 laps round the easiest track at ~100 px/frame and crashed
  within 160 frames elsewhere, and still won. "Survived" means survived every track.
* **Held-out tracks** (`--eval-tracks`): every `eval_every` generations, deep copies of
  the generation's top 16 genomes drive each held-out track without rendering; laps
  (`cp_index / checkpoints`) and survival are stored in `Engine.last_eval`, shown in the
  headless display and appended to `data/validation/<run>.csv`.
* **Normalised inputs** (`--normalize-inputs`): `CarAI(input_scale=1/1920)` scales the
  sensor row fed to the networks (the raw distances are still used for drawing), and
  `tie_rng` picks uniformly among outputs tied for the maximum.
* **Random starts** (`--random-start`): `_episode_start` picks a checkpoint *k*, spawns
  40 px behind its midpoint heading from checkpoint *k-1* towards *k+1* (if the box and
  the 40 px ahead are clear), and rotates the checkpoint list so *k* comes first.
* The Hall of Fame file is per *run key*: the training track keys joined by `+`, plus
  `__norm` with normalised inputs, so incompatible brains and fitness scales never mix.
* **Reference car** (`--reference-brain`): after the generation's episodes, `_drive_reference`
  drives the given brain (unchanged, raw inputs) alone on each training track from the same
  start pose the population used, and reports its laps / survival next to the generation's
  fittest car (`last_reference`; terminal dashboard, or a printed line in GUI mode). It runs
  in its own episode, so it can't change the population's fitness or episode length.

## NEAT configuration highlights (`config/neat_config.ini`)

| Setting | Value | Note |
|---|---|---|
| `pop_size` | 4096 | Cars per generation. |
| `num_inputs` / `num_outputs` | 7 / 4 | Must match `Car.SENSOR_ANGLES` and the 4 actions. |
| `feed_forward`, `initial_connection` | True, full | Required by `GPUBatchInference`. |
| `activation_options`, `aggregation_options` | tanh, sum | Required by `GPUBatchInference`. |
| `elitism`, `species_elitism` | 2, 2 | |
| `max_stagnation` | 20 | Species-level (neat-python), separate from the Engine's 50-generation stop. |
| `fitness_threshold` | 1e8 | Effectively never reached; training ends by the other conditions. |

## GUI

The camera follows the fittest alive car. The main view shows the track, numbered checkpoints (the start line is green), the cars (culled to the viewport), and the leader's sensor rays. A minimap with car dots (green alive, red crashed) sits at the top-left. The right sidebar holds the stats panel and the leader's network: inputs are shaded by sensor distance, and the chosen action is highlighted.
