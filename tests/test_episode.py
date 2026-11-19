"""run_episode without an Engine: an in-memory track, no chdir, no spies."""

import os

import neat
import numpy as np
import pygame

from src.ai.episode import EpisodeObserver, StartPose, run_episode
from src.render.track import Track
from src.tracks import LoadedTrack

NEAT_CONFIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "neat_config.ini")


def _track(max_frames=20):
    pygame.init()
    t = Track(1000, 400)
    pygame.draw.rect(t.mask_surface, (0, 0, 0), (40, 40, 920, 320))
    return LoadedTrack("t", "T", "", "", None, [[400, 40, 400, 360]], (200, 200), 0, max_frames, t)


def test_episode_runs_max_frames_and_reports_every_car():
    config = neat.config.Config(neat.DefaultGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet,
                                neat.DefaultStagnation, NEAT_CONFIG)
    config.pop_size = 6
    genomes = list(neat.Population(config).population.items())
    frames = []

    class Count(EpisodeObserver):
        def on_frame(self, frame):
            frames.append(frame.frame)

    track = _track()
    r = run_episode(genomes, config, track, StartPose.of(track), observer=Count())
    assert len(r.fitness) == len(r.alive) == 6
    assert frames == list(range(1, len(frames) + 1)) and len(frames) <= 19   # last frame isn't observed


def test_companions_drive_alongside_without_changing_the_population():
    import copy
    config = neat.config.Config(neat.DefaultGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet,
                                neat.DefaultStagnation, NEAT_CONFIG)
    config.pop_size = 6
    genomes = list(neat.Population(config).population.items())
    reference = copy.deepcopy(genomes[0][1])
    track = _track(max_frames=40)
    seen = []

    class Watch(EpisodeObserver):
        def on_frame(self, frame):
            seen.append((frame.frame, [c.cars[0].center[:] for c in frame.companions]))

    plain = run_episode(copy.deepcopy(genomes), config, track, StartPose.of(track))
    with_ref = run_episode(copy.deepcopy(genomes), config, track, StartPose.of(track), observer=Watch(),
                           companions=[reference])
    for field in ("fitness", "alive", "driven_distance", "frames_alive", "cp_index"):
        assert np.array_equal(getattr(plain, field), getattr(with_ref, field)), field
    assert len(with_ref.fitness) == 6
    centres = [c[0] for _, c in seen]
    assert len(seen) > 2 and centres[0] != centres[-1]          # the companion car actually drives


def test_on_end_runs_even_when_every_car_crashes_on_the_first_frame():
    """Regression: the window was only drawn (and its events handled) for frames the
    episode continued past, so when every car crashed at once nothing was drawn at all."""
    config = neat.config.Config(neat.DefaultGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet,
                                neat.DefaultStagnation, NEAT_CONFIG)
    config.pop_size = 5
    genomes = list(neat.Population(config).population.items())
    track = _track(max_frames=40)
    calls = []

    class Watch(EpisodeObserver):
        def on_frame(self, frame):
            calls.append(("frame", frame.frame))

        def on_end(self, frame):
            calls.append(("end", frame.frame, frame.car_ai.remaining_cars))

    into_wall = StartPose([1000 - 30 - 2, 185], 0, [])          # 2 px from the right edge, heading into it
    run_episode(genomes, config, track, into_wall, observer=Watch())
    assert calls == [("end", 1, 0)]

    calls.clear()
    run_episode(genomes, config, track, StartPose.of(track), max_frames=3, observer=Watch())
    assert calls[-1][0] == "end" and calls[-1][1] == 3 and [c[0] for c in calls].count("end") == 1
