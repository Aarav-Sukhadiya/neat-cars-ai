"""run_episode without an Engine: an in-memory track, no chdir, no spies."""

import os

import neat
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
