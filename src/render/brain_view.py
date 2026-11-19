"""Live view of one car's neural network (the best car's, in the training window).

The network is run with neat-python on the car's current sensor readings, so every node
shows its real activation this frame:

* inputs (left): the 7 sensors, with the measured distance as a bar and in pixels;
* hidden nodes (middle), in columns by depth;
* outputs (right): the 4 actions with their activation (-1..1); the highest, the
  action the car takes, is highlighted.

Connections are coloured by sign (``theme.POS`` / ``theme.NEG``) and drawn thicker for
larger weights and brighter when the signal flowing through them is strong. Disabled
connections, and hidden nodes that can't reach an output, are not drawn.
"""

import math
from typing import Dict, Optional

import neat
import numpy as np
import pygame

from src.render import theme
from src.render.car import Car

ACTION_NAMES = ("LEFT", "RIGHT", "ACCEL", "BRAKE")
SENSOR_NAMES = tuple(f"{a:+d}°".replace("+0°", "0°") for a in Car.SENSOR_ANGLES)


def node_depths(input_keys, output_keys, connections) -> Dict[int, int]:
    """Column of every node reachable from the inputs: inputs 0, others 1 + deepest
    predecessor. Outputs are put in one column after the deepest hidden node."""
    preds: Dict[int, list] = {}
    for a, b in connections:
        preds.setdefault(b, []).append(a)
    depth = {k: 0 for k in input_keys}

    def visit(n, stack=()):
        if n in depth:
            return depth[n]
        if n in stack:                      # cycle (shouldn't happen in feed-forward)
            return 1
        ps = preds.get(n, [])
        depth[n] = 1 + max((visit(p, stack + (n,)) for p in ps), default=0)
        return depth[n]

    for n in list(preds) + list(output_keys):
        visit(n)
    outputs = set(output_keys)
    last = max((d for n, d in depth.items() if n not in outputs), default=0) + 1
    for k in output_keys:
        depth[k] = last
    return depth


class NetworkView:
    """Lay out once per genome, then ``draw`` every frame with fresh sensor inputs."""

    def __init__(self):
        self._key = None
        self.genome = None
        self.net = None
        self.layout: Dict[int, tuple] = {}
        self.values: Dict[int, float] = {}
        self.rect = pygame.Rect(0, 0, 0, 0)

    def set_brain(self, genome, config: neat.Config, rect: pygame.Rect) -> None:
        key = (id(genome), tuple(rect))
        if key == self._key:
            return
        self._key, self.genome, self.config, self.rect = key, genome, config, pygame.Rect(rect)
        self.net = neat.nn.FeedForwardNetwork.create(genome, config)
        gc = config.genome_config
        self.input_keys, self.output_keys = list(gc.input_keys), list(gc.output_keys)
        self.connections = [(c.key, c.weight) for c in genome.connections.values() if c.enabled]
        evaluated = {n for n, *_ in self.net.node_evals} | set(self.input_keys)
        # Only what can affect an output (what neat-python actually evaluates).
        self.connections = [((a, b), w) for (a, b), w in self.connections if a in evaluated and b in evaluated]
        depth = node_depths(self.input_keys, self.output_keys, [k for k, _ in self.connections])
        self.hidden = [n for n in evaluated if n not in self.input_keys and n not in self.output_keys]

        r = self.rect
        x_in, x_out = r.x + 104, r.right - 100
        cols = max(depth[k] for k in self.output_keys)
        layout = {}
        for i, k in enumerate(self.input_keys):
            layout[k] = (x_in, r.y + 16 + (r.h - 32) * (i + 0.5) / len(self.input_keys))
        for i, k in enumerate(self.output_keys):
            layout[k] = (x_out, r.y + 16 + (r.h - 32) * (i + 0.5) / len(self.output_keys))
        by_col: Dict[int, list] = {}
        for n in sorted(self.hidden):
            by_col.setdefault(depth.get(n, 1), []).append(n)
        for col, nodes in by_col.items():
            x = x_in + (x_out - x_in) * col / cols
            for i, n in enumerate(nodes):
                layout[n] = (x, r.y + 20 + (r.h - 40) * (i + 0.5) / len(nodes))
        self.layout = layout
        self.max_w = max((abs(w) for _, w in self.connections), default=1.0) or 1.0

    def update(self, sensor_distances, input_scale: Optional[float] = None) -> int:
        """Run the network on raw sensor distances; return the chosen action (argmax)."""
        x = np.asarray(sensor_distances, dtype=np.float64)
        self.raw_inputs = x
        if input_scale is not None:
            x = x * input_scale
        outputs = self.net.activate(x.tolist())
        self.values = dict(self.net.values)
        self.choice = int(np.argmax(outputs))
        return self.choice

    def draw(self, surf: pygame.Surface, alive: bool = True) -> None:
        if self.net is None:
            theme.text(surf, "no car selected yet", self.rect.center, 14, theme.FAINT, "center")
            return
        # Connections first, on a transparent layer so strong signals glow over weak ones.
        layer = pygame.Surface(surf.get_size(), pygame.SRCALPHA)
        for (a, b), w in sorted(self.connections, key=lambda c: abs(c[1])):
            if a not in self.layout or b not in self.layout:
                continue
            # Raw pixel inputs aren't on the -1..1 activation scale: brightness = weight only.
            src = 1.0 if a in self.input_keys else abs(self.values.get(a, 0.0))
            strength = min(1.0, abs(w) / self.max_w)
            alpha = int(50 + 205 * min(1.0, 0.35 + 0.65 * abs(src)) * (0.35 + 0.65 * strength))
            color = (*(theme.POS if w > 0 else theme.NEG), alpha)
            width = 1 + int(round(4 * math.sqrt(strength)))
            pygame.draw.line(layer, color, self.layout[a], self.layout[b], width)
        surf.blit(layer, (0, 0))

        # Inputs: sensor name, distance bar, node.
        max_d = float(Car.SENSORS_DRAW_DISTANCE)
        for i, k in enumerate(self.input_keys):
            x, y = self.layout[k]
            d = float(self.raw_inputs[i]) if hasattr(self, "raw_inputs") else 0.0
            theme.text(surf, SENSOR_NAMES[i], (self.rect.x + 2, y), 13, theme.MUTED, "midleft")
            theme.bar(surf, (self.rect.x + 40, y - 3, 48, 6), math.sqrt(d / max_d), theme.ACCENT)
            theme.text(surf, f"{d:.0f}", (self.rect.x + 40, y + 4), 10, theme.FAINT)
            # Red when a wall is close, teal when the road is open.
            pygame.draw.circle(surf, theme.activation_color(2 * math.sqrt(d / max_d) - 1), (int(x), int(y)), 9)
            pygame.draw.circle(surf, theme.EDGE, (int(x), int(y)), 9, 1)

        for n in self.hidden:
            if n in self.layout:
                x, y = self.layout[n]
                pygame.draw.circle(surf, theme.activation_color(self.values.get(n, 0.0)), (int(x), int(y)), 8)
                pygame.draw.circle(surf, theme.EDGE, (int(x), int(y)), 8, 1)

        # Outputs: node, action name, activation bar; the chosen action highlighted.
        for i, k in enumerate(self.output_keys):
            x, y = self.layout[k]
            v = self.values.get(k, 0.0)
            chosen = i == getattr(self, "choice", -1)
            if chosen:
                pygame.draw.circle(surf, theme.WARN if alive else theme.FAINT, (int(x), int(y)), 15, 2)
            pygame.draw.circle(surf, theme.activation_color(v), (int(x), int(y)), 10)
            pygame.draw.circle(surf, theme.EDGE, (int(x), int(y)), 10, 1)
            name_color = (theme.WARN if alive else theme.TEXT) if chosen else theme.MUTED
            theme.text(surf, ACTION_NAMES[i], (x + 20, y - 1), 13, name_color, "bottomleft", bold=chosen)
            theme.signed_bar(surf, (x + 20, y + 3, 70, 6), v)

    def stats(self) -> str:
        if self.net is None:
            return ""
        return f"{len(self.hidden)} hidden · {len(self.connections)} connections"
