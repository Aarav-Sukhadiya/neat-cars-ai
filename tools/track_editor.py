"""Draw a large (8000x8000) spline track from scratch.

    python tools/track_editor.py

Left click places spline nodes; S renders the road to assets/tracks/custom.png,
generates perpendicular checkpoints into data/tracks/custom.json and registers
(or updates) the "custom" entry in config/track_config.json.
"""

import json
import math
import os
import sys

import pygame

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.spline import spline_points  # noqa: E402
from src.track_geometry import checkpoints_along, heading_deg  # noqa: E402
from src.tracks import register_track  # noqa: E402

MAP_W, MAP_H = 8000, 8000
DEFAULT_ROAD_WIDTH = 85          # brush radius of the road, px
CHECKPOINT_SPACING = 150.0       # px of spline between checkpoints
CHECKPOINT_OVERHANG = 30         # checkpoints reach this far past the road edge
SPLINE_STEPS = 20


def spline_for(nodes, closed=False):
    return spline_points(nodes, closed=closed, steps=SPLINE_STEPS)


def draw_thick_line(surface, p1, p2, thickness, color=(0, 0, 0)):
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    dist = math.hypot(dx, dy)
    steps = max(int(dist), 1)
    for i in range(steps):
        x = p1[0] + dx * (i / steps)
        y = p1[1] + dy * (i / steps)
        pygame.draw.circle(surface, color, (int(x), int(y)), thickness)


def checkpoints_for(nodes, closed, road_width):
    """Checkpoints across the road every CHECKPOINT_SPACING px of the spline."""
    return checkpoints_along(spline_for(nodes, closed), CHECKPOINT_SPACING,
                             half_width=road_width + CHECKPOINT_OVERHANG)


def start_fields(nodes):
    """Start pose config fields: the first node, heading towards the second."""
    fields = {}
    if nodes:
        fields["start_pos"] = [int(nodes[0][0]), int(nodes[0][1])]
    if len(nodes) > 1:
        fields["start_angle"] = int(heading_deg(nodes[0], nodes[1]))
    return fields


def save_track(nodes, closed, road_width):
    print("Saving track...")
    surf = pygame.Surface((MAP_W, MAP_H))
    surf.fill((255, 255, 255))

    spline = spline_for(nodes, closed)
    for i in range(len(spline) - 1):
        draw_thick_line(surf, spline[i], spline[i + 1], road_width)

    os.makedirs("assets/tracks", exist_ok=True)
    os.makedirs("data/tracks", exist_ok=True)
    pygame.image.save(surf, "assets/tracks/custom.png")

    with open("data/tracks/custom.json", "w") as f:
        json.dump(checkpoints_for(nodes, closed, road_width), f, indent=4)

    # Register / update the "custom" track entry (always pointing at the files written above).
    fields = {"image": "assets/tracks/custom.png", "checkpoints": "data/tracks/custom.json", **start_fields(nodes)}
    track_id = register_track("custom", fields, defaults={"name": "Custom", "max_frames": 7200})
    print(f"Saved custom.png and custom.json! You can now run: python main.py --track {track_id}")


def main():
    pygame.init()
    info = pygame.display.Info()
    SCREEN_W = min(1280, int(info.current_w * 0.95))
    SCREEN_H = min(720, int(info.current_h * 0.95))
    screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
    pygame.display.set_caption("Track Editor - Draw Super Large Maps")
    font = pygame.font.SysFont("monospace", 16)

    nodes = []
    road_width = DEFAULT_ROAD_WIDTH
    camera_x, camera_y = MAP_W // 2 - SCREEN_W // 2, MAP_H // 2 - SCREEN_H // 2
    zoom = 1.0

    running = True
    closed = False
    panning = False
    last_mouse = (0, 0)
    clock = pygame.time.Clock()

    while running:
        mx, my = pygame.mouse.get_pos()
        world_x = (mx / zoom) + camera_x
        world_y = (my / zoom) + camera_y
    
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:
                    nodes.append((world_x, world_y))
                elif event.button == 3:
                    panning = True
                    last_mouse = (mx, my)
                elif event.button == 4:
                    zoom = min(2.0, zoom + 0.1)
                elif event.button == 5:
                    zoom = max(0.1, zoom - 0.1)
            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button == 3:
                    panning = False
            elif event.type == pygame.MOUSEMOTION:
                if panning:
                    dx = mx - last_mouse[0]
                    dy = my - last_mouse[1]
                    camera_x -= dx / zoom
                    camera_y -= dy / zoom
                    last_mouse = (mx, my)
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_z and (pygame.key.get_mods() & pygame.KMOD_CTRL):
                    if nodes: nodes.pop()
                elif event.key == pygame.K_c:
                    closed = not closed
                elif event.key == pygame.K_s:
                    save_track(nodes, closed, road_width)
                elif event.key == pygame.K_EQUALS:
                    road_width += 5
                elif event.key == pygame.K_MINUS:
                    road_width = max(10, road_width - 5)

        keys = pygame.key.get_pressed()
        pan_speed = 20.0 / zoom
        if keys[pygame.K_LEFT]:
            camera_x -= pan_speed
        if keys[pygame.K_RIGHT]:
            camera_x += pan_speed
        if keys[pygame.K_UP]:
            camera_y -= pan_speed
        if keys[pygame.K_DOWN]:
            camera_y += pan_speed

        screen.fill((40, 40, 40))
    
        def w2s(wx, wy):
            return int((wx - camera_x) * zoom), int((wy - camera_y) * zoom)
    
        # Draw Grid
        grid_size = int(1000 * zoom)
        if grid_size > 10:
            for x in range(0, int(MAP_W * zoom), grid_size):
                pygame.draw.line(screen, (60, 60, 60), (x - camera_x*zoom, 0), (x - camera_x*zoom, SCREEN_H))
            for y in range(0, int(MAP_H * zoom), grid_size):
                pygame.draw.line(screen, (60, 60, 60), (0, y - camera_y*zoom), (SCREEN_W, y - camera_y*zoom))
    
        # Draw Spline
        spline = spline_for(nodes, closed)
        if len(spline) > 1:
            for i in range(len(spline)-1):
                p1 = w2s(*spline[i])
                p2 = w2s(*spline[i+1])
                pygame.draw.line(screen, (100, 100, 100), p1, p2, max(1, int(road_width * 2 * zoom)))
                pygame.draw.line(screen, (255, 255, 0), p1, p2, max(1, int(2 * zoom)))
            
        # Draw Nodes
        for i, node in enumerate(nodes):
            sx, sy = w2s(*node)
            color = (0, 255, 0) if i == 0 else (255, 0, 0)
            pygame.draw.circle(screen, color, (sx, sy), max(4, int(10 * zoom)))
            if i > 0:
                psx, psy = w2s(*nodes[i-1])
                pygame.draw.line(screen, (255, 100, 100), (psx, psy), (sx, sy), 1)
            
        if closed and len(nodes) > 1:
            psx, psy = w2s(*nodes[-1])
            sx, sy = w2s(*nodes[0])
            pygame.draw.line(screen, (255, 100, 100), (psx, psy), (sx, sy), 1)

        # UI
        info = [
            "TRACK EDITOR (8000x8000)",
            "Left Click: Place Node",
            "Right Click + Drag OR Arrow Keys: Pan Camera",
            "Scroll Wheel: Zoom in/out",
            f"Zoom: {zoom:.1f}x",
            "Ctrl+Z: Undo Node",
            f"C: Toggle Closed Loop ({'ON' if closed else 'OFF'})",
            f"+/-: Road Width ({road_width})",
            "S: Save as 'custom' track"
        ]
        for i, text in enumerate(info):
            s = font.render(text, True, (255, 255, 255))
            screen.blit(s, (10, 10 + i * 25))

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


if __name__ == "__main__":
    main()
