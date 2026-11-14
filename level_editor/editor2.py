import os
import sys
from sys import exit

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dependency_manager import ensure_dependencies

ensure_dependencies('pygame')

import pygame
import math

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from level_data import lvls, save_level

pygame.init()
#X — a solid wall/platform. In the editor it’s white; in the game it’s a default gray solid tile.
#P — the player’s starting position. The red square is only a marker; it creates the player rather than a solid tile.
#T — the level goal. Touching it triggers a win and awards points.
#y — an intermediate DQN checkpoint, shown in yellow.
#D — a deadly hazard. Touching it kills the player
tile_size_x, tile_size_y = 10, 10
current_tool = 'X'
selected_saw_size = 1
saws = []

lvl = 2
base_dir = os.path.dirname(__file__)
background_path = os.path.join(base_dir, f"lvl{lvl}.jpeg")
try:
    bg = pygame.image.load(background_path)
except FileNotFoundError:
    bg = None

if bg is None:
    width, height = 700, 468
else:
    width = bg.get_width()
    height = bg.get_height()

window = pygame.display.set_mode((width, height))
clock = pygame.time.Clock()

tiles = [[" " for _ in range(width // tile_size_x)] for _ in range(height // tile_size_y)]


def draw_diagonal_tile(x, y, orientation):
    points = {
        'A': [(0, 0), (0, tile_size_y), (tile_size_x, tile_size_y)],
        'B': [(0, tile_size_y), (tile_size_x, 0), (tile_size_x, tile_size_y)],
        'C': [(0, 0), (tile_size_x, 0), (0, tile_size_y)],
        'E': [(0, 0), (tile_size_x, 0), (tile_size_x, tile_size_y)],
    }.get(orientation, [(0, 0), (tile_size_x, 0), (0, tile_size_y)])
    scaled = [(x + px, y + py) for px, py in points]
    pygame.draw.polygon(window, (200, 200, 200), scaled)


def render_tiles():
    for row_idx, row in enumerate(tiles):
        for col_idx, cell in enumerate(row):
            x = col_idx * tile_size_x
            y = row_idx * tile_size_y

            if cell == 'X':
                pygame.draw.rect(window, (255, 255, 255), pygame.Rect(x, y, tile_size_x, tile_size_y), 0)
            elif cell in ('A', 'B', 'C', 'E'):
                draw_diagonal_tile(x, y, cell)
            elif cell == 'P':
                pygame.draw.rect(window, (255, 0, 0), pygame.Rect(x, y, tile_size_x, tile_size_y), 0)
            elif cell == 'T':
                pygame.draw.rect(window, (0, 255, 0), pygame.Rect(x, y, tile_size_x, tile_size_y), 0)
            elif cell == 'y':
                pygame.draw.rect(window, (255, 255, 0), pygame.Rect(x, y, tile_size_x, tile_size_y), 0)
            elif cell == 'D':
                pygame.draw.rect(window, (0, 0, 255), pygame.Rect(x, y, tile_size_x, tile_size_y), 0)
            else:
                pygame.draw.rect(window, (0, 0, 0), pygame.Rect(x, y, tile_size_x, tile_size_y), 1)

    for saw in saws:
        cx = saw['x'] * tile_size_x + tile_size_x / 2
        cy = saw['y'] * tile_size_y + tile_size_y / 2
        radius = saw['size'] * tile_size_x / 2
        pygame.draw.circle(window, (255, 0, 0), (int(cx), int(cy)), int(radius), 2)
        pygame.draw.circle(window, (255, 100, 100), (int(cx), int(cy)), max(2, int(radius * 0.35)), 0)


def set_tile_at_mouse():
    pos = pygame.mouse.get_pos()
    pos_x = pos[0] // tile_size_x
    pos_y = pos[1] // tile_size_y
    if 0 <= pos_x < len(tiles[0]) and 0 <= pos_y < len(tiles):
        tiles[pos_y][pos_x] = current_tool


def erase_tile_at_mouse():
    pos = pygame.mouse.get_pos()
    pos_x = pos[0] // tile_size_x
    pos_y = pos[1] // tile_size_y
    tiles[pos_y][pos_x] = ' '
    saws[:] = [s for s in saws if not (s['x'] == pos_x and s['y'] == pos_y)]


def export_level():
    tiles_out = [''.join(row).rstrip() for row in tiles]
    while tiles_out and tiles_out[-1] == '':
        tiles_out.pop()
    return {'tiles': tiles_out, 'objects': saws}


def load_existing_level():
    level_data = lvls[lvl - 1]
    if isinstance(level_data, dict):
        layout = level_data.get('tiles', [])
        objects = level_data.get('objects', [])
    else:
        layout = level_data
        objects = []

    for row_idx in range(len(tiles)):
        source_row = layout[row_idx] if row_idx < len(layout) else ''
        tiles[row_idx] = list(source_row[:len(tiles[row_idx])].ljust(len(tiles[row_idx])))

    saws[:] = [dict(obj) for obj in objects]


while True:
    if bg is not None:
        window.blit(bg, (0, 0))
    else:
        window.fill((30, 30, 30))

    render_tiles()
    keys = pygame.key.get_pressed()

    if keys[pygame.K_a]:
        current_tool = 'A'
    if keys[pygame.K_b]:
        current_tool = 'B'
    if keys[pygame.K_c]:
        current_tool = 'C'
    if keys[pygame.K_e]:
        current_tool = 'E'
    if keys[pygame.K_s]:
        current_tool = 'saw'
    if keys[pygame.K_SPACE]:
        current_tool = 'X'
    if keys[pygame.K_p]:
        current_tool = 'P'
    if keys[pygame.K_t]:
        current_tool = 'T'
    if keys[pygame.K_y]:
        current_tool = 'y'
    if keys[pygame.K_d]:
        current_tool = 'D'
    if keys[pygame.K_r]:
        current_tool = 'erase'
    if keys[pygame.K_1]:
        selected_saw_size = 1
    if keys[pygame.K_2]:
        selected_saw_size = 2
    if keys[pygame.K_3]:
        selected_saw_size = 3
    if keys[pygame.K_4]:
        selected_saw_size = 4

    pressed = pygame.mouse.get_pressed()
    if pressed[0]:
        pos = pygame.mouse.get_pos()
        pos_x = pos[0] // tile_size_x
        pos_y = pos[1] // tile_size_y
        if current_tool == 'erase':
            erase_tile_at_mouse()
        elif current_tool == 'saw':
            exists = any(s['x'] == pos_x and s['y'] == pos_y for s in saws)
            if not exists:
                saws.append({'type': 'saw', 'x': pos_x, 'y': pos_y, 'size': selected_saw_size})
        else:
            set_tile_at_mouse()

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            print(export_level())
            pygame.quit()
            exit()
        if event.type == pygame.MOUSEWHEEL:
            if event.y > 0:
                selected_saw_size = min(4, selected_saw_size + 1)
            else:
                selected_saw_size = max(1, selected_saw_size - 1)
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_l:
                load_existing_level()
            elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                save_level(lvl, export_level())
                print(f"Saved level {lvl} to level_data.py")

    pygame.display.update()
    clock.tick(60)
