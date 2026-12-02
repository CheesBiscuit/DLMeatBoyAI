import os
import sys

from dependency_manager import ensure_dependencies

ensure_dependencies('numpy', 'pygame', 'scipy')

import pygame

from settings import *
from level import Level

if save_img:
    os.makedirs(f'./output/level_{lvl}', exist_ok=True)

# Pygame setup
pygame.init()
screen = pygame.display.set_mode((screen_width, screen_height))
clock = pygame.time.Clock()
level = Level(level_map, screen)

frame = 0
while True:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit()
            sys.exit()

    screen.fill('black')
    level.run()

    if save_img:
        pygame.image.save(screen, f"./output/level_{lvl}/{frame}.jpg")
        frame += 1

    pygame.display.update()
    clock.tick(60)
