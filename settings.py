import pygame

# Display and shared game assets
lvl = 2

# Display
tile_size_x = 10
tile_size_y = 10
screen_width = 700
screen_height = 468

# Change for every map
level_map = lvls[lvl-1]
output_format = "jpg" if lvl not in [1, 2, 3] else "jpeg"
level_bg = pygame.image.load(f"./level_editor/lvl{lvl}.{output_format}")
scale_factor = 0.35 if lvl in [1, 2, 3, 6, 7, 8] else 0.2
jump_speed = -9 if lvl in [5, 7] else -10
