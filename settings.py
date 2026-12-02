import pygame
from level_data import lvls
# Control
lvl = 1
train = True
get_nn_inputs = True
max_alive_time = 3
load_weights = False
render_blocks = True
save_img = False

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

# Nnet
GEN_SIZE = 170
generation_size = GEN_SIZE if train else 1
N_INPUT, N_HIDDEN, N_OUTPUT = 3, 10, 2
MUTATION_WEIGHT_MODIFY_CHANCE = 0.2
MUTATION_ARRAY_MIX_PERC = 0.5
MUTATION_CUT_OFF = 0.4
MUTATION_BAD_TO_KEEP = 0.2
MUTATION_MODIFY_CHANCE_LIMIT = 0.2
