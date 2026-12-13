import os
import pygame

from support import import_folder
from settings import scale_factor, jump_speed


class Player(pygame.sprite.Sprite):
    def __init__(self, pos, asset_scale=None, player_jump_speed=None):
        super().__init__()
        self.asset_scale = scale_factor if asset_scale is None else asset_scale
        self.player_jump_speed = jump_speed if player_jump_speed is None else player_jump_speed
        self.import_character_assets()
        self.frame_index = 0
        self.animation_speed = 0.15
        self.image = self.animations['idle'][self.frame_index]
        self.start_pos = pos
        self.rect = self.image.get_rect(topleft=pos)
        self.is_alive = True
        Player.start_pos = pos

        # player movement
        self.direction = pygame.math.Vector2(0, 0)
        self.speed = 8
        self.gravity = 0.6
        self.jump_speed = self.player_jump_speed
        self.air_speed = 0.2
        self.wall_jump_left = False
        self.wall_jump_right = False
        self.block_wall_jump = 0
        self.current_x = 0

        # player status
        self.status = 'idle'
        self.facing_right = True
        self.on_ground = False
        self.on_ceiling = False
        self.on_left = False
        self.on_right = False
        self.completed = False


    def reset(self):
        self.frame_index = 0
        self.image = self.animations['idle'][self.frame_index]
        self.rect = self.image.get_rect(topleft=self.start_pos)
        self.is_alive = True

        # player movement
        self.direction = pygame.math.Vector2(0, 0)
        self.speed = 8
        self.gravity = 0.6
        self.jump_speed = self.player_jump_speed
        self.air_speed = 0.2
        self.wall_jump_left = False
        self.wall_jump_right = False
        self.block_wall_jump = 0
        self.current_x = 0

        # player status
        self.status = 'idle'
        self.facing_right = True
        self.on_ground = False
        self.on_ceiling = False
        self.on_left = False
        self.on_right = False
        self.completed = False


    def import_character_assets(self):
        character_path = os.path.join(
            os.path.dirname(__file__), 'graphics', 'character')
        self.animations = {'idle': [], 'run': [],
                           'jump': [], 'fall': [], 'wall': []}

        for animation in self.animations.keys():
            full_path = os.path.join(character_path, animation)
            self.animations[animation] = import_folder(full_path, self.asset_scale)

    def animate(self):
        animation = self.animations[self.status]

        # loop over frame index
        self.frame_index += self.animation_speed
        if self.frame_index >= len(animation):
            self.frame_index = 0

        image = animation[int(self.frame_index)]
        if self.facing_right:
            self.image = image
        else:
            flipped_image = pygame.transform.flip(image, True, False)
            self.image = flipped_image

        # self.image = pygame.Surface((20, 20))
        # self.image.fill('red')

        # set the rect
        if self.on_ground and self.on_right:
            self.rect = self.image.get_rect(bottomright=self.rect.bottomright)
        elif self.on_ground and self.on_left:
            self.rect = self.image.get_rect(bottomleft=self.rect.bottomleft)
        elif self.on_ground:
            self.rect = self.image.get_rect(midbottom=self.rect.midbottom)
        elif self.on_ceiling and self.on_right:
            self.rect = self.image.get_rect(topright=self.rect.topright)
        elif self.on_ceiling and self.on_left:
            self.rect = self.image.get_rect(topleft=self.rect.topleft)
        elif self.on_ceiling:
            self.rect = self.image.get_rect(midtop=self.rect.midtop)

    def click_right(self):
        if self.on_ground:
            self.direction.x = 1
        else:
            self.direction.x = min(
                1, self.direction.x + self.air_speed)
        self.facing_right = True

    def click_left(self):
        if self.on_ground:
            self.direction.x = -1
        else:
            self.direction.x = max(
                -1, self.direction.x - self.air_speed)
        self.facing_right = False

    def click_jump(self):
        self.jump()

    def get_input(self):
        keys = pygame.key.get_pressed()

        self.wall_jump_right = False
        self.wall_jump_left = False

        if self.block_wall_jump > 0:
            self.block_wall_jump -= 1

        if keys[pygame.K_RIGHT]:
            self.click_right()
        elif keys[pygame.K_LEFT]:
            self.click_left()
        else:
            if self.on_ground:
                self.direction.x = 0

        if keys[pygame.K_SPACE] and (self.on_ground or self.on_left or self.on_right):
            self.click_jump()

    def get_status(self):
        if not self.on_ground and (self.on_left or self.on_right):
            self.status = "wall"
        elif self.direction.y < 0:
            self.status = 'jump'
        elif self.direction.y > 1:
            self.status = 'fall'
        else:
            if self.direction.x != 0:
                self.status = 'run'
            else:
                self.status = 'idle'

    def apply_gravity(self):
        if self.on_left or self.on_right:
            self.direction.y += self.gravity
        else:
            self.direction.y += self.gravity
        self.rect.y += self.direction.y

    def jump(self):
        self.direction.y = self.jump_speed

        if not self.on_ground:
            if self.on_left and self.block_wall_jump == 0:
                self.wall_jump_right = True
                self.direction.x = 1.25
            elif self.on_right and self.block_wall_jump == 0:
                self.wall_jump_left = True
                self.direction.x = -1.25
        else:
            self.block_wall_jump = 10

    def update_action(self, action, jump_pressed=False):
        if action not in range(6):
            raise ValueError(f"Unknown player action: {action}")

        self.wall_jump_right = False
        self.wall_jump_left = False
        if self.block_wall_jump > 0:
            self.block_wall_jump -= 1

        if action in (1, 4):
            self.click_left()
        elif action in (2, 5):
            self.click_right()
        elif self.on_ground:
            self.direction.x = 0

        if jump_pressed and (self.on_ground or self.on_left or self.on_right):
            self.click_jump()

        self.get_status()
        self.animate()
