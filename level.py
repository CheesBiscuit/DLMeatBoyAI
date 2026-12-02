from math import dist
import pygame
import time

from tiles import Tile, Ckpt, DiagonalTile, Saw
from settings import level_bg, tile_size_x, tile_size_y, screen_width, screen_height, render_blocks
from player import Player, PlayerCollection


class Level:
    def __init__(self, level_data, surface, single_player=False, background=None,
                 player_scale=None, player_jump_speed=None):
        # level setup
        self.display_surface = surface
        self.background = level_bg if background is None else background
        self.single_player = single_player
        self.player_scale = player_scale
        self.player_jump_speed = player_jump_speed
        self.player = None
        self.level_definition = level_data
        self.map = level_data
        self.objects = []
        self.normalise_level(level_data)
        self.setup_level(self.map)
        self.world_shift = 0
        self.current_x = 0
        self.num_iterations = 0

    def normalise_level(self, level_data):
        if isinstance(level_data, dict):
            self.objects = level_data.get('objects', [])
            self.map = level_data.get('tiles', [])
            return
        self.objects = []
        self.map = level_data

    def setup_level(self, layout):
        self.tiles = pygame.sprite.Group()
        self.diagonal_tiles = pygame.sprite.Group()
        self.hazards = pygame.sprite.Group()
        self.ckpts = pygame.sprite.GroupSingle()
        self.checkpoints = pygame.sprite.Group()
        self.player = None

        for row_index, row in enumerate(layout):
            for col_index, cell in enumerate(row):
                x = col_index * tile_size_x
                y = row_index * tile_size_y

                if cell == 'X':
                    tile = Tile((x, y), tile_size_x, tile_size_y)
                    self.tiles.add(tile)
                elif cell in ('A', 'B', 'C', 'E'):
                    tile = DiagonalTile((x, y), tile_size_x, tile_size_y, cell)
                    self.diagonal_tiles.add(tile)
                if cell == 'T':
                    ckpt = Ckpt((x, y), tile_size_x, tile_size_y, 'green')
                    self.ckpts.add(ckpt)
                elif cell == 'y':
                    checkpoint = Ckpt(
                        (x, y), tile_size_x, tile_size_y, 'yellow', points=100
                    )
                    self.checkpoints.add(checkpoint)
                if cell == 'P':
                    if self.single_player:
                        self.player = Player(
                            (x, y),
                            use_brain=False,
                            asset_scale=self.player_scale,
                            player_jump_speed=self.player_jump_speed,
                        )
                    else:
                        self.player_collection = PlayerCollection(
                            (x, y), self.display_surface)
                if cell == 'D':
                    hazard = Tile((x, y), tile_size_x, tile_size_y, 'blue')
                    self.hazards.add(hazard)

        for obj in self.objects:
            if obj.get('type') == 'checkpoint':
                x = obj.get('x', 0) * tile_size_x
                y = obj.get('y', 0) * tile_size_y
                checkpoint = Ckpt(
                    (x, y), tile_size_x, tile_size_y, 'yellow', points=100
                )
                self.checkpoints.add(checkpoint)
                continue
            if obj.get('type') != 'saw':
                continue
            x = obj.get('x', 0) * tile_size_x + tile_size_x / 2
            y = obj.get('y', 0) * tile_size_y + tile_size_y / 2
            size = obj.get('size', 1)
            saw = Saw((x, y), size=size)
            self.hazards.add(saw)

    def _solid_collision_test(self, sprite, rect):
        if isinstance(sprite, DiagonalTile):
            points = [
                (rect.left, rect.top),
                (rect.right, rect.top),
                (rect.left, rect.bottom),
                (rect.right, rect.bottom),
                (rect.centerx, rect.centery),
            ]
            for px, py in points:
                if sprite.contains_point(px, py):
                    return True
            return False
        return sprite.rect.colliderect(rect)

    @staticmethod
    def _unwrap_player(player):
        return player.sprite if hasattr(player, 'sprite') else player

    def _resolve_diagonal_support(self, player):
        player = self._unwrap_player(player)
        if player.direction.y >= 0:
            for sprite in self.diagonal_tiles.sprites():
                if not (sprite.rect.left <= player.rect.right and sprite.rect.right >= player.rect.left):
                    continue
                if not (sprite.rect.top <= player.rect.bottom + 8 and sprite.rect.bottom >= player.rect.top):
                    continue
                sample_x = min(max(player.rect.centerx, sprite.rect.left), sprite.rect.right)
                if sprite.contains_point(sample_x, player.rect.bottom):
                    support_y = sprite.support_y_at_x(sample_x)
                    if player.rect.bottom <= support_y + 6 and player.rect.bottom >= support_y - 12:
                        player.rect.bottom = support_y
                        player.direction.y = 0
                        player.on_ground = True
                        return

    def horizontal_movement_collision(self, player):
        player = self._unwrap_player(player)
        player.rect.x += player.direction.x * player.speed

        for sprite in list(self.tiles.sprites()) + list(self.diagonal_tiles.sprites()):
            if self._solid_collision_test(sprite, player.rect):
                if player.direction.x < 0:
                    player.rect.left = sprite.rect.right
                    player.on_left = True
                    player.current_x = player.rect.left
                    player.direction.x = 0
                elif player.direction.x > 0:
                    player.rect.right = sprite.rect.left
                    player.on_right = True
                    player.current_x = player.rect.right
                    player.direction.x = 0

        if player.on_left and (player.rect.left < player.current_x or player.rect.left > player.current_x):
            player.on_left = False
        if player.on_right and (player.rect.right > player.current_x or player.rect.right < player.current_x):
            player.on_right = False

    def vertical_movement_collision(self, player):
        player = self._unwrap_player(player)
        player.apply_gravity()
        player.on_ground = False
        player.on_ceiling = False

        for sprite in list(self.tiles.sprites()) + list(self.diagonal_tiles.sprites()):
            if self._solid_collision_test(sprite, player.rect):
                if player.direction.y > 0:
                    player.rect.bottom = sprite.rect.top
                    player.direction.y = 0
                    player.on_ground = True
                elif player.direction.y < 0:
                    player.rect.top = sprite.rect.bottom
                    player.direction.y = 0
                    player.on_ceiling = True

        self._resolve_diagonal_support(player)

        if player.on_ground and player.direction.y < 0 or player.direction.y > 1:
            player.on_ground = False
        if player.on_ceiling and player.direction.y > 0.1:
            player.on_ceiling = False

    def check_ckpt_dist(self, player, announce=True):
        player = self._unwrap_player(player)

        for ckpt in self.ckpts.sprites():
            if ckpt.rect.colliderect(player.rect):
                player.is_alive = False
                player.completed = True
                player.assign_fitness(ckpt.points)
                if announce:
                    print("WON")
                return True
        return False

    def is_dead(self, player):
        player = self._unwrap_player(player)
        if player.rect.x <= 0 or player.rect.x >= screen_width or player.rect.y <= 0 or player.rect.y >= screen_height:
            player.is_alive = False
            player.assign_fitness(0)
            return 'out_of_bounds'
        for hazard in self.hazards.sprites():
            if hasattr(hazard, 'collides_with_rect') and hazard.collides_with_rect(player.rect):
                player.is_alive = False
                player.assign_fitness(0)
                return 'hazard'
            elif hazard.rect.colliderect(player.rect):
                player.is_alive = False
                player.assign_fitness(0)
                return 'hazard'
        return None

    def step_single(self, action, jump_pressed=False):
        if not self.single_player or self.player is None:
            raise RuntimeError("This level was not initialized for a single player")

        self.player.update_action(action, jump_pressed)
        self.horizontal_movement_collision(self.player)
        self.vertical_movement_collision(self.player)
        success = self.check_ckpt_dist(self.player, announce=False)
        death_reason = self.is_dead(self.player)
        return success, death_reason

    def run(self):
        # background
        self.display_surface.blit(self.background, (0, 0))

        # level tiles
        if render_blocks:
            self.tiles.draw(self.display_surface)
            self.diagonal_tiles.draw(self.display_surface)
            self.hazards.draw(self.display_surface)
            self.ckpts.draw(self.display_surface)
            self.checkpoints.draw(self.display_surface)

        # player
        num_alive = self.player_collection.update()
        for player in self.player_collection.players:
            if player.sprite.is_alive:
                self.horizontal_movement_collision(player)
                self.vertical_movement_collision(player)
                self.check_ckpt_dist(player)
                self.is_dead(player)
            player.draw(self.display_surface)
        if num_alive == 0:
            self.player_collection.evolve_population(self.level_definition)
            self.num_iterations += 1
