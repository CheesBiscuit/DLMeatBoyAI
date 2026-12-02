import math
import pygame


class Tile(pygame.sprite.Sprite):
    def __init__(self, pos, size_x, size_y, color='grey'):
        super().__init__()

        self.image = pygame.Surface((size_x, size_y))
        self.image.fill(color)
        self.rect = self.image.get_rect(topleft=pos)

    def update(self, x_shift):
        self.rect.x += x_shift


class Ckpt(pygame.sprite.Sprite):
    def __init__(self, pos, size_x, size_y, color, points=10):
        super().__init__()

        self.image = pygame.Surface((size_x, size_y))
        self.image.fill(color)
        self.rect = self.image.get_rect(topleft=pos)
        self.points = points


class DiagonalTile(pygame.sprite.Sprite):
    """A triangular solid wedge that behaves like a 45-degree slope.

    The solid region is defined by a triangle inside a single tile.  The geometry is
    intentionally small and explicit so it can be resolved with a few point checks
    instead of a full polygon collider.
    """

    def __init__(self, pos, size_x, size_y, orientation, color=(180, 180, 180)):
        super().__init__()
        self.orientation = orientation
        self.size_x = size_x
        self.size_y = size_y
        self.rect = pygame.Rect(pos[0], pos[1], size_x, size_y)
        self.color = color
        self.image = pygame.Surface((size_x, size_y), pygame.SRCALPHA)
        self._draw_triangle()

    def _draw_triangle(self):
        self.image.fill((0, 0, 0, 0))
        points = self._triangle_points()
        pygame.draw.polygon(self.image, self.color, points)
        pygame.draw.polygon(self.image, (90, 90, 90), points, 1)

    def _triangle_points(self):
        w = self.size_x
        h = self.size_y
        if self.orientation == 'A':
            return [(0, 0), (0, h), (w, h)]
        if self.orientation == 'B':
            return [(0, h), (w, 0), (w, h)]
        if self.orientation == 'C':
            return [(0, 0), (w, 0), (0, h)]
        if self.orientation == 'E':
            return [(0, 0), (w, 0), (w, h)]
        return [(0, 0), (w, 0), (0, h)]

    def contains_point(self, px, py):
        local_x = px - self.rect.left
        local_y = py - self.rect.top
        points = self._triangle_points()
        x1, y1 = points[0]
        x2, y2 = points[1]
        x3, y3 = points[2]

        area = (-y2 * x3 + y1 * (-x2 + x3) + x1 * (y2 - y3))
        if abs(area) < 1e-7:
            return False

        s = 1 / area * (x1 * y2 - y1 * x2 + (y1 - y2) * local_x + (x2 - x1) * local_y)
        t = 1 / area * (x1 * y3 - y1 * x3 + (y1 - y3) * local_x + (x3 - x1) * local_y)
        return s >= 0 and t >= 0 and s + t <= 1

    def support_y_at_x(self, world_x):
        local_x = world_x - self.rect.left
        if self.orientation in ('A', 'C'):
            return self.rect.top + min(self.size_y, max(0, local_x))
        if self.orientation in ('B', 'E'):
            return self.rect.top + min(self.size_y, max(0, self.size_y - local_x))
        return self.rect.top

    def triangle_top(self):
        return self.rect.top


class Saw(pygame.sprite.Sprite):
    """Circular saw hazard.

    The saw is positioned by its center in world coordinates, but the level data stores
    the anchor grid cell.  A diameter of 1 means 10 px because the tile size is 10x10.
    """

    def __init__(self, pos, size=1, color=(200, 0, 0), rotation_speed=0.18):
        super().__init__()
        self.size = max(1, min(4, int(size)))
        self.tile_size = 10
        self.radius = (self.size * self.tile_size) / 2
        self.center = pygame.math.Vector2(pos)
        self.rotation = 0.0
        self.rotation_speed = rotation_speed
        self.image = self._build_surface()
        self.rect = self.image.get_rect(center=self.center)

    def _build_surface(self):
        diameter = int(self.radius * 2)
        surface = pygame.Surface((diameter + 4, diameter + 4), pygame.SRCALPHA)
        cx = diameter / 2 + 2
        cy = diameter / 2 + 2
        radius = max(4, int(self.radius))

        pygame.draw.circle(surface, (40, 40, 45), (int(cx), int(cy)), radius)
        pygame.draw.circle(surface, (220, 220, 220), (int(cx), int(cy)), radius, 2)

        for i in range(12):
            angle = (i / 12) * math.tau
            inner = radius * 0.35
            outer = radius * 0.95
            x1 = cx + math.cos(angle) * inner
            y1 = cy + math.sin(angle) * inner
            x2 = cx + math.cos(angle) * outer
            y2 = cy + math.sin(angle) * outer
            pygame.draw.line(surface, (140, 140, 145), (x1, y1), (x2, y2), 2)

        return surface

    def update(self):
        self.rotation = (self.rotation + self.rotation_speed) % 360
        self.image = pygame.transform.rotate(self._build_surface(), self.rotation)
        self.rect = self.image.get_rect(center=self.center)

    def collides_with_rect(self, rect):
        closest_x = min(max(self.center.x, rect.left), rect.right)
        closest_y = min(max(self.center.y, rect.top), rect.bottom)
        dx = self.center.x - closest_x
        dy = self.center.y - closest_y
        return (dx * dx + dy * dy) <= (self.radius * self.radius)

    def grid_anchor(self):
        return int(self.center.x / self.tile_size), int(self.center.y / self.tile_size)
