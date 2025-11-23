import pygame
import sys
from dataclasses import dataclass
from typing import Tuple, List, Dict, Optional
from collections import deque
import heapq
import itertools
tie_breaker = itertools.count()  # prevents Cell comparison in heapq


# ---------- Configuration ----------
WINDOW_WIDTH = 900
WINDOW_HEIGHT = 900
ROWS = 45
FPS = 60

# Colors
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GREY = (200, 200, 200)
GREEN = (0, 200, 0)
RED = (220, 30, 30)
BLUE = (0, 150, 255)      # visited cells
YELLOW = (255, 225, 0)    # final path
ORANGE = (255, 165, 0)    # weighted terrain

CELL_SIZE = WINDOW_WIDTH // ROWS

counter = itertools.count()  # counter for heapq tie-breaking

@dataclass
class Cell:
    row: int
    col: int
    size: int
    is_wall: bool = False
    is_start: bool = False
    is_end: bool = False
    is_visited: bool = False
    is_path: bool = False
    is_weighted: bool = False
    weight: int = 1

    def get_pos(self) -> Tuple[int, int]:
        return (self.row, self.col)

    def draw(self, surface):
        x = self.col * self.size
        y = self.row * self.size
        rect = pygame.Rect(x, y, self.size, self.size)

        if self.is_start:
            color = GREEN
        elif self.is_end:
            color = RED
        elif self.is_path:
            color = YELLOW
        elif self.is_visited:
            color = BLUE
        elif self.is_wall:
            color = BLACK
        elif self.is_weighted:
            color = ORANGE
        else:
            color = WHITE

        pygame.draw.rect(surface, color, rect)
        pygame.draw.rect(surface, GREY, rect, 1)


def make_grid(rows: int, size: int) -> List[List[Cell]]:
    return [[Cell(r, c, size) for c in range(rows)] for r in range(rows)]


def draw_grid(surface, grid: List[List[Cell]]):
    surface.fill(WHITE)
    for row in grid:
        for cell in row:
            cell.draw(surface)


def get_clicked_pos(pos: Tuple[int, int], rows: int, size: int) -> Tuple[int, int]:
    x, y = pos
    col = x // size
    row = y // size
    return max(0, min(rows - 1, row)), max(0, min(rows - 1, col))


def clear_grid(grid: List[List[Cell]]):
    for row in grid:
        for cell in row:
            cell.is_wall = False
            cell.is_start = False
            cell.is_end = False
            cell.is_visited = False
            cell.is_path = False
            cell.is_weighted = False
            cell.weight = 1

# ---------- Algorithms ----------
def bfs(grid: List[List[Cell]], start: Cell, end: Cell, screen) -> bool:
    queue = deque([start])
    came_from = {start.get_pos(): None}

    while queue:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); sys.exit()
        current = queue.popleft()
        if current != start:
            current.is_visited = True
        if current == end:
            reconstruct_path(came_from, start, end)
            return True
        for neighbor in get_neighbors(current, grid):
            if neighbor.get_pos() not in came_from and not neighbor.is_wall:
                came_from[neighbor.get_pos()] = current
                queue.append(neighbor)
        draw_grid(screen, grid); pygame.display.flip(); pygame.time.delay(12)
    return False


def dfs(grid: List[List[Cell]], start: Cell, end: Cell, screen) -> bool:
    stack = [start]
    came_from = {start.get_pos(): None}

    while stack:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); sys.exit()
        current = stack.pop()
        if current != start:
            current.is_visited = True
        if current == end:
            reconstruct_path(came_from, start, end)
            return True
        for neighbor in get_neighbors(current, grid):
            if neighbor.get_pos() not in came_from and not neighbor.is_wall:
                came_from[neighbor.get_pos()] = current
                stack.append(neighbor)
        draw_grid(screen, grid); pygame.display.flip(); pygame.time.delay(12)
    return False


def dijkstra(grid, start, end, screen):
    if start is None or end is None:
        return False  # Don't run if start/end not set

    pq = []
    heapq.heappush(pq, (0, next(tie_breaker), start))  # FIXED first push
    came_from = {start.get_pos(): None}
    cost_so_far = {start.get_pos(): 0}

    while pq:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
        current_cost, _, current = heapq.heappop(pq)
        if current != start:
            current.is_visited = True

        if current == end:
            reconstruct_path(came_from, start, end)
            return True

        for neighbor in get_neighbors(current, grid):
            if neighbor.is_wall:
                continue
            if neighbor.weight is None:
                neighbor.weight = 1  # safety
            new_cost = cost_so_far[current.get_pos()] + neighbor.weight
            npos = neighbor.get_pos()
            if npos not in cost_so_far or new_cost < cost_so_far[npos]:
                cost_so_far[npos] = new_cost
                came_from[npos] = current
                heapq.heappush(pq, (new_cost, next(tie_breaker), neighbor))  # FIXED push
        draw_grid(screen, grid)
        pygame.display.flip()
        pygame.time.delay(12)
    return False


def get_neighbors(cell: Cell, grid: List[List[Cell]]) -> List[Cell]:
    neighbors = []
    for dr, dc in [(1,0), (-1,0), (0,1), (0,-1)]:
        r, c = cell.row + dr, cell.col + dc
        if 0 <= r < ROWS and 0 <= c < ROWS:
            neighbors.append(grid[r][c])
    return neighbors


def reconstruct_path(came_from, start, end):
    if end.get_pos() not in came_from:
        return  # No path found — just exit safely

    current = end
    while current != start:
        if current.get_pos() not in came_from:
            break
        current = came_from[current.get_pos()]
        if current is None:
            break
        if current != start:
            current.is_path = True


def reset_search_states(grid: List[List[Cell]]):
    for row in grid:
        for cell in row:
            cell.is_visited = False
            cell.is_path = False

# ---------- UI Helpers ----------
def draw_legend(screen):
    font = pygame.font.SysFont("arial", 14)
    lines = [
        "Legend:",
        "Start (S): Green | End (E): Red",
        "Wall (Left Click): Black",
        "Weighted (Right Click, cost=5): Orange",
        "Visited: Blue | Path: Yellow",
        "Run BFS: SPACE | DFS: D | Dijkstra: W",
        "Clear: C | Quit: ESC",
    ]
    x, y = 10, 10
    for i, text in enumerate(lines):
        surf = font.render(text, True, (20,20,20))
        screen.blit(surf, (x, y + i*18))


def main():
    pygame.init()
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    pygame.display.set_caption("Pathfinding Puzzle — BFS + DFS + Dijkstra (Weighted)")
    clock = pygame.time.Clock()

    grid = make_grid(ROWS, CELL_SIZE)
    start_cell = None
    end_cell = None
    set_start_mode = False
    set_end_mode = False

    running = True
    while running:
        clock.tick(FPS)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                break

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_c:
                    clear_grid(grid)
                    start_cell = None
                    end_cell = None
                elif event.key == pygame.K_s:
                    set_start_mode = True; set_end_mode = False
                elif event.key == pygame.K_e:
                    set_end_mode = True; set_start_mode = False
                elif event.key == pygame.K_ESCAPE:
                    running = False; break
                elif event.key == pygame.K_SPACE:
                    if start_cell and end_cell:
                        reset_search_states(grid)
                        bfs(grid, start_cell, end_cell, screen)
                elif event.key == pygame.K_d:
                    if start_cell and end_cell:
                        reset_search_states(grid)
                        dfs(grid, start_cell, end_cell, screen)
                elif event.key == pygame.K_w:
                    if start_cell and end_cell:
                        reset_search_states(grid)
                        dijkstra(grid, start_cell, end_cell, screen)

            # Mouse interactions
            if pygame.mouse.get_pressed()[0]:  # Left click: wall
                pos = pygame.mouse.get_pos()
                row, col = get_clicked_pos(pos, ROWS, CELL_SIZE)
                cell = grid[row][col]
                if set_start_mode:
                    if start_cell: start_cell.is_start = False
                    cell.is_start = True; cell.is_wall = False; cell.is_weighted = False; cell.weight = 1
                    start_cell = cell; set_start_mode = False
                elif set_end_mode:
                    if end_cell: end_cell.is_end = False
                    cell.is_end = True; cell.is_wall = False; cell.is_weighted = False; cell.weight = 1
                    end_cell = cell; set_end_mode = False
                else:
                    if not cell.is_start and not cell.is_end:
                        cell.is_wall = True; cell.is_weighted = False; cell.weight = 1

            elif pygame.mouse.get_pressed()[1]:  # Middle click: erase
                pos = pygame.mouse.get_pos()
                row, col = get_clicked_pos(pos, ROWS, CELL_SIZE)
                cell = grid[row][col]
                if cell.is_start:
                    start_cell = None; cell.is_start = False
                if cell.is_end:
                    end_cell = None; cell.is_end = False
                cell.is_wall = False; cell.is_weighted = False; cell.weight = 1

            elif pygame.mouse.get_pressed()[2]:  # Right click: weighted cell
                pos = pygame.mouse.get_pos()
                row, col = get_clicked_pos(pos, ROWS, CELL_SIZE)
                cell = grid[row][col]
                if not cell.is_start and not cell.is_end and not cell.is_wall:
                    cell.is_weighted = not cell.is_weighted
                    cell.weight = 5 if cell.is_weighted else 1

        draw_grid(screen, grid)
        draw_legend(screen)
        pygame.display.flip()

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()
