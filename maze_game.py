from collections import deque
import heapq
from time import perf_counter

from maze import (
    generate_maze,
    add_loops,
    get_walkable_neighbors,
    reconstruct_path,
    heuristic,
)

#该文件由ai生成，因为本质是一个简单的东西，这个的任务量有点过了，着手去弄其它东西了，就这样了

# -------------------- Search generators --------------------
# yield: report one processed node to the GUI and pause.
# return: deliver the final path via StopIteration.value.
# The original search/benchmark functions in maze.py stay unchanged.


def dfs_steps(maze, start, end):
    stack = [start]
    visited = {start}
    yield start

    while stack:
        current = stack[-1]
        if current == end:
            return stack.copy()

        r, c = current
        neighbors = get_walkable_neighbors(maze, r, c, visited)
        if neighbors:
            neighbor = neighbors[0]
            visited.add(neighbor)
            stack.append(neighbor)
            yield neighbor
        else:
            stack.pop()

    return []


def bfs_steps(maze, start, end):
    queue = deque([start])
    visited = {start}
    parent = {start: None}

    while queue:
        current = queue.popleft()
        yield current

        if current == end:
            return reconstruct_path(parent, end)

        r, c = current
        for neighbor in get_walkable_neighbors(maze, r, c, visited):
            visited.add(neighbor)
            parent[neighbor] = current
            queue.append(neighbor)

    return []


def astar_steps(maze, start, end):
    heap = [(heuristic(start, end), 0, start)]
    g_score = {start: 0}
    parent = {start: None}
    visited = set()

    while heap:
        _, g, current = heapq.heappop(heap)
        if current in visited:
            continue

        visited.add(current)
        yield current

        if current == end:
            return reconstruct_path(parent, end)

        r, c = current
        for neighbor in get_walkable_neighbors(maze, r, c, visited):
            new_g = g + 1
            if new_g < g_score.get(neighbor, float('inf')):
                g_score[neighbor] = new_g
                parent[neighbor] = current
                new_f = new_g + heuristic(neighbor, end)
                heapq.heappush(heap, (new_f, new_g, neighbor))

    return []


ALGORITHMS = {'DFS': dfs_steps, 'BFS': bfs_steps, 'A*': astar_steps}


# -------------------- GUI state --------------------
class MazeGame:
    ROWS, COLS = 21, 31
    LOOP_RATIO = 0.15
    SPEEDS = (10, 30, 60, 120, 240, 480)

    def __init__(self):
        self.algorithm = 'BFS'
        self.speed_index = 2
        self.generator = None
        self.new_maze()

    def clear_search(self):
        if self.generator is not None:
            self.generator.close()
        self.generator = None
        self.explored = set()
        self.path = []
        self.path_set = set()
        self.current = None
        self.status = 'Ready'
        self.compute_ms = 0.0
        self.step_budget = 0.0

    def new_maze(self):
        self.clear_search()
        self.maze = generate_maze(self.ROWS, self.COLS)
        add_loops(self.maze, self.LOOP_RATIO)
        self.start = (1, 1)
        self.end = (self.ROWS - 2, self.COLS - 2)

    def select_algorithm(self, name):
        self.clear_search()
        self.algorithm = name

    def set_endpoint(self, position, is_start):
        r, c = position
        if not (0 < r < self.ROWS - 1 and 0 < c < self.COLS - 1):
            return
        if self.maze[r][c] != 0:
            return
        if position == (self.end if is_start else self.start):
            return
        self.clear_search()
        if is_start:
            self.start = position
        else:
            self.end = position

    def toggle_search(self):
        if self.status == 'Searching':
            self.status = 'Paused'
        elif self.status == 'Paused':
            self.status = 'Searching'
        else:
            self.clear_search()
            self.generator = ALGORITHMS[self.algorithm](
                self.maze, self.start, self.end
            )
            self.status = 'Searching'

    def change_speed(self, delta):
        self.speed_index = max(0, min(len(self.SPEEDS) - 1,
                                     self.speed_index + delta))

    def update(self, dt):
        """Advance search without blocking the event/render loop."""
        if self.status != 'Searching' or self.generator is None:
            return

        # dt is seconds. Carry fractional steps into the next frame.
        self.step_budget += min(dt, 0.1) * self.SPEEDS[self.speed_index]
        steps = int(self.step_budget)
        self.step_budget -= steps

        for _ in range(steps):
            t1 = perf_counter()
            try:
                current = next(self.generator)
            except StopIteration as finished:
                self.compute_ms += (perf_counter() - t1) * 1000
                self.path = finished.value or []
                self.path_set = set(self.path)
                self.generator = None
                self.current = None
                self.status = 'Solved' if self.path else 'No path'
                self.step_budget = 0.0
                break
            else:
                self.compute_ms += (perf_counter() - t1) * 1000
                self.explored.add(current)
                self.current = current


# -------------------- Pygame rendering and input --------------------
def main():
    import pygame

    pygame.init()
    try:
        _run_window(pygame)
    finally:
        pygame.quit()


def _run_window(pg):
    width, height = 1080, 730
    cell = 24
    ox, oy = 28, 104
    px = 800
    screen = pg.display.set_mode((width, height))
    pg.display.set_caption('Maze Lab | DFS / BFS / A*')
    clock = pg.time.Clock()
    game = MazeGame()

    title_font = pg.font.Font(None, 40)
    font = pg.font.Font(None, 25)
    small = pg.font.Font(None, 21)
    bg = (17, 23, 34)
    panel = (29, 39, 54)
    ink = (235, 242, 250)
    muted = (156, 175, 194)
    accent = (55, 110, 168)
    wall = (39, 51, 68)
    road = (220, 229, 236)
    explored = (106, 158, 202)
    current_color = (248, 156, 63)
    path_color = (247, 203, 83)
    start_color = (56, 183, 123)
    end_color = (219, 85, 103)

    def text(value, x, y, color=ink, face=font):
        screen.blit(face.render(str(value), True, color), (x, y))

    def button(rect, label, action, active=False):
        hover = rect.collidepoint(pg.mouse.get_pos())
        fill = accent if active else ((65, 83, 105) if hover else (46, 60, 78))
        pg.draw.rect(screen, fill, rect, border_radius=7)
        label_surface = font.render(label, True, ink)
        screen.blit(label_surface, label_surface.get_rect(center=rect.center))
        buttons.append((rect, action))

    def render():
        screen.fill(bg)
        buttons.clear()
        text('MAZE LAB', 28, 23, ink, title_font)
        text('Randomized DFS maze / interactive search visualizer', 29, 65, muted, small)

        pg.draw.rect(screen, panel, (790, 24, 266, 682), border_radius=12)
        for r, row in enumerate(game.maze):
            for c, value in enumerate(row):
                position = (r, c)
                if position == game.start:
                    color = start_color
                elif position == game.end:
                    color = end_color
                elif value == 1:
                    color = wall
                elif position in game.path_set:
                    color = path_color
                elif position == game.current:
                    color = current_color
                elif position in game.explored:
                    color = explored
                else:
                    color = road
                rect = pg.Rect(ox + c * cell, oy + r * cell, cell, cell)
                pg.draw.rect(screen, color, rect)
                if position in (game.start, game.end):
                    label = 'S' if position == game.start else 'E'
                    surface = small.render(label, True, bg)
                    screen.blit(surface, surface.get_rect(center=rect.center))

        text('ALGORITHM', px + 7, 45, muted, small)
        for i, name in enumerate(ALGORITHMS):
            button(pg.Rect(px + 7 + i * 79, 73, 74, 36), name,
                   lambda n=name: game.select_algorithm(n), game.algorithm == name)

        action_label = {'Searching': 'Pause', 'Paused': 'Resume'}.get(game.status, 'Start search')
        button(pg.Rect(px + 7, 130, 232, 42), action_label, game.toggle_search, True)
        button(pg.Rect(px + 7, 181, 232, 38), 'Clear search', game.clear_search)
        button(pg.Rect(px + 7, 227, 232, 38), 'New maze', game.new_maze)

        text('SPEED', px + 7, 288, muted, small)
        button(pg.Rect(px + 7, 313, 44, 36), '-', lambda: game.change_speed(-1))
        button(pg.Rect(px + 195, 313, 44, 36), '+', lambda: game.change_speed(1))
        rate = f'{game.SPEEDS[game.speed_index]} nodes/s'
        rate_surface = small.render(rate, True, ink)
        screen.blit(rate_surface, rate_surface.get_rect(center=(px + 123, 331)))

        pg.draw.line(screen, (65, 79, 97), (px + 7, 370), (px + 239, 370))
        text('SEARCH RESULTS', px + 7, 389, muted, small)
        text(f'Status: {game.status}', px + 7, 419)
        text(f'Visited: {len(game.explored)}', px + 7, 450)
        steps = str(len(game.path) - 1) if game.path else '--'
        text(f'Path steps: {steps}', px + 7, 481)
        text(f'Compute: {game.compute_ms:.3f} ms', px + 7, 512, ink, small)
        text('Animation delay excluded', px + 7, 538, muted, small)
        pg.draw.line(screen, (65, 79, 97), (px + 7, 567), (px + 239, 567))
        text('KEYBOARD', px + 7, 585, muted, small)
        text('1 / 2 / 3   Select algorithm', px + 7, 611, ink, small)
        text('Space       Start / pause', px + 7, 636, ink, small)
        text('R: New     C: Clear', px + 7, 661, ink, small)

        legend = [(start_color, 'Start'), (end_color, 'End'), (wall, 'Wall'),
                  (road, 'Road'), (explored, 'Visited'), (current_color, 'Current'),
                  (path_color, 'Path')]
        for i, (color, label) in enumerate(legend):
            x = ox + i * 106
            pg.draw.rect(screen, color, (x, 633, 17, 17), border_radius=3)
            text(label, x + 23, 633, muted, small)
        text('Left-click a road: set start     |     Right-click a road: set end',
             ox, 678, muted, small)
        pg.display.flip()

    buttons = []
    running = True
    render()
    while running:
        dt = clock.tick(60) / 1000.0
        for event in pg.event.get():
            if event.type == pg.QUIT:
                running = False
                break
            if event.type == pg.KEYDOWN:
                if event.key == pg.K_ESCAPE:
                    running = False
                    break
                elif event.key == pg.K_SPACE:
                    game.toggle_search()
                elif event.key in (pg.K_1, pg.K_2, pg.K_3):
                    game.select_algorithm({pg.K_1: 'DFS', pg.K_2: 'BFS', pg.K_3: 'A*'}[event.key])
                elif event.key == pg.K_r:
                    game.new_maze()
                elif event.key == pg.K_c:
                    game.clear_search()
                elif event.key in (pg.K_UP, pg.K_RIGHT):
                    game.change_speed(1)
                elif event.key in (pg.K_DOWN, pg.K_LEFT):
                    game.change_speed(-1)
            elif event.type == pg.MOUSEBUTTONDOWN and event.button in (1, 3):
                x, y = event.pos
                if event.button == 1:
                    clicked = False
                    for rect, action in buttons:
                        if rect.collidepoint(event.pos):
                            action()
                            clicked = True
                            break
                    if clicked:
                        continue
                if ox <= x < ox + game.COLS * cell and oy <= y < oy + game.ROWS * cell:
                    game.set_endpoint(((y - oy) // cell, (x - ox) // cell), event.button == 1)
        if not running:
            break
        game.update(dt)
        render()
    game.clear_search()


if __name__ == '__main__':
    main()
