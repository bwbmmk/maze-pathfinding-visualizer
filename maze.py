import random
from collections import deque  # 队列
import heapq  # 优先队列，最小堆
import time  # 比较三算法性能
from statistics import mean  # 平均数，最终性能比较

import matplotlib.pyplot as plt  # 数据可视
# 折线图 plt.plot(x, y)
# 柱状图 plt.bar(x,y)
# 散点图 plt.scatter(x,y)
# 直方图 plt.hist(data)
# 图像显示 plt.imshow(data)


def create_maze(rows, cols):
    return [[1] * cols for _ in range(rows)]


def get_neighbors(maze, r, c):  # 获取该位置四方向邻居
    directions = [
        (-2, 0),  # 上
        (2, 0),   # 下
        (0, -2),  # 左
        (0, 2)    # 右
    ]

    neighbors = []
    for direction in directions:
        nr = r+direction[0]
        nc = c+direction[1]
        if 0 < nr < len(maze) - 1 and 0 < nc < len(maze[0]) - 1 and maze[nr][nc] == 1:
            neighbors.append((nr, nc))

    return neighbors


def generate_maze(rows, cols):  # 生成迷宫
    maze = create_maze(rows, cols)

    stack = [(1, 1)]
    maze[1][1] = 0

    while stack:
        r, c = stack[-1]

        neighbors = get_neighbors(maze, r, c)
        if neighbors:
            nr, nc = random.choice(neighbors)
            wall_r = (r + nr) // 2
            wall_c = (c + nc) // 2
            maze[nr][nc] = 0
            maze[wall_r][wall_c] = 0
            stack.append((nr, nc))
        else:
            stack.pop()
    return maze


def add_loops(maze, ratio=0.1):  # 增加迷宫岔路
    walls = []
    row = len(maze)
    cols = len(maze[0])

    for r in range(1, row-1):
        for c in range(1, cols-1):
            if maze[r][c] == 1 and (r + c) % 2 == 1:  # 为墙壁且一奇一偶（非外围，非空间）
                if (maze[r - 1][c] == 0 and maze[r + 1][c] == 0) or (maze[r][c-1] == 0 and maze[r][c+1] == 0):
                    # 左右或者上下均为路
                    walls.append((r, c))

    count = int(len(walls) * ratio)  # 选取一定比例的路作为岔路
    selected = random.sample(walls, count)  # 随机选择

    for r, c in selected:
        maze[r][c] = 0

    return maze


def print_maze(maze, start=None, end=None, path=None, visited=None):  # 绘制迷宫
    path_set = set(path) if path is not None else set()
    visited = visited if visited is not None else set()

    for r, row in enumerate(maze):
        for c, cell in enumerate(row):
            position = (r, c)
            if position == start:
                print('S ', end='')
            elif position == end:
                print('E ', end='')
            elif cell == 1:
                print('██', end='')
            elif position in path_set:
                print('··', end='')
            elif position in visited:
                print('░░', end='')
            else:
                print('  ', end='')
        print()


def get_walkable_neighbors(maze, r, c, visited: set):  # 走迷宫时获取可走邻居
    directions = [
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1)
    ]

    neighbors = []

    for mr, mc in directions:
        nr = r+mr
        nc = c+mc
        neighbor = (nr, nc)
        if 0 < nr < len(maze) - 1 and 0 < nc < len(maze[0]) - 1:
            if maze[nr][nc] == 0 and neighbor not in visited:
                neighbors.append(neighbor)

    return neighbors


def reconstruct_path(parent: dict, end):  # 从父节点记录还原路径（BFS 和 A*）
    path = []
    current = end
    while True:
        path.append(current)
        current = parent[current]
        if current is None:
            path.reverse()
            break
    return path


def heuristic(current, end):  # 曼哈顿距离函数h(A*)
    r, c = current
    nr, nc = end
    h = abs(nr-r)+abs(nc-c)  # abs 取绝对值
    return h


def dfs_search(maze, start, end):  # DFS
    stack = [start]
    visited = {start}

    while stack:
        r, c = stack[-1]

        if (r, c) == end:
            return stack, visited

        neighbors = get_walkable_neighbors(maze, r, c, visited)
        if neighbors:
            visited.add(neighbors[0])
            stack.append(neighbors[0])
        else:
            stack.pop()

    return [], visited


def bfs_search(maze, start, end):  # BFS
    processed = set()
    queue = deque([start])
    visited = {start}
    parent: dict[tuple, tuple | None] = {start: None}

    while queue:
        r, c = queue.popleft()
        processed.add((r, c))
        if (r, c) == end:
            path = reconstruct_path(parent, end)
            return path, processed

        neighbors = get_walkable_neighbors(maze, r, c, visited)
        for neighbor in neighbors:
            visited.add(neighbor)
            parent[neighbor] = (r, c)
            queue.append(neighbor)

    return [], processed


def astar_search(maze, start, end):  # A*
    heap = []
    g_score = {start: 0}
    parent = {start: None}
    visited = set()

    heapq.heappush(heap, (heuristic(start, end), 0, start))  # f,g,current初始

    while heap:

        f, g, current = heapq.heappop(heap)  # 最优的一点
        if current in visited:  # 重复差节点直接跳过
            continue
        visited.add(current)  # visited里存最好的
        if current == end:
            return reconstruct_path(parent, end), visited

        r, c = current
        neighbors = get_walkable_neighbors(maze, r, c, visited)

        for neighbor in neighbors:
            new_g = g+1
            # 字典里无neighbor，则默认值为inf（无穷大）
            if new_g < g_score.get(neighbor, float('inf')):
                g_score[neighbor] = new_g
                parent[neighbor] = current

                new_f = new_g + heuristic(neighbor, end)

                heapq.heappush(heap, (new_f, new_g, neighbor))
    return [], visited


def benchmark(search_func, maze, start, end):  # 计时并统计路径步数和搜索节点数

    t1 = time.perf_counter()
    path, visited = search_func(maze, start, end)
    t2 = time.perf_counter()

    elapsed = (t2 - t1) * 1000  # s->ms
    return {
        "path": path,
        "visited": visited,
        "steps": len(path) - 1 if path else None,
        "nodes": len(visited),
        "time": elapsed
    }


def run_experiment(rows, cols, ratio=0.1, trials=20):  # 自动化实验
    # 生成时每次跨两格，右下角的默认终点要落在奇数行、奇数列。
    if rows < 3 or cols < 3 or rows % 2 == 0 or cols % 2 == 0:
        raise ValueError("实验的行数和列数都应为不小于 3 的奇数")
    if not 0 <= ratio <= 1:
        raise ValueError("拆墙比例应在 0 到 1 之间")
    if trials < 1:
        raise ValueError("实验次数至少为 1")

    algorithms = {  # 算法字典
        "DFS": dfs_search,
        "BFS": bfs_search,
        "A*": astar_search
    }

    results = {
        name: {
            "steps": [],
            "nodes": [],
            "time": []
        } for name in algorithms
    }

    average = {name: {} for name in algorithms}

    for _ in range(trials):
        maze = generate_maze(rows, cols)
        add_loops(maze, ratio)
        start = (1, 1)
        end = (len(maze) - 2, len(maze[0]) - 2)

        for name, func in algorithms.items():
            result = benchmark(func, maze, start, end)

            results[name]["steps"].append(result["steps"])
            results[name]["nodes"].append(result["nodes"])
            results[name]["time"].append(result["time"])

    for name in algorithms:
        for key, data in results[name].items():
            average[name][key] = mean(data)

    print('\n========== 算法性能实验 ==========')
    print(f'迷宫尺寸：{rows}*{cols}')
    print(f'拆墙比例：{ratio}')
    print(f'实验次数:{trials}')
    print(f"{'算法':<8}{'平均步数':<8}{'平均节点数':<8}{'平均耗时(ms)':<8}")
    print('------------------------------------------------')
    for name in average:
        result = average[name]
        print(f"{name:<12}{result['steps']:<12.2f}"
              f"{result['nodes']:<12.2f}{result['time']:<12.4f}")

    return average


def plot_comparison(experiment_results, metric, title, ylabel):  # 图表

    sizes = list(experiment_results.keys())
    x = list(range(len(sizes)))
    width = 0.25

    dfs_values = [experiment_results[size]['DFS'][metric] for size in sizes]
    bfs_values = [experiment_results[size]['BFS'][metric] for size in sizes]
    astar_values = [experiment_results[size]['A*'][metric] for size in sizes]

    dfs_x = [i-width for i in x]
    bfs_x = x
    astar_x = [i+width for i in x]

    plt.figure(figsize=(10, 6))  # 每调用一次 plt.figure()，就会创建一张新的画布

    # 参数为x，height，width，bottom，align等
    plt.bar(dfs_x, dfs_values, width, label="DFS")
    plt.bar(bfs_x, bfs_values, width, label="BFS")
    plt.bar(astar_x, astar_values, width, label="A*")

    plt.xticks(x, sizes)  # 将横坐标上的 0、1、2 替换成对应的迷宫尺寸名称。
    plt.title(title)
    plt.xlabel("Maze Size")
    plt.ylabel(ylabel)

    plt.legend()  # 添加图例

    plt.grid(axis="y", linestyle="--", alpha=0.3)  # 添加横向网格线
    plt.tight_layout()  # 自动调整布局
    plt.savefig(f"{metric}_comparison.png", dpi=300)  # 保存图片


def main():  # 功能展示
    print("=" * 60)
    print("           迷宫自动生成与自动寻路系统")
    print("=" * 60)

    # 一、随机生成迷宫
    rows, cols = 21, 31
    ratio = 0.15

    maze = generate_maze(rows, cols)
    add_loops(maze, ratio)

    start = (1, 1)
    end = (rows - 2, cols - 2)

    print(f"\n迷宫尺寸：{rows} × {cols}")
    print(f"拆墙比例：{ratio:.0%}")
    print(f"起点：{start}")
    print(f"终点：{end}")

    print("\n========== 原始迷宫 ==========\n")
    print_maze(maze, start, end)

    # 二、三种算法寻路演示
    algorithms = {
        "DFS": dfs_search,
        "BFS": bfs_search,
        "A*": astar_search
    }

    comparison = {}

    for name, func in algorithms.items():
        result = benchmark(func, maze, start, end)
        comparison[name] = result

        print(f"\n========== {name} 寻路结果 ==========\n")

        print_maze(
            maze,
            start,
            end,
            result["path"],
            result["visited"]
        )

        print(f"路径步数：{result['steps']}")
        print(f"搜索节点数：{result['nodes']}")
        print(f"运行时间：{result['time']:.4f} ms")

    # 三、单次实验性能对比
    print("\n========== 算法性能对比 ==========\n")

    print(f"{'Algorithm':<12}{'Steps':<12}"
          f"{'Nodes':<12}{'Time(ms)':<12}")
    print("-" * 48)

    for name, result in comparison.items():
        print(
            f"{name:<12}"
            f"{str(result['steps']):<12}"
            f"{result['nodes']:<12}"
            f"{result['time']:<12.4f}"
        )

    # 四、验证最短路径
    bfs_steps = comparison["BFS"]["steps"]
    astar_steps = comparison["A*"]["steps"]

    if bfs_steps is not None and bfs_steps == astar_steps:
        print("\n验证通过：BFS 与 A* 的最短路径长度一致。")
    else:
        print("\n验证异常：请检查寻路算法。")

    # 五、多轮自动化实验
    print("\n========== 多轮自动化实验 ==========")

    experiment_results = {
        "21x31": run_experiment(21, 31, 0.1, 20),
        "51x51": run_experiment(51, 51, 0.1, 20),
        "101x101": run_experiment(101, 101, 0.1, 20)
    }

    # 六、Matplotlib 数据可视化
    plot_comparison(
        experiment_results,
        "steps",
        "Path Length Comparison",
        "Average Steps"
    )

    plot_comparison(
        experiment_results,
        "nodes",
        "Search Nodes Comparison",
        "Average Nodes"
    )

    plot_comparison(
        experiment_results,
        "time",
        "Execution Time Comparison",
        "Average Time (ms)"
    )

    print("\n========== 实验结束 ==========")

    plt.show()


if __name__ == "__main__":
    main()
