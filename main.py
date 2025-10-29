from math import sqrt

import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist, squareform, cdist


class PointSet:#生成和绘制点集
    def __init__(self, mean1, mean2, std_dev, num_points):
        self.points = []
        self.points_1 = []
        self.points_2 = []
        self.mean1 = mean1
        self.mean2 = mean2

        # 生成二维坐标点，遵循特定标准的正态分布，收集到self.points中
        for _ in range(num_points // 2):
            self.points_1.append(np.random.multivariate_normal(mean1, np.diag([std_dev] * 2)))
            self.points_2.append(np.random.multivariate_normal(mean2, np.diag([std_dev] * 2)))
            self.points.append(np.random.multivariate_normal(mean1, np.diag([std_dev] * 2)))
            self.points.append(np.random.multivariate_normal(mean2, np.diag([std_dev] * 2)))

    # 绘制二维散点图
    def plot_points(self, centers=None, optimized_centers=None):
        plt.figure(figsize=(5, 5))#窗口大小
        # 使用散点图展示二维数据点
        plt.scatter([p[0] for p in self.points_1],[p[1] for p in self.points_1] ,color='blue',label='Points_1')
        plt.scatter([p[0] for p in self.points_2], [p[1] for p in self.points_2], color='red', label='Points_2')
        if centers is not None:
            plt.scatter(*centers, color='yellow', label='Initial Centers')
        if optimized_centers is not None:
            plt.scatter(optimized_centers[:, 0], optimized_centers[:, 1], c='green', label='Optimized Centers')
        plt.legend()
        plt.title('OPTIMIZE')
        plt.show()


def fitness_function(centers, points):
    #确保center是二维的
    centers = np.atleast_2d(centers)
    #计算每个点到所有中心的距离
    distances = cdist(points, centers, 'euclidean')
    # 找到每个点最近的中心的索引
    closest_centers = np.argmin(distances, axis=1)
    # 根据最近中心的索引，选取对应的距离，然后求和作为适应度函数的值
    total_distance = np.sum(distances[np.arange(len(points)), closest_centers])

    return total_distance

class Particle:
    def __init__(self, dim, bounds):#修改粒子结构以存储两个中心点
        self.positions = np.random.uniform(bounds[0], bounds[1], (2, dim))
        self.velocities = np.zeros_like(self.positions)
        self.best_positions = self.positions.copy()
        self.best_fitness = float('inf')

    def update(self, w, c1, c2, global_best_pos, bounds):
        r1= np.random.rand(len(self.positions))
        r2= np.random.rand(len(self.positions))
        cognitive = c1 * r1 * (self.best_positions - self.positions)#认知分量
        social = c2 * r2 * (global_best_pos - self.positions)#社会分量
        self.velocities = w * self.velocities + cognitive + social
        self.positions += self.velocities

class PSOOptimizer:
    def __init__(self, func, particles, max_iter, w_start=0.9, c1=2, c2=2,w_end=0.5):
        self.func = func
        self.particles = particles#粒子群列表，每个粒子代表解空间中的一个潜在解
        self.max_iter = max_iter#迭代次数
        self.w_start = w_start#初始惯性权重
        self.w_end = w_end
        self.c1 = c1#个体学习因子
        self.c2 = c2#全局学习因子
        self.bounds = (-4, 4)#搜索空间边界
        self.global_best_positions = particles[0].positions.copy()#初始全局最佳位置
        self.global_best_fitness = float('inf')#初始化最佳适应度 正无穷

    def optimize(self):
        self.fitness_history = []

        for t in range(self.max_iter):
            w = self.w_start + (self.w_end - self.w_start) * (t / self.max_iter)  # 动态调整w
            self.w = w
            for particle in self.particles:
                particle.update(self.w, self.c1, self.c2, self.global_best_positions, self.bounds)
                fitness = self.func(particle.positions, point_set.points)

                if fitness < particle.best_fitness:
                    particle.best_fitness, particle.best_positions = fitness, particle.positions.copy()
                    if fitness < self.global_best_fitness:
                        self.global_best_fitness, self.global_best_positions = fitness, particle.positions.copy()
            self.fitness_history.append(self.global_best_fitness)



# 初始化参数
mean1 = np.array([-2, 2])
mean2 = np.array([2, -2])
std_dev = 1
num_points = 100
particles = [Particle(2, (-4, 4)) for _ in range(50)]  # 每个粒子优化两个中心
max_iter = 1000
# 初始化点集
point_set = PointSet(mean1, mean2, std_dev, num_points)
initial_centers = np.vstack((mean1, mean2))
# PSO优化
optimizer = PSOOptimizer(fitness_function, particles, max_iter)
optimizer.optimize()  # 直接进行一次优化
# 使用单次优化的结果
optimized_centers = optimizer.global_best_positions

# 对比展示
point_set.plot_points(initial_centers, optimized_centers.reshape(-1, 2))  # 调整形状以匹配plot_points的期望输入
print("Optimized Centers:", optimized_centers)
# 绘制适应度变化曲线
plt.figure(figsize=(10, 5))
plt.plot(range(1, max_iter + 1), optimizer.fitness_history, label='Best Fitness over Generations', color='blue')
plt.xlabel('Iterations')
plt.ylabel('Fitness Value')
plt.title('Evolution of Best Fitness during Optimization')
plt.legend()
plt.grid(True)
plt.show()
