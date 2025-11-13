import random
import numpy as np
import matplotlib.pyplot as plt

# 遗传算法参数
POPULATION_SIZE = 50  # 种群大小
GENE_LENGTH = 100  # 个体基因长度
MUTATION_RATE = 0.05  # 变异概率（调整为5%，平衡探索与开发）
CROSSOVER_RATE = 0.4  # 交叉概率
GENERATIONS = 1000  # 迭代代数

from objective_functions import *

# 适应度函数（转换为最大化问题，适应度越高越好）
def fitness(individual, func_name="cec2005_f1"):
    func = globals()[func_name]
    return -func(individual)  # 负号将最小化问题转换为最大化问题

# 初始化种群（实数编码，生成区间 [a, b] 内的随机数）
def initialize_population(func_name="cec2005_f1"):
    func = globals()[func_name]
    a, b = func.search_domain  # 动态获取搜索区间
    return [[random.uniform(a, b) for _ in range(GENE_LENGTH)] for _ in range(POPULATION_SIZE)]  # 每个个体是GENE_LENGTH维向量

# 选择操作（轮盘赌选择）
def selection(population, fitness_values):
    total_fitness = sum(fitness_values)
    probabilities = [f / total_fitness for f in fitness_values]
    selected_indices = np.random.choice(len(population), size=len(population), p=probabilities)
    return [population[i] for i in selected_indices]

# 交叉操作（算术交叉）
def crossover(parent1, parent2):
    if random.random() < CROSSOVER_RATE:
        # 对于实数编码使用算术交叉
        alpha = random.random()
        child1 = [alpha * parent1[i] + (1 - alpha) * parent2[i] for i in range(len(parent1))]
        child2 = [(1 - alpha) * parent1[i] + alpha * parent2[i] for i in range(len(parent1))]
        return child1, child2
    return parent1[:], parent2[:]

# 变异操作（高斯扰动）
def mutate(individual, func_name="cec2005_f1"):
    func = globals()[func_name]
    a, b = func.search_domain
    mutated = individual[:]
    for i in range(len(mutated)):
        if random.random() < MUTATION_RATE:
            # 使用高斯扰动而不是位翻转
            mutated[i] += random.gauss(0, (b-a)*0.01)  # 添加小的高斯扰动
            # 确保值在定义域范围内
            mutated[i] = max(a, min(b, mutated[i]))
    return mutated

# 遗传算法主函数
def genetic_algorithm(func_name="cec2005_f1"):
    population = initialize_population(func_name)
    best_fitness_history = []
    avg_fitness_history = []

    # 收敛条件：连续10代最优适应度变化小于1e-5则终止
    no_improvement_count = 0
    prev_best_fitness = float('inf')  # 修复：对于最小化问题，初始化为正无穷
    for generation in range(GENERATIONS):
        fitness_values = [fitness(ind, func_name) for ind in population]
        best_fitness = max(fitness_values)
        best_individual = population[fitness_values.index(best_fitness)]
        
        # 检查收敛
        if abs(best_fitness - prev_best_fitness) < 1e-5:
            no_improvement_count += 1
            if no_improvement_count >= 10:
                break
        else:
            no_improvement_count = 0
        prev_best_fitness = best_fitness
        avg_fitness = sum(fitness_values) / len(fitness_values)
        print(f"Generation {generation}: Best Fitness = {best_fitness}, Avg Fitness = {avg_fitness}")
        worst_fitness = min(fitness_values)
        worst_individual = population[fitness_values.index(worst_fitness)]
        avg_fitness = sum(fitness_values) / len(fitness_values)
        best_fitness_history.append(best_fitness)
        avg_fitness_history.append(avg_fitness)

        # 选择
        # 锦标赛选择
        tournament_size = 5
        selected_population = []
        for _ in range(len(population)):
            tournament = random.sample(population, tournament_size)
            tournament_fitness = [fitness(ind, func_name) for ind in tournament]
            winner = tournament[tournament_fitness.index(max(tournament_fitness))]
            selected_population.append(winner)

        # 交叉
        elite_size = int(0.1 * len(population))
        sorted_population = sorted(population, key=lambda x: fitness(x, func_name), reverse=True)
        new_population = sorted_population[:elite_size]
        for i in range(0, len(selected_population) - 1, 2):
            parent1, parent2 = selected_population[i], selected_population[i + 1]
            child1, child2 = crossover(parent1, parent2)
            new_population.extend([child1, child2])
        if len(selected_population) % 2 != 0:
            new_population.append(selected_population[-1])

        # 变异
        population = [mutate(ind, func_name) for ind in new_population]

        # 精英保留策略：保留最优个体
        elite_size = int(0.1 * POPULATION_SIZE)
        # 根据适应度排序，保留最优的elite_size个个体
        sorted_indices = np.argsort(fitness_values)[::-1]  # 降序排列
        elite_population = [population[i] for i in sorted_indices[:elite_size]]
        
        # 生成新种群：精英个体 + 新生成的个体
        new_population = elite_population[:]
        while len(new_population) < POPULATION_SIZE:
            # 从剩余个体中选择父代进行交叉
            parent1, parent2 = random.sample(population, 2)
            child1, child2 = crossover(parent1, parent2)
            new_population.extend([child1, child2])
        
        # 确保种群大小正确
        population = new_population[:POPULATION_SIZE]
        
        # 对非精英个体进行变异
        for i in range(elite_size, len(population)):
            if random.random() < MUTATION_RATE:
                population[i] = mutate(population[i], func_name)

    # 返回适应度历史数据
    return best_fitness_history, avg_fitness_history

if __name__ == "__main__":
    genetic_algorithm()