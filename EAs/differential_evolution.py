import random
import numpy as np
import matplotlib.pyplot as plt

# 差分进化算法参数
POPULATION_SIZE = 50  # 种群大小
GENE_LENGTH = 100  # 个体基因长度
F = 0.5  # 缩放因子
CR = 0.9  # 交叉概率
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
    return [[random.uniform(a, b) for _ in range(GENE_LENGTH)] for _ in range(POPULATION_SIZE)]

# 变异操作（DE/rand/1/bin策略）
def mutate(population, target_index, F):
    # 随机选择三个不同的个体（不包括目标个体）
    indices = [i for i in range(len(population)) if i != target_index]
    a, b, c = random.sample(indices, 3)
    
    # 变异向量：v = a + F * (b - c)
    a_vec = np.array(population[a])
    b_vec = np.array(population[b])
    c_vec = np.array(population[c])
    
    mutant = a_vec + F * (b_vec - c_vec)
    return mutant.tolist()

# 交叉操作（二项式交叉）
def crossover(target, mutant, CR):
    trial = target[:]  # 复制目标向量
    
    # 确保至少有一个维度来自变异向量
    j_rand = random.randint(0, len(target) - 1)
    
    for j in range(len(target)):
        if random.random() < CR or j == j_rand:
            trial[j] = mutant[j]
    
    return trial

# 边界处理
def bound_handling(individual, func_name="cec2005_f1"):
    func = globals()[func_name]
    a, b = func.search_domain
    
    bounded = []
    for value in individual:
        # 如果超出边界，则重新随机生成
        if value < a or value > b:
            value = random.uniform(a, b)
        bounded.append(value)
    
    return bounded

# 差分进化算法主函数
def differential_evolution(func_name="cec2005_f1"):
    population = initialize_population(func_name)
    best_fitness_history = []
    avg_fitness_history = []
    
    # 收敛条件：连续10代最优适应度变化小于1e-5则终止
    no_improvement_count = 0
    prev_best_fitness = float('inf')  # 对于最小化问题，初始化为正无穷
    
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
        
        best_fitness_history.append(best_fitness)
        avg_fitness_history.append(avg_fitness)
        
        # 新一代种群
        new_population = []
        
        for i in range(len(population)):
            # 变异
            mutant = mutate(population, i, F)
            
            # 交叉
            trial = crossover(population[i], mutant, CR)
            
            # 边界处理
            trial = bound_handling(trial, func_name)
            
            # 选择：贪婪选择策略
            trial_fitness = fitness(trial, func_name)
            target_fitness = fitness(population[i], func_name)
            
            if trial_fitness > target_fitness:
                new_population.append(trial)
            else:
                new_population.append(population[i])
        
        population = new_population
    
    # 返回适应度历史数据
    return best_fitness_history, avg_fitness_history

# 测试函数
def test_differential_evolution():
    """测试差分进化算法在CEC2005函数上的表现"""
    functions = [f"cec2005_f{i}" for i in range(1, 11)]
    
    for func_name in functions:
        print(f"\n{'='*60}")
        print(f"测试函数: {func_name}")
        print(f"函数描述: {FUNCTION_EXPRESSIONS[func_name]}")
        print(f"搜索区间: {globals()[func_name].search_domain}")
        print('='*60)
        
        best_fitness_history, avg_fitness_history = differential_evolution(func_name)
        
        print(f"\n结果统计:")
        print(f"迭代次数: {len(best_fitness_history)}")
        print(f"最优适应度: {best_fitness_history[-1]}")
        print(f"平均适应度: {avg_fitness_history[-1]}")
        print(f"原始函数最小值: {-best_fitness_history[-1]}")

if __name__ == "__main__":
    test_differential_evolution()