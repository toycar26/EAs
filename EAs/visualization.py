import sys
sys.path.append("d:\\py-works\\EAs")
import matplotlib.pyplot as plt
from genetic_algorithm import genetic_algorithm
from objective_functions import FUNCTION_EXPRESSIONS

def plot_fitness(best_fitness_history, avg_fitness_history, func_name):
    """绘制适应度曲线"""
    plt.plot(range(len(best_fitness_history)), best_fitness_history, label='Best Fitness')
    plt.plot(range(len(avg_fitness_history)), avg_fitness_history, label='Average Fitness')
    plt.xlabel('Generation')
    plt.ylabel('Fitness')
    plt.title(f'Fitness over Generations ({FUNCTION_EXPRESSIONS[func_name]})')
    plt.legend()
    plt.show()

def run_and_visualize(func_name="cec2005_f1"):
    """运行遗传算法并可视化结果"""
    best_fitness_history, avg_fitness_history = genetic_algorithm(func_name)
    print("Best Fitness History:", best_fitness_history)
    print("Avg Fitness History:", avg_fitness_history)
    plot_fitness(best_fitness_history, avg_fitness_history, func_name)
    print(f"Function: {FUNCTION_EXPRESSIONS[func_name]}")
    print(f"Iterations: {len(best_fitness_history)}")
    print(f"Best Fitness: {best_fitness_history[-1]}")
    print(f"Average Fitness: {avg_fitness_history[-1]}")

def run_all_functions():
    """运行所有CEC2005测试函数"""
    for func_name in FUNCTION_EXPRESSIONS.keys():
        print(f"\nRunning function: {func_name}")
        run_and_visualize(func_name)

if __name__ == "__main__":
    run_all_functions()