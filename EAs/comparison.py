import sys
sys.path.append("d:\\py-works\\EAs")
import matplotlib.pyplot as plt
import numpy as np
from genetic_algorithm import genetic_algorithm
from differential_evolution import differential_evolution
from objective_functions import FUNCTION_EXPRESSIONS, cec2005_f1, cec2005_f2, cec2005_f3, cec2005_f4, cec2005_f5, cec2005_f6, cec2005_f7, cec2005_f8, cec2005_f9, cec2005_f10

def plot_comparison(ga_best_history, de_best_history, ga_avg_history, de_avg_history, func_name):
    """绘制遗传算法和差分进化算法的比较图"""
    plt.figure(figsize=(12, 8))
    
    # 最优适应度比较
    plt.subplot(2, 1, 1)
    plt.plot(range(len(ga_best_history)), ga_best_history, 'b-', label='GA Best Fitness', linewidth=2)
    plt.plot(range(len(de_best_history)), de_best_history, 'r-', label='DE Best Fitness', linewidth=2)
    plt.xlabel('Generation')
    plt.ylabel('Best Fitness')
    plt.title(f'Best Fitness Comparison - {FUNCTION_EXPRESSIONS[func_name]}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 平均适应度比较
    plt.subplot(2, 1, 2)
    plt.plot(range(len(ga_avg_history)), ga_avg_history, 'b--', label='GA Average Fitness', linewidth=2)
    plt.plot(range(len(de_avg_history)), de_avg_history, 'r--', label='DE Average Fitness', linewidth=2)
    plt.xlabel('Generation')
    plt.ylabel('Average Fitness')
    plt.title(f'Average Fitness Comparison - {FUNCTION_EXPRESSIONS[func_name]}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def compare_algorithms(func_name="cec2005_f1"):
    """比较遗传算法和差分进化算法在指定函数上的表现"""
    print(f"\n{'='*80}")
    print(f"算法比较测试 - 函数: {func_name}")
    print(f"函数描述: {FUNCTION_EXPRESSIONS[func_name]}")
    print(f"搜索区间: {globals()[func_name].search_domain}")
    print('='*80)
    
    # 运行遗传算法
    print("\n运行遗传算法...")
    ga_best_history, ga_avg_history = genetic_algorithm(func_name)
    
    # 运行差分进化算法
    print("\n运行差分进化算法...")
    de_best_history, de_avg_history = differential_evolution(func_name)
    
    # 显示结果统计
    print(f"\n{'='*50}")
    print("结果统计:")
    print('='*50)
    print(f"遗传算法:")
    print(f"  迭代次数: {len(ga_best_history)}")
    print(f"  最优适应度: {ga_best_history[-1]:.6f}")
    print(f"  平均适应度: {ga_avg_history[-1]:.6f}")
    print(f"  原始函数最小值: {-ga_best_history[-1]:.6f}")
    
    print(f"\n差分进化算法:")
    print(f"  迭代次数: {len(de_best_history)}")
    print(f"  最优适应度: {de_best_history[-1]:.6f}")
    print(f"  平均适应度: {de_avg_history[-1]:.6f}")
    print(f"  原始函数最小值: {-de_best_history[-1]:.6f}")
    
    # 性能比较
    print(f"\n性能比较:")
    if ga_best_history[-1] > de_best_history[-1]:
        print("  遗传算法表现更好")
        improvement = ((ga_best_history[-1] - de_best_history[-1]) / de_best_history[-1]) * 100
        print(f"  改进幅度: {improvement:.2f}%")
    else:
        print("  差分进化算法表现更好")
        improvement = ((de_best_history[-1] - ga_best_history[-1]) / ga_best_history[-1]) * 100
        print(f"  改进幅度: {improvement:.2f}%")
    
    # 绘制比较图
    plot_comparison(ga_best_history, de_best_history, ga_avg_history, de_avg_history, func_name)

def compare_all_functions():
    """比较所有CEC2005测试函数"""
    functions = [f"cec2005_f{i}" for i in range(1, 11)]
    
    results = []
    
    for func_name in functions:
        print(f"\n{'='*80}")
        print(f"测试函数: {func_name}")
        print('='*80)
        
        # 运行两种算法
        ga_best_history, ga_avg_history = genetic_algorithm(func_name)
        de_best_history, de_avg_history = differential_evolution(func_name)
        
        # 记录结果
        result = {
            'function': func_name,
            'ga_best': ga_best_history[-1],
            'de_best': de_best_history[-1],
            'ga_avg': ga_avg_history[-1],
            'de_avg': de_avg_history[-1],
            'ga_iterations': len(ga_best_history),
            'de_iterations': len(de_best_history)
        }
        results.append(result)
        
        # 显示当前函数结果
        print(f"遗传算法最优适应度: {result['ga_best']:.6f}")
        print(f"差分进化算法最优适应度: {result['de_best']:.6f}")
        
        if result['ga_best'] > result['de_best']:
            print("遗传算法胜出")
        else:
            print("差分进化算法胜出")
    
    # 总体统计
    print(f"\n{'='*80}")
    print("总体统计结果:")
    print('='*80)
    
    ga_wins = sum(1 for r in results if r['ga_best'] > r['de_best'])
    de_wins = sum(1 for r in results if r['de_best'] > r['ga_best'])
    ties = sum(1 for r in results if r['ga_best'] == r['de_best'])
    
    print(f"遗传算法获胜次数: {ga_wins}")
    print(f"差分进化算法获胜次数: {de_wins}")
    print(f"平局次数: {ties}")
    
    # 平均适应度比较
    avg_ga_best = np.mean([r['ga_best'] for r in results])
    avg_de_best = np.mean([r['de_best'] for r in results])
    
    print(f"\n平均最优适应度:")
    print(f"  遗传算法: {avg_ga_best:.6f}")
    print(f"  差分进化算法: {avg_de_best:.6f}")
    
    if avg_ga_best > avg_de_best:
        print("遗传算法在平均表现上更优")
    else:
        print("差分进化算法在平均表现上更优")

if __name__ == "__main__":
    # 测试单个函数
    compare_algorithms("cec2005_f1")
    
    # 或者测试所有函数
    # compare_all_functions()