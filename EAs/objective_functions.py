import numpy as np

# CEC2005 测试集函数实现
def cec2005_f1(x):
    """Sphere Function"""
    return np.sum(np.array(x) ** 2)

cec2005_f1.search_domain = [-100, 100]

def cec2005_f2(x):
    """Schwefel's Problem 1.2"""
    return np.sum([np.sum(x[:i+1]) ** 2 for i in range(len(x))])

cec2005_f2.search_domain = [-100, 100]

def cec2005_f3(x):
    """Rotated Hyper-Ellipsoid Function"""
    x = np.array(x)
    return np.sum([np.sum(x[:i+1] ** 2) for i in range(len(x))])

cec2005_f3.search_domain = [-100, 100]

def cec2005_f4(x):
    """Schwefel's Problem 2.21"""
    return np.max(np.abs(x))

cec2005_f4.search_domain = [-100, 100]

def cec2005_f5(x):
    """Rosenbrock's Function"""
    x = np.array(x)  # 确保输入是numpy数组
    if len(x) < 2:
        raise ValueError("Input list must have at least 2 elements for Rosenbrock's Function.")
    # 修复：使用正确的Rosenbrock函数公式，确保运算顺序正确
    return np.sum(100.0 * (x[1:] - x[:-1]**2.0)**2.0 + (1.0 - x[:-1])**2.0)

cec2005_f5.search_domain = [-30, 30]

def cec2005_f6(x):
    """Step Function"""
    x = np.array(x)  # 确保输入是numpy数组
    return np.sum(np.floor(x + 0.5) ** 2)

cec2005_f6.search_domain = [-100, 100]

def cec2005_f7(x):
    """Quartic Function with Noise"""
    x = np.array(x)  # 确保输入是numpy数组
    return np.sum(np.arange(1, len(x)+1) * x ** 4) + np.random.random()

cec2005_f7.search_domain = [-1.28, 1.28]

def cec2005_f8(x):
    """Schwefel's Problem 2.26"""
    return -np.sum(x * np.sin(np.sqrt(np.abs(x))))

cec2005_f8.search_domain = [-500, 500]

def cec2005_f9(x):
    """Rastrigin's Function"""
    x = np.array(x)  # 确保输入是numpy数组
    return 10 * len(x) + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x))

cec2005_f9.search_domain = [-5.12, 5.12]

def cec2005_f10(x):
    """Ackley's Function"""
    x = np.array(x)  # 确保输入是numpy数组
    return -20 * np.exp(-0.2 * np.sqrt(np.mean(x ** 2))) - np.exp(np.mean(np.cos(2 * np.pi * x))) + 20 + np.e

cec2005_f10.search_domain = [-32, 32]

# 函数名称和表达式
FUNCTION_EXPRESSIONS = {
    "cec2005_f1": "f(x) = sum(x_i^2)",
    "cec2005_f2": "f(x) = sum(sum(x_1..x_i)^2)",
    "cec2005_f3": "f(x) = sum(sum(x_1..x_i^2))",
    "cec2005_f4": "f(x) = max(|x_i|)",
    "cec2005_f5": "f(x) = sum(100*(x_i+1 - x_i^2)^2 + (1-x_i)^2)",
    "cec2005_f6": "f(x) = sum(floor(x_i + 0.5)^2)",
    "cec2005_f7": "f(x) = sum(i * x_i^4) + random()",
    "cec2005_f8": "f(x) = -sum(x_i * sin(sqrt(|x_i|)))",
    "cec2005_f9": "f(x) = 10n + sum(x_i^2 - 10*cos(2*pi*x_i))",
    "cec2005_f10": "f(x) = -20*exp(-0.2*sqrt(mean(x_i^2))) - exp(mean(cos(2*pi*x_i))) + 20 + e"
}