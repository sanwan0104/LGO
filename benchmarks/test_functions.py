import numpy as np
from typing import Callable, Dict, Tuple


class TestFunctions:
    """
    23组标准测试函数集 (F1-F23)
    
    基于CEC 2005和经典优化测试函数
    """

    @staticmethod
    def F1(x: np.ndarray) -> float:
        """
        F1: Sphere函数
        
        数学表达式: f(x) = sum(x_i^2)
        全局最小值: f(0,...,0) = 0
        标准维度: 30
        搜索范围: [-100, 100]
        """
        return np.sum(x ** 2)

    @staticmethod
    def F2(x: np.ndarray) -> float:
        """
        F2: Schwefel 2.22函数
        
        数学表达式: f(x) = sum(|x_i|) + prod(|x_i|)
        全局最小值: f(0,...,0) = 0
        标准维度: 30
        搜索范围: [-10, 10]
        """
        return np.sum(np.abs(x)) + np.prod(np.abs(x))

    @staticmethod
    def F3(x: np.ndarray) -> float:
        """
        F3: Schwefel 1.2函数
        
        数学表达式: f(x) = sum((sum(x_j, j=1 to i))^2, i=1 to n)
        全局最小值: f(0,...,0) = 0
        标准维度: 30
        搜索范围: [-100, 100]
        """
        dim = len(x)
        result = 0.0
        for i in range(dim):
            result += np.sum(x[:i+1]) ** 2
        return result

    @staticmethod
    def F4(x: np.ndarray) -> float:
        """
        F4: Schwefel 2.21函数
        
        数学表达式: f(x) = max(|x_i|)
        全局最小值: f(0,...,0) = 0
        标准维度: 30
        搜索范围: [-100, 100]
        """
        return np.max(np.abs(x))

    @staticmethod
    def F5(x: np.ndarray) -> float:
        """
        F5: Rosenbrock函数
        
        数学表达式: f(x) = sum(100*(x_{i+1} - x_i^2)^2 + (x_i - 1)^2)
        全局最小值: f(1,...,1) = 0
        标准维度: 30
        搜索范围: [-30, 30]
        """
        return np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2)

    @staticmethod
    def F6(x: np.ndarray) -> float:
        """
        F6: Step函数
        
        数学表达式: f(x) = sum((|x_i + 0.5|)^2)
        全局最小值: f(-0.5,...,-0.5) = 0
        标准维度: 30
        搜索范围: [-100, 100]
        """
        return np.sum((np.abs(x + 0.5)) ** 2)

    @staticmethod
    def F7(x: np.ndarray) -> float:
        """
        F7: Quartic函数（带噪声）
        
        数学表达式: f(x) = sum(i * x_i^4) + random(0,1)
        全局最小值: f(0,...,0) ≈ 0
        标准维度: 30
        搜索范围: [-1.28, 1.28]
        """
        dim = len(x)
        return np.sum(np.arange(1, dim + 1) * (x ** 4)) + np.random.rand()

    @staticmethod
    def F8(x: np.ndarray) -> float:
        """
        F8: Schwefel函数
        
        数学表达式: f(x) = sum(-x_i * sin(sqrt(|x_i|)))
        全局最小值: f(420.9687,...,420.9687) ≈ 0
        标准维度: 30
        搜索范围: [-500, 500]
        """
        dim = len(x)
        return 418.9829 * dim - np.sum(x * np.sin(np.sqrt(np.abs(x))))

    @staticmethod
    def F9(x: np.ndarray) -> float:
        """
        F9: Rastrigin函数
        
        数学表达式: f(x) = sum(x_i^2 - 10*cos(2*pi*x_i) + 10)
        全局最小值: f(0,...,0) = 0
        标准维度: 30
        搜索范围: [-5.12, 5.12]
        """
        A = 10
        dim = len(x)
        return A * dim + np.sum(x ** 2 - A * np.cos(2 * np.pi * x))

    @staticmethod
    def F10(x: np.ndarray) -> float:
        """
        F10: Ackley函数
        
        数学表达式: f(x) = -20*exp(-0.2*sqrt(sum(x_i^2)/n)) - exp(sum(cos(2*pi*x_i))/n) + 20 + e
        全局最小值: f(0,...,0) = 0
        标准维度: 30
        搜索范围: [-32, 32]
        """
        dim = len(x)
        sum1 = np.sum(x ** 2)
        sum2 = np.sum(np.cos(2 * np.pi * x))
        term1 = -20 * np.exp(-0.2 * np.sqrt(sum1 / dim))
        term2 = -np.exp(sum2 / dim)
        return term1 + term2 + 20 + np.e

    @staticmethod
    def F11(x: np.ndarray) -> float:
        """
        F11: Griewank函数
        
        数学表达式: f(x) = sum(x_i^2)/4000 - prod(cos(x_i/sqrt(i))) + 1
        全局最小值: f(0,...,0) = 0
        标准维度: 30
        搜索范围: [-600, 600]
        """
        dim = len(x)
        sum_term = np.sum(x ** 2) / 4000
        prod_term = np.prod(np.cos(x / np.sqrt(np.arange(1, dim + 1))))
        return sum_term - prod_term + 1

    @staticmethod
    def _ufun(x: np.ndarray, a: float, k: float, m: float) -> np.ndarray:
        """
        辅助函数：用于Penalized函数
        
        参数:
            a: 参数
            k: 参数
            m: 参数
        """
        return k * ((x - a) ** m) * (x > a) + k * ((-x - a) ** m) * (x < (-a))

    @staticmethod
    def F12(x: np.ndarray) -> float:
        """
        F12: Penalized函数1
        
        数学表达式: 复杂的惩罚函数
        全局最小值: f(1,...,1) = 0
        标准维度: 30
        搜索范围: [-50, 50]
        """
        dim = len(x)
        y = 1 + (x + 1) / 4
        term1 = np.sin(np.pi * y[0]) ** 2
        term2 = np.sum((y[:-1] - 1) ** 2 * (1 + 10 * np.sin(np.pi * y[1:]) ** 2))
        term3 = (y[-1] - 1) ** 2
        result = (np.pi / dim) * (10 * term1 + term2 + term3)
        result += np.sum(TestFunctions._ufun(x, 10, 100, 4))
        return result

    @staticmethod
    def F13(x: np.ndarray) -> float:
        """
        F13: Penalized函数2
        
        数学表达式: 复杂的惩罚函数
        全局最小值: f(1,...,1) = 0
        标准维度: 30
        搜索范围: [-50, 50]
        """
        dim = len(x)
        term1 = 0.1 * (np.sin(3 * np.pi * x[0]) ** 2)
        term2 = np.sum((x[:-1] - 1) ** 2 * (1 + np.sin(3 * np.pi * x[1:]) ** 2))
        term3 = 0.1 * (x[-1] - 1) ** 2 * (1 + np.sin(2 * np.pi * x[-1]) ** 2)
        result = term1 + term2 + term3
        result += np.sum(TestFunctions._ufun(x, 5, 100, 4))
        return result

    @staticmethod
    def F14(x: np.ndarray) -> float:
        """
        F14: Shekel's Foxholes函数
        
        数学表达式: f(x) = (1/500 + sum(1/(j + sum((x - a_{ij})^6)))^(-1)
        全局最小值: f(-32,...,-32) ≈ 0.998
        标准维度: 2
        搜索范围: [-65.536, 65.536]
        """
        aS = np.array([
            [-32, -16, 0, 16, 32, -32, -16, 0, 16, 32, -32, -16, 0, 16, 32, -32, -16, 0, 16, 32, -32, -16, 0, 16, 32],
            [-32, -32, -32, -32, -32, -16, -16, -16, -16, -16, 0, 0, 0, 0, 0, 16, 16, 16, 16, 16, 32, 32, 32, 32, 32]
        ])
        
        bS = np.zeros(25)
        for j in range(25):
            bS[j] = np.sum((x - aS[:, j]) ** 6)
        
        return (1.0 / 500 + np.sum(1.0 / (np.arange(1, 26) + bS))) ** (-1)

    @staticmethod
    def F15(x: np.ndarray) -> float:
        """
        F15: Kowalik函数
        
        数学表达式: f(x) = sum((a_k - (x_1*(b_k^2 + x_2*b_k))/(b_k^2 + x_3*b_k + x_4))^2)
        全局最小值: f(0.1928, 0.1908, 0.1231, 0.1358) ≈ 0.000307
        标准维度: 4
        搜索范围: [-5, 5]
        """
        aK = np.array([0.1957, 0.1947, 0.1735, 0.16, 0.0844, 0.0627, 0.0456, 0.0342, 0.0323, 0.0235, 0.0246])
        bK = np.array([0.25, 0.5, 1, 2, 4, 6, 8, 10, 12, 14, 16])
        bK = 1.0 / bK
        
        term = (aK - (x[0] * (bK ** 2 + x[1] * bK)) / (bK ** 2 + x[2] * bK + x[3])) ** 2
        return np.sum(term)

    @staticmethod
    def F16(x: np.ndarray) -> float:
        """
        F16: Six-Hump Camel-Back函数
        
        数学表达式: f(x) = 4*x_1^2 - 2.1*x_1^4 + x_1^6/3 + x_1*x_2 - 4*x_2^2 + 4*x_2^4
        全局最小值: f(±0.0898, ∓0.7126) ≈ -1.0316
        标准维度: 2
        搜索范围: [-5, 5]
        """
        return (4 * x[0] ** 2 - 2.1 * x[0] ** 4 + x[0] ** 6 / 3 + 
                x[0] * x[1] - 4 * x[1] ** 2 + 4 * x[1] ** 4)

    @staticmethod
    def F17(x: np.ndarray) -> float:
        """
        F17: Branin函数
        
        数学表达式: f(x) = (x_2 - (5.1/(4*pi^2))*x_1^2 + (5/pi)*x_1 - 6)^2 + 10*(1 - 1/(8*pi))*cos(x_1) + 10
        全局最小值: f(-pi, 12.275) = f(pi, 2.275) = f(9.42478, 2.475) ≈ 0.3979
        标准维度: 2
        搜索范围: [-5, 10] for x_1, [0, 15] for x_2
        """
        return ((x[1] - (5.1 / (4 * np.pi ** 2)) * x[0] ** 2 + (5 / np.pi) * x[0] - 6) ** 2 + 
                10 * (1 - 1 / (8 * np.pi)) * np.cos(x[0]) + 10)

    @staticmethod
    def F18(x: np.ndarray) -> float:
        """
        F18: Goldstein-Price函数
        
        数学表达式: 复杂的多项式函数
        全局最小值: f(0, -1) = 3
        标准维度: 2
        搜索范围: [-2, 2]
        """
        term1 = 1 + (x[0] + x[1] + 1) ** 2 * (19 - 14 * x[0] + 3 * x[0] ** 2 - 14 * x[1] + 6 * x[0] * x[1] + 3 * x[1] ** 2)
        term2 = 30 + (2 * x[0] - 3 * x[1]) ** 2 * (18 - 32 * x[0] + 12 * x[0] ** 2 + 48 * x[1] - 36 * x[0] * x[1] + 27 * x[1] ** 2)
        return term1 * term2

    @staticmethod
    def F19(x: np.ndarray) -> float:
        """
        F19: Hartman函数3
        
        数学表达式: f(x) = -sum(alpha_i * exp(-sum(a_{ij}*(x_j - p_{ij})^2)))
        全局最小值: f(0.114, 0.556, 0.852) ≈ -3.86
        标准维度: 3
        搜索范围: [0, 1]
        """
        aH = np.array([
            [3, 10, 30],
            [0.1, 10, 35],
            [3, 10, 30],
            [0.1, 10, 35]
        ])
        cH = np.array([1, 1.2, 3, 3.2])
        pH = np.array([
            [0.3689, 0.117, 0.2673],
            [0.4699, 0.4387, 0.747],
            [0.1091, 0.8732, 0.5547],
            [0.03815, 0.5743, 0.8828]
        ])
        
        result = 0.0
        for i in range(4):
            result -= cH[i] * np.exp(-np.sum(aH[i, :] * (x - pH[i, :]) ** 2))
        
        return result

    @staticmethod
    def F20(x: np.ndarray) -> float:
        """
        F20: Hartman函数6
        
        数学表达式: f(x) = -sum(alpha_i * exp(-sum(a_{ij}*(x_j - p_{ij})^2)))
        全局最小值: f(0.201, 0.150, 0.477, 0.275, 0.311, 0.657) ≈ -3.32
        标准维度: 6
        搜索范围: [0, 1]
        """
        aH = np.array([
            [10, 3, 17, 3.5, 1.7, 8],
            [0.05, 10, 17, 0.1, 8, 14],
            [3, 3.5, 1.7, 10, 17, 8],
            [17, 8, 0.05, 10, 0.1, 14]
        ])
        cH = np.array([1, 1.2, 3, 3.2])
        pH = np.array([
            [0.1312, 0.1696, 0.5569, 0.0124, 0.8283, 0.5886],
            [0.2329, 0.4135, 0.8307, 0.3736, 0.1004, 0.9991],
            [0.2348, 0.1415, 0.3522, 0.2883, 0.3047, 0.6650],
            [0.4047, 0.8828, 0.8732, 0.5743, 0.1091, 0.0381]
        ])
        
        result = 0.0
        for i in range(4):
            result -= cH[i] * np.exp(-np.sum(aH[i, :] * (x - pH[i, :]) ** 2))
        
        return result

    @staticmethod
    def F21(x: np.ndarray) -> float:
        """
        F21: Shekel函数 (5个极值点)
        
        数学表达式: f(x) = -sum(1/((x - a_i)^T(x - a_i) + c_i))
        全局最小值: 取决于具体参数
        标准维度: 4
        搜索范围: [0, 10]
        """
        aSH = np.array([
            [4, 4, 4, 4],
            [1, 1, 1, 1],
            [8, 8, 8, 8],
            [6, 6, 6, 6],
            [3, 7, 3, 7],
            [2, 9, 2, 9],
            [5, 5, 3, 3],
            [8, 1, 8, 1],
            [6, 2, 6, 2],
            [7, 3.6, 7, 3.6]
        ])
        cSH = np.array([0.1, 0.2, 0.2, 0.4, 0.4, 0.6, 0.3, 0.7, 0.5, 0.5])
        
        result = 0.0
        for i in range(5):
            result -= 1.0 / (np.sum((x - aSH[i, :]) ** 2) + cSH[i])
        
        return result

    @staticmethod
    def F22(x: np.ndarray) -> float:
        """
        F22: Shekel函数 (7个极值点)
        
        数学表达式: f(x) = -sum(1/((x - a_i)^T(x - a_i) + c_i))
        全局最小值: 取决于具体参数
        标准维度: 4
        搜索范围: [0, 10]
        """
        aSH = np.array([
            [4, 4, 4, 4],
            [1, 1, 1, 1],
            [8, 8, 8, 8],
            [6, 6, 6, 6],
            [3, 7, 3, 7],
            [2, 9, 2, 9],
            [5, 5, 3, 3],
            [8, 1, 8, 1],
            [6, 2, 6, 2],
            [7, 3.6, 7, 3.6]
        ])
        cSH = np.array([0.1, 0.2, 0.2, 0.4, 0.4, 0.6, 0.3, 0.7, 0.5, 0.5])
        
        result = 0.0
        for i in range(7):
            result -= 1.0 / (np.sum((x - aSH[i, :]) ** 2) + cSH[i])
        
        return result

    @staticmethod
    def F23(x: np.ndarray) -> float:
        """
        F23: Shekel函数 (10个极值点)
        
        数学表达式: f(x) = -sum(1/((x - a_i)^T(x - a_i) + c_i))
        全局最小值: 取决于具体参数
        标准维度: 4
        搜索范围: [0, 10]
        """
        aSH = np.array([
            [4, 4, 4, 4],
            [1, 1, 1, 1],
            [8, 8, 8, 8],
            [6, 6, 6, 6],
            [3, 7, 3, 7],
            [2, 9, 2, 9],
            [5, 5, 3, 3],
            [8, 1, 8, 1],
            [6, 2, 6, 2],
            [7, 3.6, 7, 3.6]
        ])
        cSH = np.array([0.1, 0.2, 0.2, 0.4, 0.4, 0.6, 0.3, 0.7, 0.5, 0.5])
        
        result = 0.0
        for i in range(10):
            result -= 1.0 / (np.sum((x - aSH[i, :]) ** 2) + cSH[i])
        
        return result

    @staticmethod
    def get_function_info(func_name: str) -> Dict:
        """
        获取测试函数的信息
        
        参数:
            func_name: 函数名称 (F1-F23)
            
        返回:
            函数字典信息，包含函数对象、边界、全局最小值、标准维度等
        """
        functions = {
            'F1': {
                'function': TestFunctions.F1,
                'bounds': np.array([[-100, 100]]),
                'global_min': 0.0,
                'global_min_x': lambda d: np.zeros(d),
                'standard_dim': 30,
                'description': 'Sphere函数 - 简单单峰函数'
            },
            'F2': {
                'function': TestFunctions.F2,
                'bounds': np.array([[-10, 10]]),
                'global_min': 0.0,
                'global_min_x': lambda d: np.zeros(d),
                'standard_dim': 30,
                'description': 'Schwefel 2.22函数'
            },
            'F3': {
                'function': TestFunctions.F3,
                'bounds': np.array([[-100, 100]]),
                'global_min': 0.0,
                'global_min_x': lambda d: np.zeros(d),
                'standard_dim': 30,
                'description': 'Schwefel 1.2函数'
            },
            'F4': {
                'function': TestFunctions.F4,
                'bounds': np.array([[-100, 100]]),
                'global_min': 0.0,
                'global_min_x': lambda d: np.zeros(d),
                'standard_dim': 30,
                'description': 'Schwefel 2.21函数'
            },
            'F5': {
                'function': TestFunctions.F5,
                'bounds': np.array([[-30, 30]]),
                'global_min': 0.0,
                'global_min_x': lambda d: np.ones(d),
                'standard_dim': 30,
                'description': 'Rosenbrock函数 - 山谷形函数'
            },
            'F6': {
                'function': TestFunctions.F6,
                'bounds': np.array([[-100, 100]]),
                'global_min': 0.0,
                'global_min_x': lambda d: np.full(d, -0.5),
                'standard_dim': 30,
                'description': 'Step函数'
            },
            'F7': {
                'function': TestFunctions.F7,
                'bounds': np.array([[-1.28, 1.28]]),
                'global_min': 0.0,
                'global_min_x': lambda d: np.zeros(d),
                'standard_dim': 30,
                'description': 'Quartic函数（带噪声）'
            },
            'F8': {
                'function': TestFunctions.F8,
                'bounds': np.array([[-500, 500]]),
                'global_min': 0.0,
                'global_min_x': lambda d: np.full(d, 420.9687),
                'standard_dim': 30,
                'description': 'Schwefel函数'
            },
            'F9': {
                'function': TestFunctions.F9,
                'bounds': np.array([[-5.12, 5.12]]),
                'global_min': 0.0,
                'global_min_x': lambda d: np.zeros(d),
                'standard_dim': 30,
                'description': 'Rastrigin函数 - 多峰函数'
            },
            'F10': {
                'function': TestFunctions.F10,
                'bounds': np.array([[-32, 32]]),
                'global_min': 0.0,
                'global_min_x': lambda d: np.zeros(d),
                'standard_dim': 30,
                'description': 'Ackley函数'
            },
            'F11': {
                'function': TestFunctions.F11,
                'bounds': np.array([[-600, 600]]),
                'global_min': 0.0,
                'global_min_x': lambda d: np.zeros(d),
                'standard_dim': 30,
                'description': 'Griewank函数'
            },
            'F12': {
                'function': TestFunctions.F12,
                'bounds': np.array([[-50, 50]]),
                'global_min': 0.0,
                'global_min_x': lambda d: np.ones(d),
                'standard_dim': 30,
                'description': 'Penalized函数1'
            },
            'F13': {
                'function': TestFunctions.F13,
                'bounds': np.array([[-50, 50]]),
                'global_min': 0.0,
                'global_min_x': lambda d: np.ones(d),
                'standard_dim': 30,
                'description': 'Penalized函数2'
            },
            'F14': {
                'function': TestFunctions.F14,
                'bounds': np.array([[-65.536, 65.536]]),
                'global_min': 0.998,
                'global_min_x': lambda d: np.full(d, -32),
                'standard_dim': 2,
                'description': "Shekel's Foxholes函数"
            },
            'F15': {
                'function': TestFunctions.F15,
                'bounds': np.array([[-5, 5]]),
                'global_min': 0.000307,
                'global_min_x': lambda d: np.array([0.1928, 0.1908, 0.1231, 0.1358]),
                'standard_dim': 4,
                'description': 'Kowalik函数'
            },
            'F16': {
                'function': TestFunctions.F16,
                'bounds': np.array([[-5, 5]]),
                'global_min': -1.0316,
                'global_min_x': lambda d: np.array([0.0898, -0.7126]),
                'standard_dim': 2,
                'description': 'Six-Hump Camel-Back函数'
            },
            'F17': {
                'function': TestFunctions.F17,
                'bounds': np.array([[-5, 10], [0, 15]]),
                'global_min': 0.3979,
                'global_min_x': lambda d: np.array([-np.pi, 12.275]),
                'standard_dim': 2,
                'description': 'Branin函数'
            },
            'F18': {
                'function': TestFunctions.F18,
                'bounds': np.array([[-2, 2]]),
                'global_min': 3.0,
                'global_min_x': lambda d: np.array([0, -1]),
                'standard_dim': 2,
                'description': 'Goldstein-Price函数'
            },
            'F19': {
                'function': TestFunctions.F19,
                'bounds': np.array([[0, 1]]),
                'global_min': -3.86,
                'global_min_x': lambda d: np.array([0.114, 0.556, 0.852]),
                'standard_dim': 3,
                'description': 'Hartman函数3'
            },
            'F20': {
                'function': TestFunctions.F20,
                'bounds': np.array([[0, 1]]),
                'global_min': -3.32,
                'global_min_x': lambda d: np.array([0.201, 0.150, 0.477, 0.275, 0.311, 0.657]),
                'standard_dim': 6,
                'description': 'Hartman函数6'
            },
            'F21': {
                'function': TestFunctions.F21,
                'bounds': np.array([[0, 10]]),
                'global_min': -10.1532,
                'global_min_x': lambda d: np.array([4, 4, 4, 4]),
                'standard_dim': 4,
                'description': 'Shekel函数 (5个极值点)'
            },
            'F22': {
                'function': TestFunctions.F22,
                'bounds': np.array([[0, 10]]),
                'global_min': -10.4029,
                'global_min_x': lambda d: np.array([4, 4, 4, 4]),
                'standard_dim': 4,
                'description': 'Shekel函数 (7个极值点)'
            },
            'F23': {
                'function': TestFunctions.F23,
                'bounds': np.array([[0, 10]]),
                'global_min': -10.5364,
                'global_min_x': lambda d: np.array([4, 4, 4, 4]),
                'standard_dim': 4,
                'description': 'Shekel函数 (10个极值点)'
            }
        }
        return functions.get(func_name, {})

    @staticmethod
    def get_all_functions() -> Dict[str, Callable]:
        """
        获取所有测试函数
        
        返回:
            函数字典
        """
        return {
            'F1': TestFunctions.F1,
            'F2': TestFunctions.F2,
            'F3': TestFunctions.F3,
            'F4': TestFunctions.F4,
            'F5': TestFunctions.F5,
            'F6': TestFunctions.F6,
            'F7': TestFunctions.F7,
            'F8': TestFunctions.F8,
            'F9': TestFunctions.F9,
            'F10': TestFunctions.F10,
            'F11': TestFunctions.F11,
            'F12': TestFunctions.F12,
            'F13': TestFunctions.F13,
            'F14': TestFunctions.F14,
            'F15': TestFunctions.F15,
            'F16': TestFunctions.F16,
            'F17': TestFunctions.F17,
            'F18': TestFunctions.F18,
            'F19': TestFunctions.F19,
            'F20': TestFunctions.F20,
            'F21': TestFunctions.F21,
            'F22': TestFunctions.F22,
            'F23': TestFunctions.F23
        }

    @staticmethod
    def create_bounds(dimension: int, base_bounds: np.ndarray) -> np.ndarray:
        """
        根据基础边界创建指定维度的边界
        
        参数:
            dimension: 维度
            base_bounds: 基础边界，形状为(1, 2)或(dimension, 2)
            
        返回:
            边界矩阵，形状为(dimension, 2)
        """
        if base_bounds.shape[0] == 1:
            return np.tile(base_bounds, (dimension, 1))
        elif base_bounds.shape[0] == dimension:
            return base_bounds
        else:
            raise ValueError(f"边界形状不匹配: base_bounds.shape={base_bounds.shape}, dimension={dimension}")
