import numpy as np
from typing import Callable, Tuple, Optional, Dict, Any
import time


class SimulatedAnnealing:
    """
    模拟退火算法 (Simulated Annealing, SA)
    
    经典的随机优化算法，用于对比实验。
    """
    
    def __init__(
        self,
        dimension: int,
        objective_func: Callable[[np.ndarray], float],
        bounds: Optional[np.ndarray] = None,
        initial_temperature: float = 100.0,
        cooling_rate: float = 0.99,
        max_iterations: int = 100,
        step_size: float = 0.1,
        verbose: bool = True,
        seed: Optional[int] = None
    ):
        """
        初始化模拟退火算法
        
        参数:
            dimension: 优化空间维度
            objective_func: 目标函数（最小化）
            bounds: 变量边界
            initial_temperature: 初始温度
            cooling_rate: 降温速率
            max_iterations: 最大迭代次数
            step_size: 邻域搜索步长
            verbose: 是否打印进度
            seed: 随机种子
        """
        if seed is not None:
            np.random.seed(seed)
        
        self.d = dimension
        self.objective_func = objective_func
        self.bounds = bounds if bounds is not None else np.array([[-10, 10]] * dimension)
        self.T = initial_temperature
        self.cooling_rate = cooling_rate
        self.max_iter = max_iterations
        self.step_size = step_size
        self.verbose = verbose
        self.seed = seed
        
        self.current_x = None
        self.current_val = None
        self.best_x = None
        self.best_val = float('inf')
        self.history = []
    
    def _initialize(self):
        """初始化"""
        self.current_x = np.random.uniform(
            self.bounds[:, 0],
            self.bounds[:, 1],
            self.d
        )
        self.current_val = self.objective_func(self.current_x)
        self.best_x = self.current_x.copy()
        self.best_val = self.current_val
    
    def _get_neighbor(self, x: np.ndarray) -> np.ndarray:
        """获取邻域解"""
        neighbor = x + np.random.randn(self.d) * self.step_size
        return np.clip(neighbor, self.bounds[:, 0], self.bounds[:, 1])
    
    def _acceptance_probability(self, delta: float, T: float) -> float:
        """计算接受概率"""
        if delta < 0:
            return 1.0
        return np.exp(-delta / T)
    
    def optimize(self) -> Tuple[np.ndarray, float, Dict[str, Any]]:
        """执行优化"""
        if self.verbose:
            print("=" * 60)
            print("模拟退火算法 (SA)")
            print("=" * 60)
        
        start_time = time.time()
        self._initialize()
        self.history.append(self.best_val)
        
        if self.verbose:
            print(f"初始化完成 - 初始最优值: {self.best_val:.6f}")
        
        T = self.T
        for iteration in range(self.max_iter):
            for _ in range(10):
                neighbor = self._get_neighbor(self.current_x)
                neighbor_val = self.objective_func(neighbor)
                
                delta = neighbor_val - self.current_val
                
                if np.random.random() < self._acceptance_probability(delta, T):
                    self.current_x = neighbor.copy()
                    self.current_val = neighbor_val
                    
                    if self.current_val < self.best_val:
                        self.best_x = self.current_x.copy()
                        self.best_val = self.current_val
            
            self.history.append(self.best_val)
            T *= self.cooling_rate
            
            if self.verbose and (iteration + 1) % 10 == 0:
                print(f"迭代 {iteration + 1}/{self.max_iter} - 最优值: {self.best_val:.6f}")
        
        elapsed_time = time.time() - start_time
        
        if self.verbose:
            print("=" * 60)
            print(f"优化完成!")
            print(f"最优值: {self.best_val:.6f}")
            print(f"耗时: {elapsed_time:.2f}秒")
            print("=" * 60)
        
        info = {
            'history': self.history,
            'time': elapsed_time,
            'iterations': self.max_iter,
            'final_temperature': T
        }
        
        return self.best_x, self.best_val, info
