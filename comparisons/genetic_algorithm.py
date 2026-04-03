import numpy as np
from typing import Callable, Tuple, Optional, Dict, Any
import time


class GeneticAlgorithm:
    """
    遗传算法 (Genetic Algorithm, GA)
    
    经典的进化算法，用于对比实验。
    """
    
    def __init__(
        self,
        dimension: int,
        objective_func: Callable[[np.ndarray], float],
        bounds: Optional[np.ndarray] = None,
        population_size: int = 50,
        max_iterations: int = 100,
        crossover_rate: float = 0.8,
        mutation_rate: float = 0.1,
        verbose: bool = True,
        seed: Optional[int] = None
    ):
        """
        初始化遗传算法
        
        参数:
            dimension: 优化空间维度
            objective_func: 目标函数（最小化）
            bounds: 变量边界
            population_size: 种群大小
            max_iterations: 最大迭代次数
            crossover_rate: 交叉概率
            mutation_rate: 变异概率
            verbose: 是否打印进度
            seed: 随机种子
        """
        if seed is not None:
            np.random.seed(seed)
        
        self.d = dimension
        self.objective_func = objective_func
        self.bounds = bounds if bounds is not None else np.array([[-10, 10]] * dimension)
        self.pop_size = population_size
        self.max_iter = max_iterations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.verbose = verbose
        self.seed = seed
        
        self.population = None
        self.fitness = None
        self.best_x = None
        self.best_fitness = float('inf')
        self.history = []
    
    def _initialize_population(self):
        """初始化种群"""
        self.population = np.random.uniform(
            self.bounds[:, 0],
            self.bounds[:, 1],
            (self.pop_size, self.d)
        )
        self._evaluate_population()
    
    def _evaluate_population(self):
        """评估种群"""
        self.fitness = np.array([self.objective_func(x) for x in self.population])
        best_idx = np.argmin(self.fitness)
        if self.fitness[best_idx] < self.best_fitness:
            self.best_fitness = self.fitness[best_idx]
            self.best_x = self.population[best_idx].copy()
    
    def _selection(self) -> np.ndarray:
        """选择操作 - 锦标赛选择"""
        selected = []
        tournament_size = 3
        
        for _ in range(self.pop_size):
            candidates = np.random.choice(self.pop_size, tournament_size, replace=False)
            winner = candidates[np.argmin(self.fitness[candidates])]
            selected.append(self.population[winner])
        
        return np.array(selected)
    
    def _crossover(self, parents: np.ndarray) -> np.ndarray:
        """交叉操作 - 算术交叉"""
        offspring = parents.copy()
        
        for i in range(0, self.pop_size - 1, 2):
            if np.random.random() < self.crossover_rate:
                alpha = np.random.random(self.d)
                offspring[i] = alpha * parents[i] + (1 - alpha) * parents[i + 1]
                offspring[i + 1] = (1 - alpha) * parents[i] + alpha * parents[i + 1]
        
        return offspring
    
    def _mutation(self, offspring: np.ndarray) -> np.ndarray:
        """变异操作"""
        for i in range(self.pop_size):
            if np.random.random() < self.mutation_rate:
                mutation_idx = np.random.randint(self.d)
                offspring[i, mutation_idx] = np.random.uniform(
                    self.bounds[mutation_idx, 0],
                    self.bounds[mutation_idx, 1]
                )
        return offspring
    
    def optimize(self) -> Tuple[np.ndarray, float, Dict[str, Any]]:
        """执行优化"""
        if self.verbose:
            print("=" * 60)
            print("遗传算法 (GA)")
            print("=" * 60)
        
        start_time = time.time()
        self._initialize_population()
        self.history.append(self.best_fitness)
        
        if self.verbose:
            print(f"初始化完成 - 初始最优值: {self.best_fitness:.6f}")
        
        for iteration in range(self.max_iter):
            parents = self._selection()
            offspring = self._crossover(parents)
            offspring = self._mutation(offspring)
            
            self.population = offspring
            self._evaluate_population()
            
            self.history.append(self.best_fitness)
            
            if self.verbose and (iteration + 1) % 10 == 0:
                print(f"迭代 {iteration + 1}/{self.max_iter} - 最优值: {self.best_fitness:.6f}")
        
        elapsed_time = time.time() - start_time
        
        if self.verbose:
            print("=" * 60)
            print(f"优化完成!")
            print(f"最优值: {self.best_fitness:.6f}")
            print(f"耗时: {elapsed_time:.2f}秒")
            print("=" * 60)
        
        info = {
            'history': self.history,
            'time': elapsed_time,
            'iterations': self.max_iter
        }
        
        return self.best_x, self.best_fitness, info
