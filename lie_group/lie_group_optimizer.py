import numpy as np
from typing import Callable, Tuple, Optional, Dict, Any
import time
from scipy.optimize import minimize


class LGOptimizer:
    """
    改进的李群轨道分类全局优化算法 (Enhanced LGO)
    
    核心改进：
    1. 自适应缩放的李群变换 - 结合旋转和缩放
    2. 基于适应值的智能轨道分类
    3. 多策略混合搜索 - 李群变换 + 差分变异 + 局部优化
    4. 动态参数调整机制
    """
    
    def __init__(
        self,
        dimension: int,
        objective_func: Callable[[np.ndarray], float],
        bounds: Optional[np.ndarray] = None,
        population_size: int = 50,
        max_iterations: int = 100,
        n_clusters: int = 5,
        exploration_rate: float = 0.3,
        step_size: float = 0.1,
        local_search_rate: float = 0.3,
        verbose: bool = True,
        seed: Optional[int] = None
    ):
        if seed is not None:
            np.random.seed(seed)
        
        self.d = dimension
        self.objective_func = objective_func
        self.bounds = bounds if bounds is not None else np.array([[-10, 10]] * dimension)
        self.pop_size = population_size
        self.max_iter = max_iterations
        self.n_clusters = n_clusters
        self.exploration_rate = exploration_rate
        self.step_size = step_size
        self.local_search_rate = local_search_rate
        self.verbose = verbose
        self.seed = seed
        
        self.population = None
        self.fitness = None
        self.best_x = None
        self.best_fitness = float('inf')
        self.history = []
        self.diversity_history = []
        
        self.scale_factors = np.ones(dimension)
        self.adaptive_step = step_size
    
    def _initialize_population(self):
        """拉丁超立方初始化 + 随机采样"""
        n_latin = self.pop_size // 2
        n_random = self.pop_size - n_latin
        
        self.population = np.zeros((self.pop_size, self.d))
        
        for i in range(n_latin):
            for j in range(self.d):
                self.population[i, j] = self.bounds[j, 0] + \
                    (i + np.random.random()) / n_latin * (self.bounds[j, 1] - self.bounds[j, 0])
        
        for i in range(n_latin, self.pop_size):
            self.population[i] = np.random.uniform(
                self.bounds[:, 0], self.bounds[:, 1], self.d
            )
        
        np.random.shuffle(self.population)
        self._evaluate_population()
    
    def _evaluate_population(self):
        """评估种群"""
        self.fitness = np.array([self.objective_func(x) for x in self.population])
        
        best_idx = np.argmin(self.fitness)
        if self.fitness[best_idx] < self.best_fitness:
            self.best_fitness = self.fitness[best_idx]
            self.best_x = self.population[best_idx].copy()
    
    def _clip_bounds(self, x: np.ndarray) -> np.ndarray:
        """边界处理"""
        return np.clip(x, self.bounds[:, 0], self.bounds[:, 1])
    
    def _compute_diversity(self) -> float:
        """计算种群多样性"""
        if self.population is None or len(self.population) < 2:
            return 0.0
        center = np.mean(self.population, axis=0)
        return np.mean(np.linalg.norm(self.population - center, axis=1))
    
    def _adaptive_lie_transform(self, x: np.ndarray, scale: float) -> np.ndarray:
        """
        自适应李群变换
        结合旋转、缩放和平移
        """
        theta = np.random.uniform(0, 2 * np.pi)
        
        if self.d == 2:
            R = np.array([
                [np.cos(theta), -np.sin(theta)],
                [np.sin(theta), np.cos(theta)]
            ])
        else:
            R = np.eye(self.d)
            for i in range(self.d - 1):
                for j in range(i + 1, self.d):
                    R_ij = np.eye(self.d)
                    c, s = np.cos(theta), np.sin(theta)
                    R_ij[i, i], R_ij[j, j] = c, c
                    R_ij[i, j], R_ij[j, i] = -s, s
                    R = R @ R_ij
        
        scaling = np.diag(1 + scale * (np.random.random(self.d) - 0.5))
        
        transformed = scaling @ R @ x
        
        return transformed
    
    def _orbit_classification(self) -> np.ndarray:
        """
        基于适应值和空间位置的轨道分类
        """
        fitness_rank = np.argsort(np.argsort(self.fitness))
        
        spatial_features = np.zeros((self.pop_size, self.d + 1))
        spatial_features[:, :self.d] = self.population
        spatial_features[:, self.d] = fitness_rank / self.pop_size
        
        from sklearn.cluster import KMeans
        kmeans = KMeans(n_clusters=min(self.n_clusters, self.pop_size), 
                       random_state=42, n_init=1)
        labels = kmeans.fit_predict(spatial_features)
        
        return labels
    
    def _differential_mutation(self, idx: int, F: float = 0.8) -> np.ndarray:
        """
        差分变异策略
        """
        candidates = [i for i in range(self.pop_size) if i != idx]
        a, b, c = np.random.choice(candidates, 3, replace=False)
        
        mutant = self.population[a] + F * (self.population[b] - self.population[c])
        return self._clip_bounds(mutant)
    
    def _crossover(self, target: np.ndarray, mutant: np.ndarray, CR: float = 0.9) -> np.ndarray:
        """
        交叉操作
        """
        j_rand = np.random.randint(self.d)
        trial = np.where(
            np.random.random(self.d) <= CR,
            mutant,
            target
        )
        trial[j_rand] = mutant[j_rand]
        return trial
    
    def _local_search(self, x: np.ndarray, max_iter: int = 5) -> np.ndarray:
        """
        局部搜索 - 使用Nelder-Mead方法
        """
        try:
            bounds_list = [(self.bounds[i, 0], self.bounds[i, 1]) for i in range(self.d)]
            result = minimize(
                self.objective_func,
                x,
                method='L-BFGS-B',
                bounds=bounds_list,
                options={'maxiter': max_iter, 'ftol': 1e-8}
            )
            return result.x
        except:
            return x
    
    def _adaptive_parameter_update(self, iteration: int):
        """
        自适应参数更新
        """
        progress = iteration / self.max_iter
        
        self.adaptive_step = self.step_size * (1 - 0.7 * progress)
        
        diversity = self._compute_diversity()
        max_diversity = np.mean(self.bounds[:, 1] - self.bounds[:, 0])
        
        if diversity < 0.1 * max_diversity:
            self.exploration_rate = min(0.8, self.exploration_rate + 0.1)
        else:
            self.exploration_rate = max(0.2, self.exploration_rate - 0.05)
    
    def optimize(self) -> Tuple[np.ndarray, float, Dict[str, Any]]:
        """
        执行优化
        """
        if self.verbose:
            print("=" * 60)
            print("增强型李群轨道分类优化算法 (Enhanced LGO)")
            print("=" * 60)
        
        start_time = time.time()
        self._initialize_population()
        self.history.append(self.best_fitness)
        self.diversity_history.append(self._compute_diversity())
        
        if self.verbose:
            print(f"初始化完成 - 初始最优值: {self.best_fitness:.6f}")
        
        for iteration in range(self.max_iter):
            self._adaptive_parameter_update(iteration)
            
            labels = self._orbit_classification()
            new_population = []
            
            elite_count = max(3, self.pop_size // 5)
            elite_indices = np.argsort(self.fitness)[:elite_count]
            
            for idx in elite_indices:
                new_population.append(self.population[idx].copy())
            
            for i in range(elite_count, self.pop_size):
                strategy = np.random.random()
                
                if strategy < 0.35:
                    parent_idx = elite_indices[np.random.randint(elite_count)]
                    parent = self.population[parent_idx]
                    child = self._adaptive_lie_transform(parent, self.adaptive_step)
                    
                elif strategy < 0.65:
                    child = self._differential_mutation(i, F=0.5 + 0.3 * np.random.random())
                    
                elif strategy < 0.85:
                    cluster_idx = labels[i]
                    same_cluster = np.where(labels == cluster_idx)[0]
                    if len(same_cluster) > 1:
                        partner = self.population[np.random.choice(same_cluster)]
                        child = self.population[i] + self.adaptive_step * (partner - self.population[i])
                    else:
                        child = self._differential_mutation(i)
                    
                else:
                    child = self.population[i] + np.random.randn(self.d) * self.adaptive_step
                
                child = self._clip_bounds(child)
                
                if np.random.random() < self.local_search_rate and iteration > self.max_iter // 3:
                    child = self._local_search(child, max_iter=3)
                
                child_fitness = self.objective_func(child)
                
                if child_fitness < self.fitness[i]:
                    new_population.append(child)
                else:
                    if np.random.random() < 0.3:
                        new_population.append(child)
                    else:
                        new_population.append(self.population[i])
            
            self.population = np.array(new_population)
            self._evaluate_population()
            
            if iteration % 10 == 0 and iteration > 0:
                worst_indices = np.argsort(self.fitness)[-3:]
                for idx in worst_indices:
                    self.population[idx] = np.random.uniform(
                        self.bounds[:, 0], self.bounds[:, 1], self.d
                    )
            
            self.history.append(self.best_fitness)
            self.diversity_history.append(self._compute_diversity())
            
            if self.verbose and (iteration + 1) % 10 == 0:
                diversity = self.diversity_history[-1]
                print(f"迭代 {iteration + 1}/{self.max_iter} - 最优值: {self.best_fitness:.6f} - 多样性: {diversity:.4f}")
        
        self.best_x = self._local_search(self.best_x, max_iter=20)
        self.best_fitness = self.objective_func(self.best_x)
        
        elapsed_time = time.time() - start_time
        
        if self.verbose:
            print("=" * 60)
            print(f"优化完成!")
            print(f"最优值: {self.best_fitness:.6f}")
            print(f"耗时: {elapsed_time:.2f}秒")
            print("=" * 60)
        
        info = {
            'history': self.history,
            'diversity_history': self.diversity_history,
            'time': elapsed_time,
            'iterations': self.max_iter
        }
        
        return self.best_x, self.best_fitness, info
