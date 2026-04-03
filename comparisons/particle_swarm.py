import numpy as np
from typing import Callable, Tuple, Optional, Dict, Any
import time


class ParticleSwarmOptimization:
    """
    粒子群优化算法 (Particle Swarm Optimization, PSO)
    
    经典的群体智能算法，用于对比实验。
    """
    
    def __init__(
        self,
        dimension: int,
        objective_func: Callable[[np.ndarray], float],
        bounds: Optional[np.ndarray] = None,
        population_size: int = 50,
        max_iterations: int = 100,
        inertia_weight: float = 0.7,
        cognitive_weight: float = 1.5,
        social_weight: float = 1.5,
        verbose: bool = True,
        seed: Optional[int] = None
    ):
        """
        初始化粒子群优化算法
        
        参数:
            dimension: 优化空间维度
            objective_func: 目标函数（最小化）
            bounds: 变量边界
            population_size: 种群大小（粒子数）
            max_iterations: 最大迭代次数
            inertia_weight: 惯性权重
            cognitive_weight: 认知权重
            social_weight: 社会权重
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
        self.w = inertia_weight
        self.c1 = cognitive_weight
        self.c2 = social_weight
        self.verbose = verbose
        self.seed = seed
        
        self.positions = None
        self.velocities = None
        self.personal_best_pos = None
        self.personal_best_val = None
        self.global_best_pos = None
        self.global_best_val = float('inf')
        self.history = []
        
        self.max_velocity = (self.bounds[:, 1] - self.bounds[:, 0]) * 0.2
    
    def _initialize_particles(self):
        """初始化粒子群"""
        self.positions = np.random.uniform(
            self.bounds[:, 0],
            self.bounds[:, 1],
            (self.pop_size, self.d)
        )
        
        self.velocities = np.random.uniform(
            -self.max_velocity,
            self.max_velocity,
            (self.pop_size, self.d)
        )
        
        self.personal_best_pos = self.positions.copy()
        self.personal_best_val = np.array([self.objective_func(x) for x in self.positions])
        
        best_idx = np.argmin(self.personal_best_val)
        self.global_best_pos = self.personal_best_pos[best_idx].copy()
        self.global_best_val = self.personal_best_val[best_idx]
    
    def _update_velocities(self):
        """更新粒子速度"""
        r1 = np.random.random((self.pop_size, self.d))
        r2 = np.random.random((self.pop_size, self.d))
        
        cognitive = self.c1 * r1 * (self.personal_best_pos - self.positions)
        social = self.c2 * r2 * (self.global_best_pos - self.positions)
        
        self.velocities = self.w * self.velocities + cognitive + social
        
        self.velocities = np.clip(
            self.velocities,
            -self.max_velocity,
            self.max_velocity
        )
    
    def _update_positions(self):
        """更新粒子位置"""
        self.positions = self.positions + self.velocities
        
        for i in range(self.d):
            self.positions[:, i] = np.clip(
                self.positions[:, i],
                self.bounds[i, 0],
                self.bounds[i, 1]
            )
    
    def _update_bests(self):
        """更新个体最优和全局最优"""
        current_vals = np.array([self.objective_func(x) for x in self.positions])
        
        improved_mask = current_vals < self.personal_best_val
        self.personal_best_pos[improved_mask] = self.positions[improved_mask].copy()
        self.personal_best_val[improved_mask] = current_vals[improved_mask]
        
        best_idx = np.argmin(self.personal_best_val)
        if self.personal_best_val[best_idx] < self.global_best_val:
            self.global_best_pos = self.personal_best_pos[best_idx].copy()
            self.global_best_val = self.personal_best_val[best_idx]
    
    def optimize(self) -> Tuple[np.ndarray, float, Dict[str, Any]]:
        """执行优化"""
        if self.verbose:
            print("=" * 60)
            print("粒子群优化算法 (PSO)")
            print("=" * 60)
        
        start_time = time.time()
        self._initialize_particles()
        self.history.append(self.global_best_val)
        
        if self.verbose:
            print(f"初始化完成 - 初始最优值: {self.global_best_val:.6f}")
        
        for iteration in range(self.max_iter):
            self._update_velocities()
            self._update_positions()
            self._update_bests()
            
            self.history.append(self.global_best_val)
            
            if self.verbose and (iteration + 1) % 10 == 0:
                print(f"迭代 {iteration + 1}/{self.max_iter} - 最优值: {self.global_best_val:.6f}")
        
        elapsed_time = time.time() - start_time
        
        if self.verbose:
            print("=" * 60)
            print(f"优化完成!")
            print(f"最优值: {self.global_best_val:.6f}")
            print(f"耗时: {elapsed_time:.2f}秒")
            print("=" * 60)
        
        info = {
            'history': self.history,
            'time': elapsed_time,
            'iterations': self.max_iter
        }
        
        return self.global_best_pos, self.global_best_val, info
