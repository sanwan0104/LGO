import numpy as np
from typing import Tuple, List, Optional
from scipy.linalg import expm, logm


class LieAlgebra:
    """
    李代数与李群变换核心类
    
    本类实现了高维优化空间中的李群变换基础数学框架，
    包括特殊正交群SO(n)、特殊线性群SL(n)以及相关的指数映射、对数映射等。
    """
    
    def __init__(self, dimension: int):
        """
        初始化李代数实例
        
        参数:
            dimension: 优化空间的维度
        """
        self.d = dimension
        self.so_dim = dimension * (dimension - 1) // 2  # SO(n)的维度
    
    def skew_symmetric_matrix(self, v: np.ndarray) -> np.ndarray:
        """
        将向量转换为反对称矩阵（so(n)代数元素）
        
        参数:
            v: 长度为d(d-1)/2的向量
            
        返回:
            d×d反对称矩阵
        """
        A = np.zeros((self.d, self.d))
        idx = 0
        for i in range(self.d):
            for j in range(i + 1, self.d):
                A[i, j] = v[idx]
                A[j, i] = -v[idx]
                idx += 1
        return A
    
    def so_to_vector(self, A: np.ndarray) -> np.ndarray:
        """
        将反对称矩阵转换为向量形式
        
        参数:
            A: d×d反对称矩阵
            
        返回:
            长度为d(d-1)/2的向量
        """
        v = np.zeros(self.so_dim)
        idx = 0
        for i in range(self.d):
            for j in range(i + 1, self.d):
                v[idx] = A[i, j]
                idx += 1
        return v
    
    def exponential_map(self, A: np.ndarray) -> np.ndarray:
        """
        指数映射：从李代数到李群
        
        参数:
            A: 李代数元素（反对称矩阵）
            
        返回:
            李群元素（正交矩阵）
        """
        return expm(A)
    
    def logarithmic_map(self, R: np.ndarray) -> np.ndarray:
        """
        对数映射：从李群到李代数
        
        参数:
            R: 李群元素（正交矩阵）
            
        返回:
            李代数元素（反对称矩阵）
        """
        return logm(R)
    
    def group_action(self, R: np.ndarray, x: np.ndarray) -> np.ndarray:
        """
        李群作用：将群元素应用于向量
        
        参数:
            R: 正交矩阵（群元素）
            x: 待变换的向量
            
        返回:
            变换后的向量
        """
        return R @ x
    
    def generate_orbit(self, x: np.ndarray, num_samples: int = 100) -> np.ndarray:
        """
        给定点生成轨道样本
        
        参数:
            x: 基准点
            num_samples: 轨道采样数量
            
        返回:
            轨道上的点集，形状为(num_samples, d)
        """
        orbit = np.zeros((num_samples, self.d))
        for i in range(num_samples):
            v = np.random.randn(self.so_dim) * 0.5
            A = self.skew_symmetric_matrix(v)
            R = self.exponential_map(A)
            orbit[i] = self.group_action(R, x)
        return orbit
    
    def orbit_distance(self, x1: np.ndarray, x2: np.ndarray) -> float:
        """
        计算两个轨道之间的距离（基于几何不变量）
        
        参数:
            x1, x2: 两个点
            
        返回:
            轨道距离
        """
        return np.abs(np.linalg.norm(x1) - np.linalg.norm(x2))
    
    def tangent_space_basis(self, x: np.ndarray) -> np.ndarray:
        """
        计算点x处的切空间基向量
        
        参数:
            x: 空间中的点
            
        返回:
            切空间基矩阵，形状为(d, so_dim)
        """
        basis = np.zeros((self.d, self.so_dim))
        idx = 0
        for i in range(self.d):
            for j in range(i + 1, self.d):
                v = np.zeros(self.so_dim)
                v[idx] = 1.0
                A = self.skew_symmetric_matrix(v)
                basis[:, idx] = A @ x
                idx += 1
        return basis
    
    def geodesic_move(self, x: np.ndarray, direction: np.ndarray, step_size: float) -> np.ndarray:
        """
        沿测地线移动
        
        参数:
            x: 起始点
            direction: 移动方向（切空间向量）
            step_size: 步长
            
        返回:
            新的点
        """
        basis = self.tangent_space_basis(x)
        coeffs, _, _, _ = np.linalg.lstsq(basis, direction, rcond=None)
        A = self.skew_symmetric_matrix(coeffs * step_size)
        R = self.exponential_map(A)
        return self.group_action(R, x)


class InvariantMetrics:
    """
    不变量度量类 - 用于轨道分类的几何特征提取
    """
    
    @staticmethod
    def moment_invariants(x: np.ndarray, order: int = 4) -> np.ndarray:
        """
        计算矩不变量
        
        参数:
            x: 输入向量
            order: 矩的阶数
            
        返回:
            矩不变量向量
        """
        d = len(x)
        invariants = []
        for k in range(1, order + 1):
            invariants.append(np.sum(x ** (2 * k)))
        return np.array(invariants)
    
    @staticmethod
    def spectral_invariants(x: np.ndarray) -> np.ndarray:
        """
        计算谱不变量
        
        参数:
            x: 输入向量
            
        返回:
            谱不变量
        """
        return np.array([
            np.linalg.norm(x),
            np.max(np.abs(x)),
            np.min(np.abs(x)),
            np.std(x)
        ])
    
    @staticmethod
    def orbital_signature(x: np.ndarray) -> np.ndarray:
        """
        计算轨道签名 - 综合几何特征
        
        参数:
            x: 输入向量
            
        返回:
            轨道特征向量
        """
        moments = InvariantMetrics.moment_invariants(x, order=4)
        spectral = InvariantMetrics.spectral_invariants(x)
        return np.concatenate([moments, spectral])
