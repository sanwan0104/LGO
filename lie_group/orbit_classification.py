import numpy as np
from typing import List, Tuple, Optional
from sklearn.cluster import KMeans
from sklearn.neighbors import KDTree
from .lie_algebra import LieAlgebra, InvariantMetrics


class OrbitClassifier:
    """
    轨道分类器
    
    基于李群轨道的几何不变量对优化空间中的点进行分类，
    将同一轨道上的点聚为一类，从而实现全局优化空间的分层搜索。
    """
    
    def __init__(self, dimension: int, n_clusters: int = 5):
        """
        初始化轨道分类器
        
        参数:
            dimension: 优化空间维度
            n_clusters: 轨道聚类数量
        """
        self.d = dimension
        self.n_clusters = n_clusters
        self.lie_algebra = LieAlgebra(dimension)
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        self.centers = None
        self.kdtree = None
        self.is_fitted = False
    
    def extract_features(self, x: np.ndarray) -> np.ndarray:
        """
        提取点的轨道特征
        
        参数:
            x: 输入点
            
        返回:
            轨道特征向量
        """
        return InvariantMetrics.orbital_signature(x)
    
    def fit(self, X: np.ndarray):
        """
        拟合分类器
        
        参数:
            X: 训练数据点集，形状为(n_samples, d)
        """
        features = np.array([self.extract_features(x) for x in X])
        self.kmeans.fit(features)
        self.centers = self.kmeans.cluster_centers_
        self.kdtree = KDTree(self.centers)
        self.is_fitted = True
    
    def predict(self, x: np.ndarray) -> int:
        """
        预测点所属的轨道类别
        
        参数:
            x: 输入点
            
        返回:
            类别索引
        """
        if not self.is_fitted:
            raise ValueError("分类器尚未拟合，请先调用fit方法")
        
        feature = self.extract_features(x).reshape(1, -1)
        return self.kmeans.predict(feature)[0]
    
    def get_orbit_representative(self, cluster_idx: int, X: np.ndarray) -> np.ndarray:
        """
        获取指定轨道类别的代表点
        
        参数:
            cluster_idx: 类别索引
            X: 数据点集
            
        返回:
            代表点
        """
        if not self.is_fitted:
            raise ValueError("分类器尚未拟合")
        
        features = np.array([self.extract_features(x) for x in X])
        labels = self.kmeans.predict(features)
        cluster_points = X[labels == cluster_idx]
        
        if len(cluster_points) == 0:
            return np.random.randn(self.d)
        
        best_idx = np.argmin(np.linalg.norm(cluster_points, axis=1))
        return cluster_points[best_idx]


class OrbitExplorer:
    """
    轨道探索器
    
    在单个轨道内进行局部搜索，利用李群的几何结构进行高效探索。
    """
    
    def __init__(self, dimension: int, step_size: float = 0.1):
        """
        初始化轨道探索器
        
        参数:
            dimension: 空间维度
            step_size: 探索步长
        """
        self.d = dimension
        self.step_size = step_size
        self.lie_algebra = LieAlgebra(dimension)
    
    def explore_around(self, x: np.ndarray, objective_func, num_steps: int = 20) -> Tuple[np.ndarray, float]:
        """
        在给定点周围的轨道上进行探索
        
        参数:
            x: 起始点
            objective_func: 目标函数
            num_steps: 探索步数
            
        返回:
            (最佳点, 最佳值)
        """
        best_x = x.copy()
        best_val = objective_func(x)
        current_x = x.copy()
        
        for _ in range(num_steps):
            direction = np.random.randn(self.d)
            direction = direction - np.dot(direction, current_x) * current_x / np.dot(current_x, current_x)
            
            candidate = self.lie_algebra.geodesic_move(current_x, direction, self.step_size)
            candidate_val = objective_func(candidate)
            
            if candidate_val < best_val:
                best_x = candidate
                best_val = candidate_val
                current_x = candidate
        
        return best_x, best_val
    
    def random_orbit_sample(self, x: np.ndarray, num_samples: int = 50) -> np.ndarray:
        """
        在轨道上随机采样
        
        参数:
            x: 基准点
            num_samples: 采样数量
            
        返回:
            采样点集
        """
        return self.lie_algebra.generate_orbit(x, num_samples)
