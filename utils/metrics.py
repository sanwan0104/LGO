import numpy as np
from typing import Dict, List, Optional
import pandas as pd


class Metrics:
    """
    评估指标计算类
    
    用于计算和统计优化算法的各种性能指标。
    """
    
    @staticmethod
    def compute_statistics(values: List[float]) -> Dict:
        """
        计算统计指标
        
        参数:
            values: 数值列表
            
        返回:
            统计指标字典
        """
        return {
            'mean': np.mean(values),
            'std': np.std(values),
            'min': np.min(values),
            'max': np.max(values),
            'median': np.median(values)
        }
    
    @staticmethod
    def compare_algorithms(results: Dict[str, Dict]) -> pd.DataFrame:
        """
        对比多个算法的结果
        
        参数:
            results: 结果字典
            
        返回:
            对比表格DataFrame
        """
        data = []
        for alg_name, result in results.items():
            row = {
                '算法': alg_name,
                '最优值': result.get('best_fitness', np.nan),
                '计算时间(s)': result.get('time', np.nan),
                '迭代次数': result.get('iterations', np.nan)
            }
            data.append(row)
        
        df = pd.DataFrame(data)
        df = df.sort_values('最优值')
        return df
    
    @staticmethod
    def rank_algorithms(results: Dict[str, Dict], metric: str = '最优值') -> pd.DataFrame:
        """
        对算法进行排名
        
        参数:
            results: 结果字典
            metric: 排名指标
            
        返回:
            排名表格
        """
        df = Metrics.compare_algorithms(results)
        df['排名'] = df[metric].rank(method='min', ascending=True).astype(int)
        df = df.sort_values('排名')
        return df
    
    @staticmethod
    def generate_summary_report(results: Dict[str, Dict], function_name: str, 
                               dimension: int) -> str:
        """
        生成总结报告
        
        参数:
            results: 结果字典
            function_name: 测试函数名称
            dimension: 维度
            
        返回:
            报告字符串
        """
        report = []
        report.append("=" * 70)
        report.append(f"实验对照报告 - {function_name} 函数 (维度: {dimension})")
        report.append("=" * 70)
        report.append("")
        
        df = Metrics.rank_algorithms(results)
        
        report.append("性能排名:")
        report.append("-" * 70)
        report.append(df.to_string(index=False))
        report.append("")
        
        best_alg = df.iloc[0]['算法']
        report.append(f"最优算法: {best_alg}")
        report.append(f"最优值: {df.iloc[0]['最优值']:.6f}")
        report.append("")
        
        report.append("=" * 70)
        
        return "\n".join(report)
    
    @staticmethod
    def convergence_speed(history: List[float], target_ratio: float = 0.1) -> int:
        """
        计算收敛速度 - 达到目标比例所需的迭代次数
        
        参数:
            history: 历史记录
            target_ratio: 目标比例
            
        返回:
            迭代次数
        """
        if len(history) == 0:
            return -1
        
        initial_val = history[0]
        final_val = history[-1]
        
        if initial_val == final_val:
            return 0
        
        target_val = final_val + target_ratio * (initial_val - final_val)
        
        for i, val in enumerate(history):
            if val <= target_val:
                return i
        
        return len(history) - 1
    
    @staticmethod
    def success_rate(results: List[Dict], threshold: float = 1e-3) -> float:
        """
        计算成功率
        
        参数:
            results: 多次实验的结果列表
            threshold: 成功阈值
            
        返回:
            成功率
        """
        if len(results) == 0:
            return 0.0
        
        success_count = 0
        for result in results:
            if result.get('best_fitness', float('inf')) < threshold:
                success_count += 1
        
        return success_count / len(results)
