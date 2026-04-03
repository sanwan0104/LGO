import numpy as np
import warnings
import logging
import os
from datetime import datetime
warnings.filterwarnings('ignore')

from lie_group.lie_group_optimizer import LGOptimizer
from comparisons.genetic_algorithm import GeneticAlgorithm
from comparisons.particle_swarm import ParticleSwarmOptimization
from comparisons.simulated_annealing import SimulatedAnnealing
from benchmarks.test_functions import TestFunctions
from utils.visualization import Visualizer
from utils.metrics import Metrics

log_dir = 'logs'
os.makedirs(log_dir, exist_ok=True)
log_filename = os.path.join(log_dir, f'experiment_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_filename, encoding='utf-8'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


def run_single_experiment(
    function_name: str,
    dimension: int = None,
    max_iterations: int = 100,
    population_size: int = 50,
    verbose: bool = True,
    seed: int = 42
):
    """
    运行单个实验
    
    参数:
        function_name: 测试函数名称 (F1-F23)
        dimension: 维度，如果为None则使用函数的标准维度
        max_iterations: 最大迭代次数
        population_size: 种群大小
        verbose: 是否打印详细信息
        seed: 随机种子，用于保证实验可重复性
    """
    np.random.seed(seed)
    
    func_info = TestFunctions.get_function_info(function_name)
    if not func_info:
        logger.error(f"未找到测试函数: {function_name}")
        return None
    
    if dimension is None:
        dimension = func_info['standard_dim']
    
    objective_func = func_info['function']
    base_bounds = func_info['bounds']
    bounds = TestFunctions.create_bounds(dimension, base_bounds)
    
    if verbose:
        logger.info("\n" + "=" * 70)
        logger.info(f"测试函数: {function_name}")
        logger.info(f"维度: {dimension} (标准维度)")
        logger.info(f"描述: {func_info['description']}")
        logger.info(f"理论全局最小值: {func_info['global_min']}")
        logger.info(f"随机种子: {seed}")
        logger.info("=" * 70)
    
    results = {}
    histories = {}
    
    if verbose:
        logger.info("\n" + "-" * 70)
        logger.info("1. 李群轨道分类优化算法 (LGO)")
        logger.info("-" * 70)
    
    np.random.seed(seed)
    lgo = LGOptimizer(
        dimension=dimension,
        objective_func=objective_func,
        bounds=bounds,
        population_size=population_size,
        max_iterations=max_iterations,
        n_clusters=5,
        exploration_rate=0.3,
        step_size=0.1,
        verbose=verbose,
        seed=seed
    )
    lgo_best_x, lgo_best_val, lgo_info = lgo.optimize()
    results['LGO'] = {
        'best_fitness': lgo_best_val,
        'time': lgo_info['time'],
        'iterations': lgo_info['iterations']
    }
    histories['LGO'] = lgo_info['history']
    
    if verbose:
        logger.info("\n" + "-" * 70)
        logger.info("2. 遗传算法 (GA)")
        logger.info("-" * 70)
    
    np.random.seed(seed)
    ga = GeneticAlgorithm(
        dimension=dimension,
        objective_func=objective_func,
        bounds=bounds,
        population_size=population_size,
        max_iterations=max_iterations,
        verbose=verbose,
        seed=seed
    )
    ga_best_x, ga_best_val, ga_info = ga.optimize()
    results['GA'] = {
        'best_fitness': ga_best_val,
        'time': ga_info['time'],
        'iterations': ga_info['iterations']
    }
    histories['GA'] = ga_info['history']
    
    if verbose:
        logger.info("\n" + "-" * 70)
        logger.info("3. 粒子群优化算法 (PSO)")
        logger.info("-" * 70)
    
    np.random.seed(seed)
    pso = ParticleSwarmOptimization(
        dimension=dimension,
        objective_func=objective_func,
        bounds=bounds,
        population_size=population_size,
        max_iterations=max_iterations,
        verbose=verbose,
        seed=seed
    )
    pso_best_x, pso_best_val, pso_info = pso.optimize()
    results['PSO'] = {
        'best_fitness': pso_best_val,
        'time': pso_info['time'],
        'iterations': pso_info['iterations']
    }
    histories['PSO'] = pso_info['history']
    
    if verbose:
        logger.info("\n" + "-" * 70)
        logger.info("4. 模拟退火算法 (SA)")
        logger.info("-" * 70)
    
    np.random.seed(seed)
    sa = SimulatedAnnealing(
        dimension=dimension,
        objective_func=objective_func,
        bounds=bounds,
        max_iterations=max_iterations,
        verbose=verbose,
        seed=seed
    )
    sa_best_x, sa_best_val, sa_info = sa.optimize()
    results['SA'] = {
        'best_fitness': sa_best_val,
        'time': sa_info['time'],
        'iterations': sa_info['iterations']
    }
    histories['SA'] = sa_info['history']
    
    return results, histories


def main():
    """
    主函数 - 运行完整的实验对照
    """
    RANDOM_SEED = 42
    
    logger.info("=" * 70)
    logger.info("基于李群轨道分类的高维非线性全局优化方法")
    logger.info("23组标准测试函数实验对照")
    logger.info(f"随机种子: {RANDOM_SEED} (保证实验可重复性)")
    logger.info(f"日志文件: {log_filename}")
    logger.info("=" * 70)
    
    np.random.seed(RANDOM_SEED)
    
    test_functions = ['F1', 'F2', 'F3', 'F4', 'F5', 'F6', 'F7', 'F8', 'F9', 'F10', 'F11', 'F12', 'F13', 'F14', 'F15',
                      'F16', 'F17', 'F18', 'F19', 'F20', 'F21', 'F22', 'F23']
    
    max_iterations = 100
    population_size = 50
    
    visualizer = Visualizer(save_dir='results')
    
    for func_name in test_functions:
        try:
            logger.info(f"\n开始运行测试函数: {func_name}")
            
            func_info = TestFunctions.get_function_info(func_name)
            if not func_info:
                logger.warning(f"跳过测试函数: {func_name} (未找到)")
                continue
            
            dimension = func_info['standard_dim']
            
            results, histories = run_single_experiment(
                function_name=func_name,
                dimension=dimension,
                max_iterations=max_iterations,
                population_size=population_size,
                verbose=True,
                seed=RANDOM_SEED
            )
            
            if results is None:
                logger.warning(f"跳过测试函数: {func_name} (未找到)")
                continue
            
            logger.info("\n" + "=" * 70)
            logger.info("结果分析")
            logger.info("=" * 70)
            
            report = Metrics.generate_summary_report(results, func_name, dimension)
            logger.info(report)
            
            logger.info("\n" + "=" * 70)
            logger.info("可视化结果")
            logger.info("=" * 70)
            
            visualizer.plot_convergence(
                histories,
                title=f"{func_name} - comparison of convergence curves",
                save_name=f"{func_name}_convergence.png"
            )
            logger.info(f"收敛曲线已保存: {func_name}_convergence.png")
            
            visualizer.plot_performance_comparison(
                results,
                metric='best_fitness',
                title=f"{func_name} - comparison of best values",
                save_name=f"{func_name}_performance.png"
            )
            logger.info(f"性能对比图已保存: {func_name}_performance.png")
            
            visualizer.plot_time_comparison(
                results,
                title=f"{func_name} - computational time comparison",
                save_name=f"{func_name}_time.png"
            )
            logger.info(f"时间对比图已保存: {func_name}_time.png")
            
        except Exception as e:
            logger.error(f"\n运行 {func_name} 时出错: {e}")
            import traceback
            logger.error(traceback.format_exc())
            continue
    
    logger.info("\n" + "=" * 70)
    logger.info("所有实验完成!")
    logger.info("结果已保存至 'results' 目录")
    logger.info(f"日志文件已保存至: {log_filename}")
    logger.info(f"使用随机种子 {RANDOM_SEED} 可重复本实验")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
