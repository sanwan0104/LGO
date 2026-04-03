import numpy as np
import warnings
warnings.filterwarnings('ignore')
import sys
import io
import time
import json
from scipy.stats import wilcoxon
from multiprocessing import Pool, cpu_count
from functools import partial
import os

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from lie_group.lie_group_optimizer import LGOptimizer
from comparisons.genetic_algorithm import GeneticAlgorithm
from comparisons.particle_swarm import ParticleSwarmOptimization
from comparisons.simulated_annealing import SimulatedAnnealing
from benchmarks.test_functions import TestFunctions
from utils.metrics import Metrics


def run_single_algorithm(optimizer_class, func, dimension, bounds, 
                        max_iter, pop_size, seed):
    np.random.seed(seed)
    
    kwargs = {
        'dimension': dimension,
        'objective_func': func,
        'bounds': bounds,
        'max_iterations': max_iter,
        'verbose': False,
        'seed': seed
    }
    
    if optimizer_class.__name__ != 'SimulatedAnnealing':
        kwargs['population_size'] = pop_size
    
    opt = optimizer_class(**kwargs)
    best_x, best_fitness, info = opt.optimize()
    return best_fitness


def run_single_experiment(args):
    """运行单个实验（用于并行化）"""
    func_name, func, bounds, dimension, max_iter, pop_size, seed, name, opt_class = args
    
    try:
        fitness = run_single_algorithm(opt_class, func, dimension, 
                                      bounds, max_iter, pop_size, seed)
        return (func_name, name, seed, fitness, None)
    except Exception as e:
        return (func_name, name, seed, float('inf'), str(e))


def run_all_functions_experiments(n_runs=30, max_iter=100, pop_size=50, n_workers=None):
    """
    运行所有23个标准测试函数的实验，每个函数使用其标准维度
    """
    print("\n" + "="*80)
    print(f"23组标准测试函数实验 - {n_runs}次独立运行 (并行化)")
    print("="*80)
    
    if n_workers is None:
        n_workers = max(1, cpu_count() - 1)
    
    print(f"使用 {n_workers} 个进程并行运行...")
    
    test_functions = ['F1', 'F2', 'F3', 'F4', 'F5', 'F6', 'F7', 'F8', 'F9', 'F10', 'F11', 'F12', 'F13', 'F14', 'F15',
                      'F16', 'F17', 'F18', 'F19', 'F20', 'F21', 'F22', 'F23']
    
    optimizers = [
        ('LGO', LGOptimizer),
        ('GA', GeneticAlgorithm),
        ('PSO', ParticleSwarmOptimization),
        ('SA', SimulatedAnnealing)
    ]
    
    all_results = {}
    
    for func_name in test_functions:
        print(f"\n测试函数: {func_name}")
        
        func_info = TestFunctions.get_function_info(func_name)
        func = func_info['function']
        dimension = func_info['standard_dim']
        bounds = TestFunctions.create_bounds(dimension, func_info['bounds'])
        
        print(f"  标准维度: {dimension}")
        print(f"  描述: {func_info['description']}")
        
        results = {
            'LGO': [],
            'GA': [],
            'PSO': [],
            'SA': []
        }
        
        tasks = []
        for run_idx in range(n_runs):
            seed = 1000 + run_idx
            for name, opt_class in optimizers:
                tasks.append((func_name, func, bounds, dimension, max_iter, pop_size, seed, name, opt_class))
        
        print(f"  运行 {len(tasks)} 个任务...")
        start_time = time.time()
        
        with Pool(processes=n_workers) as pool:
            task_results = pool.map(run_single_experiment, tasks)
        
        elapsed = time.time() - start_time
        print(f"  完成！耗时: {elapsed:.2f}秒")
        
        for func_n, name, seed, fitness, error in task_results:
            if error:
                print(f"    运行出错: {name} (seed={seed}): {error}")
            results[name].append(fitness)
        
        all_results[func_name] = {
            'results': results,
            'dimension': dimension,
            'description': func_info['description'],
            'global_min': func_info['global_min']
        }
        
        print(f"  结果统计:")
        for name in ['LGO', 'GA', 'PSO', 'SA']:
            valid = [x for x in results[name] if np.isfinite(x)]
            if valid:
                mean = np.mean(valid)
                std = np.std(valid)
                median = np.median(valid)
                best = np.min(valid)
                print(f"    {name:4}: 均值={mean:.6e}, 标准差={std:.6e}, 中位数={median:.6e}, 最优={best:.6e}")
    
    return all_results


def wilcoxon_test(results, func_name, alpha=0.05):
    print("\n" + "="*80)
    print(f"Wilcoxon符号秩检验 - {func_name}")
    print("="*80)
    
    alg_names = ['LGO', 'GA', 'PSO', 'SA']
    res = results[func_name]['results']
    
    for i in range(len(alg_names)):
        for j in range(i+1, len(alg_names)):
            a = alg_names[i]
            b = alg_names[j]
            
            data_a = np.array(res[a])
            data_b = np.array(res[b])
            
            valid_a = np.isfinite(data_a)
            valid_b = np.isfinite(data_b)
            valid_mask = np.logical_and(valid_a, valid_b)
            data_a_valid = data_a[valid_mask]
            data_b_valid = data_b[valid_mask]
            
            if len(data_a_valid) < 5:
                continue
                
            stat, p_value = wilcoxon(data_a_valid, data_b_valid)
            
            mean_a = np.mean(data_a_valid)
            mean_b = np.mean(data_b_valid)
            
            if p_value < alpha:
                if mean_a < mean_b:
                    conclusion = f"{a} 显著优于 {b}"
                else:
                    conclusion = f"{b} 显著优于 {a}"
            else:
                conclusion = "无显著差异"
            
            print(f"{a:4} vs {b:4}: p={p_value:.4f}, {conclusion}")


def main():
    print("="*80)
    print("23组标准测试函数综合实验")
    print("每个函数使用其标准维度")
    print("30次独立运行 + Wilcoxon统计检验 (并行化版本)")
    print("="*80)
    
    n_runs = 30
    max_iter = 100
    pop_size = 50
    
    n_workers = max(1, cpu_count() - 1)
    print(f"检测到 {cpu_count()} 个 CPU 核心，使用 {n_workers} 个进程")
    
    start_total = time.time()
    
    results = run_all_functions_experiments(n_runs, max_iter, pop_size, n_workers)
    
    for func_name in results.keys():
        wilcoxon_test(results, func_name)
    
    total_elapsed = time.time() - start_total
    print(f"\n总耗时: {total_elapsed:.2f}秒 ({total_elapsed/60:.2f}分钟)")
    
    output_file = 'results/standard_functions_results.json'
    os.makedirs('results', exist_ok=True)
    
    serializable = {}
    for func_name, data in results.items():
        serializable[func_name] = {
            'dimension': data['dimension'],
            'description': data['description'],
            'global_min': data['global_min'],
            'results': {}
        }
        for alg, vals in data['results'].items():
            serializable[func_name]['results'][alg] = [float(v) if np.isfinite(v) else None for v in vals]
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False)
    
    print(f"\n结果已保存至: {output_file}")
    
    print("\n" + "="*80)
    print("实验完成！")
    print("="*80)


if __name__ == "__main__":
    main()
