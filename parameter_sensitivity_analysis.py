import numpy as np
import pandas as pd
import os
import time
# 设置环境变量以避免KMeans内存泄漏问题
os.environ['OMP_NUM_THREADS'] = '1'
from lie_group.lie_group_optimizer import LGOptimizer
from benchmarks.test_functions import TestFunctions

# 参数敏感性分析配置
PARAMS_TO_TEST = {
    'population_size': [20, 50, 100, 200],  # 种群大小
    'n_clusters': [1, 3, 5, 10],             # 轨道数（聚类数）
    'max_iterations': [100, 500, 1000],       # 最大迭代次数
    'step_size': [0.1, 0.5, 1.0, 2.0]         # 步长（缩放系数）
}

# 测试函数配置
TEST_FUNCTIONS = [
    'F1',      # 单峰函数 (Sphere)
    'F5',      # 多峰函数 (Rosenbrock)
    'F10'      # 复杂多峰函数 (Ackley)
]

# 实验配置
N_RUNS = 10  # 每个参数组合运行次数
RESULTS_DIR = 'results/sensitivity_analysis'

os.makedirs(RESULTS_DIR, exist_ok=True)

def run_sensitivity_analysis():
    """执行参数敏感性分析"""
    print("开始参数敏感性分析...")
    print(f"测试函数: {[f[0] for f in TEST_FUNCTIONS]}")
    print(f"参数组合: {PARAMS_TO_TEST}")
    print(f"每个组合运行次数: {N_RUNS}")
    
    # 存储所有结果
    all_results = []
    
    # 测试每个函数
    for func_name in TEST_FUNCTIONS:
        print(f"\n=== 测试函数: {func_name} ===")
        
        # 获取函数信息
        func_info = TestFunctions.get_function_info(func_name)
        func = func_info['function']
        dim = func_info['standard_dim']
        
        # 测试种群大小
        if 'population_size' in PARAMS_TO_TEST:
            print(f"\n--- 测试种群大小 (N) ---")
            for population_size in PARAMS_TO_TEST['population_size']:
                results = []
                times = []
                
                for run in range(N_RUNS):
                    start_time = time.time()
                    optimizer = LGOptimizer(
                        dimension=dim,
                        objective_func=func,
                        population_size=population_size,
                        n_clusters=5,
                        max_iterations=100,
                        verbose=False
                    )
                    _, best_fitness, info = optimizer.optimize()
                    run_time = info['time']
                    
                    results.append(best_fitness)
                    times.append(run_time)
                    
                    if (run + 1) % 5 == 0:
                        print(f"  种群大小 {population_size}: 运行 {run + 1}/{N_RUNS}")
                
                # 计算统计信息
                mean_fitness = np.mean(results)
                std_fitness = np.std(results)
                mean_time = np.mean(times)
                
                # 保存结果
                all_results.append({
                    'function': func_name,
                    'parameter': 'population_size',
                    'value': population_size,
                    'mean_fitness': mean_fitness,
                    'std_fitness': std_fitness,
                    'mean_time': mean_time
                })
                
                print(f"  种群大小 {population_size}: 平均适应度 = {mean_fitness:.6e}, 标准差 = {std_fitness:.6e}, 平均时间 = {mean_time:.2f}s")
        
        # 测试轨道数（聚类数）
        if 'n_clusters' in PARAMS_TO_TEST:
            print(f"\n--- 测试轨道数 (k) ---")
            for n_clusters in PARAMS_TO_TEST['n_clusters']:
                results = []
                times = []
                
                for run in range(N_RUNS):
                    start_time = time.time()
                    optimizer = LGOptimizer(
                        dimension=dim,
                        objective_func=func,
                        population_size=50,
                        n_clusters=n_clusters,
                        max_iterations=100,
                        verbose=False
                    )
                    _, best_fitness, info = optimizer.optimize()
                    run_time = info['time']
                    
                    results.append(best_fitness)
                    times.append(run_time)
                    
                    if (run + 1) % 5 == 0:
                        print(f"  轨道数 {n_clusters}: 运行 {run + 1}/{N_RUNS}")
                
                # 计算统计信息
                mean_fitness = np.mean(results)
                std_fitness = np.std(results)
                mean_time = np.mean(times)
                
                # 保存结果
                all_results.append({
                    'function': func_name,
                    'parameter': 'n_clusters',
                    'value': n_clusters,
                    'mean_fitness': mean_fitness,
                    'std_fitness': std_fitness,
                    'mean_time': mean_time
                })
                
                print(f"  轨道数 {n_clusters}: 平均适应度 = {mean_fitness:.6e}, 标准差 = {std_fitness:.6e}, 平均时间 = {mean_time:.2f}s")
        
        # 测试最大迭代次数
        if 'max_iterations' in PARAMS_TO_TEST:
            print(f"\n--- 测试最大迭代次数 ---")
            for max_iterations in PARAMS_TO_TEST['max_iterations']:
                results = []
                times = []
                
                for run in range(N_RUNS):
                    start_time = time.time()
                    optimizer = LGOptimizer(
                        dimension=dim,
                        objective_func=func,
                        population_size=50,
                        n_clusters=5,
                        max_iterations=max_iterations,
                        verbose=False
                    )
                    _, best_fitness, info = optimizer.optimize()
                    run_time = info['time']
                    
                    results.append(best_fitness)
                    times.append(run_time)
                    
                    if (run + 1) % 5 == 0:
                        print(f"  最大迭代次数 {max_iterations}: 运行 {run + 1}/{N_RUNS}")
                
                # 计算统计信息
                mean_fitness = np.mean(results)
                std_fitness = np.std(results)
                mean_time = np.mean(times)
                
                # 保存结果
                all_results.append({
                    'function': func_name,
                    'parameter': 'max_iterations',
                    'value': max_iterations,
                    'mean_fitness': mean_fitness,
                    'std_fitness': std_fitness,
                    'mean_time': mean_time
                })
                
                print(f"  最大迭代次数 {max_iterations}: 平均适应度 = {mean_fitness:.6e}, 标准差 = {std_fitness:.6e}, 平均时间 = {mean_time:.2f}s")
        
        # 测试步长（缩放系数）
        if 'step_size' in PARAMS_TO_TEST:
            print(f"\n--- 测试步长 (step_size) ---")
            for step_size in PARAMS_TO_TEST['step_size']:
                results = []
                times = []
                
                for run in range(N_RUNS):
                    start_time = time.time()
                    optimizer = LGOptimizer(
                        dimension=dim,
                        objective_func=func,
                        population_size=50,
                        n_clusters=5,
                        max_iterations=100,
                        step_size=step_size,
                        verbose=False
                    )
                    _, best_fitness, info = optimizer.optimize()
                    run_time = info['time']
                    
                    results.append(best_fitness)
                    times.append(run_time)
                    
                    if (run + 1) % 5 == 0:
                        print(f"  步长 {step_size}: 运行 {run + 1}/{N_RUNS}")
                
                # 计算统计信息
                mean_fitness = np.mean(results)
                std_fitness = np.std(results)
                mean_time = np.mean(times)
                
                # 保存结果
                all_results.append({
                    'function': func_name,
                    'parameter': 'step_size',
                    'value': step_size,
                    'mean_fitness': mean_fitness,
                    'std_fitness': std_fitness,
                    'mean_time': mean_time
                })
                
                print(f"  步长 {step_size}: 平均适应度 = {mean_fitness:.6e}, 标准差 = {std_fitness:.6e}, 平均时间 = {mean_time:.2f}s")
    
    # 保存结果到CSV文件
    df = pd.DataFrame(all_results)
    csv_file = os.path.join(RESULTS_DIR, 'sensitivity_analysis_results.csv')
    df.to_csv(csv_file, index=False)
    print(f"\n结果保存到: {csv_file}")
    
    # 生成分析报告
    generate_analysis_report(df)

def generate_analysis_report(df):
    """生成参数敏感性分析报告"""
    report_file = os.path.join(RESULTS_DIR, 'sensitivity_analysis_report.md')
    
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("# 参数敏感性分析报告\n\n")
        f.write(f"生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"测试函数: {TEST_FUNCTIONS}\n")
        f.write(f"每个参数组合运行次数: {N_RUNS}\n\n")
        
        # 按函数和参数类型分组分析
        for func_name in df['function'].unique():
            f.write(f"## {func_name} 函数分析\n\n")
            
            for param in df['parameter'].unique():
                param_df = df[(df['function'] == func_name) & (df['parameter'] == param)]
                
                f.write(f"### {param} 参数分析\n\n")
                f.write("| 参数值 | 平均适应度 | 标准差 | 平均时间(s) |\n")
                f.write("|--------|------------|--------|------------|\n")
                
                for _, row in param_df.iterrows():
                    f.write(f"| {row['value']} | {row['mean_fitness']:.6e} | {row['std_fitness']:.6e} | {row['mean_time']:.2f} |\n")
                
                f.write("\n")
                
                # 找出最优参数值
                best_row = param_df.loc[param_df['mean_fitness'].idxmin()]
                f.write(f"**最优{param}值**: {best_row['value']} (平均适应度: {best_row['mean_fitness']:.6e})\n\n")
    
    print(f"分析报告生成到: {report_file}")

if __name__ == "__main__":
    run_sensitivity_analysis()
