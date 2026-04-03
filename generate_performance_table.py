import json
import numpy as np
from scipy import stats

def calculate_statistics(data):
    """计算统计指标"""
    results = []
    algorithms = ['LGO', 'GA', 'PSO', 'SA']
    
    for func_name, func_data in data.items():
        func_results = {'Function': func_name}
        
        # 计算每个算法的统计指标
        algorithm_stats = {}
        for algo in algorithms:
            values = np.array(func_data['results'][algo])
            best_value = np.min(values)
            mean_value = np.mean(values)
            std_dev = np.std(values)
            
            algorithm_stats[algo] = {
                'BestValue': best_value,
                'MeanValue': mean_value,
                'StdDev': std_dev
            }
        
        # 根据平均值进行排名（越小越好）
        mean_values = {algo: stats['MeanValue'] for algo, stats in algorithm_stats.items()}
        sorted_algos = sorted(mean_values.items(), key=lambda x: x[1])
        ranks = {algo: rank + 1 for rank, (algo, _) in enumerate(sorted_algos)}
        
        # 为每个算法添加排名
        for algo in algorithms:
            algorithm_stats[algo]['Rank'] = ranks[algo]
        
        # 按排名排序算法
        sorted_by_rank = sorted(algorithm_stats.items(), key=lambda x: x[1]['Rank'])
        
        # 添加到结果中
        for algo, stats in sorted_by_rank:
            results.append({
                'Function': func_name,
                'Algorithm': algo,
                'BestValue': stats['BestValue'],
                'MeanValue': stats['MeanValue'],
                'StdDev': stats['StdDev'],
                'Rank': stats['Rank']
            })
    
    return results

def format_number(num):
    """格式化数字显示"""
    if num == 0:
        return "0.00e+00"
    
    abs_num = abs(num)
    
    if abs_num < 1e-10:
        return f"{num:.2e}"
    elif abs_num < 1e-5:
        return f"{num:.2e}"
    elif abs_num < 1:
        return f"{num:.4f}"
    elif abs_num < 1000:
        return f"{num:.2f}"
    elif abs_num < 1e6:
        return f"{num:.2f}"
    elif abs_num < 1e9:
        return f"{num/1e6:.2f}e+06"
    elif abs_num < 1e12:
        return f"{num/1e9:.2f}e+09"
    elif abs_num < 1e15:
        return f"{num/1e12:.2f}e+12"
    else:
        return f"{num/1e15:.2f}e+15"

def generate_latex_table(results):
    """生成LaTeX表格"""
    latex_lines = []
    
    latex_lines.append("\\begin{table}")
    latex_lines.append("\\caption{Performance Comparison on All Test Functions}")
    latex_lines.append("\\label{tab:all-performance}")
    latex_lines.append("\\begin{tabular}{|l|l|c|c|c|c|}")
    latex_lines.append("\\hline")
    latex_lines.append("Function & Algorithm & Best Value & Mean Value & Std Dev & Rank \\\\")
    latex_lines.append("\\hline")
    
    current_function = None
    for i, result in enumerate(results):
        if result['Function'] != current_function:
            if current_function is not None:
                latex_lines.append("\\hline")
            current_function = result['Function']
        
        function_name = result['Function'] if i == 0 or results[i-1]['Function'] != result['Function'] else ""
        
        latex_lines.append(f"{function_name} & {result['Algorithm']} & {format_number(result['BestValue'])} & "
                          f"{format_number(result['MeanValue'])} & {format_number(result['StdDev'])} & {result['Rank']} \\\\")
    
    latex_lines.append("\\hline")
    latex_lines.append("\\end{tabular}")
    latex_lines.append("\\end{table}")
    
    return '\n'.join(latex_lines)

def generate_markdown_table(results):
    """生成Markdown表格"""
    markdown_lines = []
    
    markdown_lines.append("| Function | Algorithm | Best Value | Mean Value | Std Dev | Rank |")
    markdown_lines.append("|----------|-----------|------------|------------|---------|------|")
    
    for result in results:
        markdown_lines.append(f"| {result['Function']} | {result['Algorithm']} | "
                            f"{format_number(result['BestValue'])} | {format_number(result['MeanValue'])} | "
                            f"{format_number(result['StdDev'])} | {result['Rank']} |")
    
    return '\n'.join(markdown_lines)

def generate_console_table(results):
    """生成控制台显示的表格"""
    print("\n" + "="*120)
    print("Performance Comparison on All Test Functions")
    print("="*120)
    
    # 表头
    print(f"{'Function':<10} {'Algorithm':<10} {'Best Value':<20} {'Mean Value':<20} {'Std Dev':<20} {'Rank':<5}")
    print("-" * 120)
    
    for result in results:
        print(f"{result['Function']:<10} {result['Algorithm']:<10} "
              f"{format_number(result['BestValue']):<20} {format_number(result['MeanValue']):<20} "
              f"{format_number(result['StdDev']):<20} {result['Rank']:<5}")
    
    print("="*120 + "\n")

def main():
    # 读取JSON文件
    with open('results/standard_functions_results.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 计算统计指标
    results = calculate_statistics(data)
    
    # 生成控制台表格
    generate_console_table(results)
    
    # 生成LaTeX表格
    latex_table = generate_latex_table(results)
    
    # 保存LaTeX表格到文件
    with open('performance_table.tex', 'w', encoding='utf-8') as f:
        f.write(latex_table)
    print("LaTeX表格已保存到: performance_table.tex")
    
    # 生成Markdown表格
    markdown_table = generate_markdown_table(results)
    
    # 保存Markdown表格到文件
    with open('performance_table.md', 'w', encoding='utf-8') as f:
        f.write(markdown_table)
    print("Markdown表格已保存到: performance_table.md")
    
    # 统计LGO的排名情况
    lgo_ranks = [r['Rank'] for r in results if r['Algorithm'] == 'LGO']
    print(f"\nLGO算法排名统计:")
    print(f"  - 第1名次数: {lgo_ranks.count(1)}")
    print(f"  - 第2名次数: {lgo_ranks.count(2)}")
    print(f"  - 第3名次数: {lgo_ranks.count(3)}")
    print(f"  - 第4名次数: {lgo_ranks.count(4)}")
    print(f"  - 平均排名: {np.mean(lgo_ranks):.2f}")

if __name__ == "__main__":
    main()
