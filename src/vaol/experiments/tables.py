"""
Table generation for VAOL experiments.
"""

from typing import List, Dict, Any

import pandas as pd

from vaol.eval.protocol import RunResult


def create_summary_table(results: List[RunResult]) -> pd.DataFrame:
    """
    Create summary table with metrics for all methods.
    
    Args:
        results: List of run results
        
    Returns:
        DataFrame with summary metrics
    """
    rows = []
    
    for result in results:
        row = {
            'Method': result.learner_name,
            'Cumulative Loss': result.summary.get('cumulative_loss', 0),
            'Average Loss': result.summary.get('average_loss', 0),
            'Loss Std': result.summary.get('loss_std', 0),
            'Regret Proxy': result.summary.get('regret_proxy', 0),
            'Avg Regret': result.summary.get('avg_regret', 0),
            '# Restarts': result.n_restarts,
            'Runtime (s)': result.runtime_sec,
        }
        rows.append(row)
    
    df = pd.DataFrame(rows)
    
    # Round numerical columns
    numeric_cols = ['Cumulative Loss', 'Average Loss', 'Loss Std', 
                    'Regret Proxy', 'Avg Regret', 'Runtime (s)']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = df[col].round(4)
    
    return df


def create_latex_table(
    results: List[RunResult],
    caption: str = "Summary of experimental results",
    label: str = "tab:results"
) -> str:
    """
    Create LaTeX table for paper.
    
    Args:
        results: List of run results
        caption: Table caption
        label: LaTeX label
        
    Returns:
        LaTeX table string
    """
    df = create_summary_table(results)
    
    # Select columns for paper
    cols = ['Method', 'Average Loss', 'Regret Proxy', '# Restarts']
    df_paper = df[cols].copy()
    
    # Format numbers
    df_paper['Average Loss'] = df_paper['Average Loss'].apply(lambda x: f"{x:.4f}")
    df_paper['Regret Proxy'] = df_paper['Regret Proxy'].apply(lambda x: f"{x:.2f}")
    
    # Generate LaTeX
    latex = df_paper.to_latex(
        index=False,
        escape=False,
        column_format='l' + 'c' * (len(cols) - 1)
    )
    
    # Add caption and label
    latex = (
        f"\\begin{{table}}[htbp]\n"
        f"\\centering\n"
        f"\\caption{{{caption}}}\n"
        f"\\label{{{label}}}\n"
        f"{latex}"
        f"\\end{{table}}"
    )
    
    return latex


def create_per_regime_table(
    results: List[RunResult],
    n_regimes: int
) -> pd.DataFrame:
    """
    Create table with metrics broken down by regime.
    
    Args:
        results: List of run results
        n_regimes: Number of regimes
        
    Returns:
        DataFrame with per-regime metrics
    """
    rows = []
    
    for result in results:
        row = {'Method': result.learner_name}
        
        for k in range(n_regimes):
            key = f'regime_{k}_avg_loss'
            if key in result.summary:
                row[f'Regime {k} Loss'] = result.summary[key]
        
        rows.append(row)
    
    df = pd.DataFrame(rows)
    
    # Round
    for col in df.columns:
        if col != 'Method':
            df[col] = df[col].round(4)
    
    return df


def create_comparison_table(
    results_dict: Dict[str, List[RunResult]]
) -> pd.DataFrame:
    """
    Create comparison table across multiple experiments/datasets.
    
    Args:
        results_dict: Dict mapping experiment name -> results list
        
    Returns:
        DataFrame comparing methods across experiments
    """
    # Get all method names
    all_methods = set()
    for results in results_dict.values():
        for r in results:
            all_methods.add(r.learner_name)
    
    # Build table
    rows = []
    for method in sorted(all_methods):
        row = {'Method': method}
        
        for exp_name, results in results_dict.items():
            # Find this method in results
            for r in results:
                if r.learner_name == method:
                    row[f'{exp_name}_AvgLoss'] = r.summary.get('average_loss', None)
                    row[f'{exp_name}_Regret'] = r.summary.get('regret_proxy', None)
                    break
        
        rows.append(row)
    
    df = pd.DataFrame(rows)
    
    # Round
    for col in df.columns:
        if col != 'Method':
            df[col] = df[col].round(4)
    
    return df


def format_table_markdown(df: pd.DataFrame) -> str:
    """
    Format DataFrame as Markdown table.
    
    Args:
        df: DataFrame to format
        
    Returns:
        Markdown table string
    """
    return df.to_markdown(index=False)


def highlight_best(df: pd.DataFrame, metric_cols: List[str], lower_is_better: bool = True) -> pd.DataFrame:
    """
    Create styled DataFrame with best values highlighted.
    
    Args:
        df: DataFrame
        metric_cols: Columns containing metrics to highlight
        lower_is_better: If True, lower values are better
        
    Returns:
        Styled DataFrame (for Jupyter display)
    """
    def highlight_min(s):
        if s.name in metric_cols:
            if lower_is_better:
                is_best = s == s.min()
            else:
                is_best = s == s.max()
            return ['font-weight: bold' if v else '' for v in is_best]
        return ['' for _ in s]
    
    return df.style.apply(highlight_min)
