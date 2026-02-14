"""
Run multi-seed experiments for PATCH V6 final evaluation.
"""

import json
import subprocess
import sys
from pathlib import Path
import pandas as pd
import numpy as np

# Configuration
ENVS = ['piecewise_small', 'piecewise_medium', 'piecewise_large']
SEEDS = list(range(10))  # 0-9
METHODS = ['AdaGrad', 'VS-AdaGrad', 'OGD_eta0.05']

def run_experiment(config_path: str, seed: int) -> dict:
    """Run a single experiment with given seed."""
    cmd = [
        sys.executable, '-m', 'vaol.experiments.run_experiment',
        '--config', config_path,
        '--seed', str(seed)
    ]
    
    print(f"  Running seed {seed}...", end=' ', flush=True)
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"FAILED")
        print(result.stderr)
        return None
    
    print("OK")
    
    # Find the output directory (most recent)
    env_name = Path(config_path).stem
    outputs_dir = Path('outputs') / env_name
    
    # Get the most recent run
    run_dirs = sorted(outputs_dir.glob('*'), key=lambda p: p.stat().st_mtime, reverse=True)
    if not run_dirs:
        return None
    
    latest_run = run_dirs[0]
    
    # Load summary
    summary_path = latest_run / 'summary.json'
    if not summary_path.exists():
        return None
    
    with open(summary_path, 'r') as f:
        summary = json.load(f)
    
    return {
        'seed': seed,
        'env': env_name,
        'output_dir': str(latest_run),
        'results': summary
    }

def extract_method_results(results: dict, method_name: str) -> dict:
    """Extract metrics for a specific method."""
    # Results has structure: {'learners': {'learner_name': {...metrics...}}}
    learners = results.get('learners', {})
    for method_key, metrics in learners.items():
        if method_key == method_name or method_key.startswith(method_name):
            return metrics
    return None

def main():
    print("=" * 70)
    print("Multi-Seed Experiment Runner for PATCH V6")
    print("=" * 70)
    print(f"Environments: {ENVS}")
    print(f"Seeds: {SEEDS}")
    print(f"Methods: {METHODS}")
    print(f"Total runs: {len(ENVS) * len(SEEDS)} (3 methods tracked per run)")
    print("=" * 70)
    
    all_results = []
    
    for env in ENVS:
        print(f"\n{'='*70}")
        print(f"Environment: {env}")
        print(f"{'='*70}")
        
        config_path = f"configs/{env}.yaml"
        
        for seed in SEEDS:
            result = run_experiment(config_path, seed)
            if result:
                all_results.append(result)
    
    print(f"\n{'='*70}")
    print("Aggregating Results")
    print(f"{'='*70}")
    print(f"Total results collected: {len(all_results)}")
    
    # Debug: Check first result structure
    if all_results:
        print(f"Sample learners: {list(all_results[0]['results'].get('learners', {}).keys())}")
    
    # Create aggregated table
    aggregated_data = []
    
    for env in ENVS:
        env_results = [r for r in all_results if r['env'] == env]
        print(f"\nEnvironment: {env}, Seeds: {len(env_results)}")
        
        for method in METHODS:
            method_data = {
                'Environment': env,
                'Method': method,
            }
            
            # Extract metrics across seeds
            cumulative_losses = []
            regret_proxies = []
            recovery_times = []
            
            for result in env_results:
                metrics = extract_method_results(result['results'], method)
                if metrics:
                    cumulative_losses.append(metrics.get('cumulative_loss', np.nan))
                    regret_proxies.append(metrics.get('regret_proxy', np.nan))
                    recovery_times.append(metrics.get('mean_recovery_time', np.nan))
            
            print(f"  {method}: {len(cumulative_losses)} seeds found")
            
            if cumulative_losses:
                method_data['Cumulative Loss (mean)'] = np.mean(cumulative_losses)
                method_data['Cumulative Loss (std)'] = np.std(cumulative_losses)
                method_data['Regret Proxy (mean)'] = np.mean(regret_proxies)
                method_data['Regret Proxy (std)'] = np.std(regret_proxies)
                
                # Recovery time (if available)
                valid_recovery = [x for x in recovery_times if not np.isnan(x)]
                if valid_recovery:
                    method_data['Recovery Time (mean)'] = np.mean(valid_recovery)
                    method_data['Recovery Time (std)'] = np.std(valid_recovery)
                else:
                    method_data['Recovery Time (mean)'] = np.nan
                    method_data['Recovery Time (std)'] = np.nan
                
                method_data['N Seeds'] = len(cumulative_losses)
                
                aggregated_data.append(method_data)
    
    # Create DataFrame and save
    df = pd.DataFrame(aggregated_data)
    
    if df.empty:
        print("\n[!] WARNING: No data collected! Check method names in configs.")
        print("Available methods in first result:")
        if all_results:
            print(list(all_results[0]['results'].get('learners', {}).keys()))
        return
    
    # Sort by environment and method
    df = df.sort_values(['Environment', 'Method'])
    
    # Save to CSV
    output_path = Path('outputs') / 'aggregated_v6.csv'
    df.to_csv(output_path, index=False, float_format='%.4f')
    
    print(f"\nAggregated results saved to: {output_path}")
    print("\n" + "="*70)
    print("SUMMARY TABLE")
    print("="*70)
    print(df.to_string(index=False))
    print("="*70)
    
    # Create a nicely formatted table for paper
    paper_table = []
    for env in ENVS:
        env_df = df[df['Environment'] == env]
        for _, row in env_df.iterrows():
            paper_table.append({
                'Environment': row['Environment'].replace('piecewise_', '').title(),
                'Method': row['Method'],
                'Cumulative Loss': f"{row['Cumulative Loss (mean)']:.2f} ± {row['Cumulative Loss (std)']:.2f}",
                'Regret Proxy': f"{row['Regret Proxy (mean)']:.2f} ± {row['Regret Proxy (std)']:.2f}",
                'Recovery Time': f"{row['Recovery Time (mean)']:.2f} ± {row['Recovery Time (std)']:.2f}" if not np.isnan(row['Recovery Time (mean)']) else 'N/A'
            })
    
    paper_df = pd.DataFrame(paper_table)
    paper_path = Path('outputs') / 'aggregated_v6_paper.csv'
    paper_df.to_csv(paper_path, index=False)
    
    print(f"\nPaper-ready table saved to: {paper_path}")
    print("\n" + "="*70)
    print("PAPER TABLE (LaTeX-friendly format)")
    print("="*70)
    print(paper_df.to_string(index=False))
    print("="*70)
    
    print("\n[OK] All experiments completed!")

if __name__ == '__main__':
    main()
