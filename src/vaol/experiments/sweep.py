"""
Hyperparameter sweep for VAOL experiments.
"""

import argparse
import itertools
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

try:
    from joblib import Parallel, delayed
    HAS_JOBLIB = True
except ImportError:
    HAS_JOBLIB = False

from vaol.config import FullConfig, LearnerConfig, load_config
from vaol.data.loaders import create_dataset_from_full_config
from vaol.eval.protocol import run_online_evaluation
from vaol.eval.oracles import RollingOracle
from vaol.losses.base import create_loss
from vaol.experiments.run_experiment import create_learner_from_config
from vaol.utils.seed import set_seed


@dataclass
class SweepResult:
    """Result from a single sweep configuration."""
    params: Dict[str, Any]
    avg_loss: float
    cumulative_loss: float
    regret_proxy: float
    runtime: float


def run_single_config(
    base_config: FullConfig,
    learner_params: Dict[str, Any],
    dataset_cache: tuple,
    oracle_losses: np.ndarray,
    loss
) -> SweepResult:
    """
    Run a single hyperparameter configuration.
    
    Args:
        base_config: Base configuration
        learner_params: Parameters to override
        dataset_cache: Cached (dataset,) tuple
        oracle_losses: Pre-computed oracle losses
        loss: Loss function
        
    Returns:
        SweepResult
    """
    dataset = dataset_cache[0]
    
    # Create learner config with overridden params
    learner_config = LearnerConfig(
        name="sweep_learner",
        type=learner_params.get('type', 'va_omd'),
        eta0=learner_params.get('eta0', 0.1),
        alpha=learner_params.get('alpha', 0.1),
        eps=learner_params.get('eps', 1e-8),
        beta=learner_params.get('beta', 0.9),
        volatility_mode=learner_params.get('volatility_mode', 'residual'),
        use_restart=learner_params.get('use_restart', False),
        detector_type=learner_params.get('detector_type', 'page_hinkley'),
        detector_threshold=learner_params.get('detector_threshold', 50.0),
        detector_warmup=learner_params.get('detector_warmup', 30),
    )
    
    # Create learner
    learner = create_learner_from_config(
        config=learner_config,
        d=dataset.d,
        loss=loss,
        constraint_radius=base_config.model.constraint_radius
    )
    
    # Run evaluation
    result = run_online_evaluation(
        learner=learner,
        dataset=dataset,
        oracle_losses=oracle_losses,
        verbose=False
    )
    
    return SweepResult(
        params=learner_params,
        avg_loss=result.summary['average_loss'],
        cumulative_loss=result.summary['cumulative_loss'],
        regret_proxy=result.summary.get('regret_proxy', 0.0),
        runtime=result.runtime_sec
    )


def generate_grid(param_grid: Dict[str, List[Any]]) -> List[Dict[str, Any]]:
    """
    Generate all combinations from parameter grid.
    
    Args:
        param_grid: Dict mapping param name -> list of values
        
    Returns:
        List of parameter dicts
    """
    keys = list(param_grid.keys())
    values = list(param_grid.values())
    
    configs = []
    for combo in itertools.product(*values):
        config = dict(zip(keys, combo))
        configs.append(config)
    
    return configs


def run_sweep(
    config_path: str,
    param_grid: Optional[Dict[str, List[Any]]] = None,
    n_jobs: int = 1,
    output_dir: Optional[str] = None
) -> pd.DataFrame:
    """
    Run hyperparameter sweep.
    
    Args:
        config_path: Path to base config file
        param_grid: Parameter grid. If None, uses default grid.
        n_jobs: Number of parallel jobs (requires joblib)
        output_dir: Directory to save results
        
    Returns:
        DataFrame with sweep results
    """
    # Load base config
    config = load_config(config_path)
    
    # Set seed
    set_seed(config.experiment.seed)
    
    # Default parameter grid
    if param_grid is None:
        param_grid = {
            'type': ['va_omd'],
            'eta0': [0.01, 0.05, 0.1, 0.2],
            'alpha': [0.05, 0.1, 0.2, 0.5],
            'volatility_mode': ['residual', 'gradient'],
        }
    
    # Generate configurations
    configs = generate_grid(param_grid)
    print(f"Running sweep with {len(configs)} configurations")
    
    # Create dataset (once)
    print("Creating dataset...")
    dataset = create_dataset_from_full_config(config)
    dataset_cache = (dataset,)
    
    # Create loss
    loss = create_loss(
        config.evaluation.loss_type,
        delta=config.evaluation.huber_delta if config.evaluation.loss_type == 'huber' else None
    )
    
    # Compute oracle losses (once)
    print("Computing oracle losses...")
    oracle = RollingOracle(
        d=dataset.d,
        window_size=config.evaluation.oracle_window,
        ridge_alpha=config.evaluation.oracle_ridge_alpha
    )
    oracle_losses = oracle.compute_losses(dataset, loss)
    
    # Run sweep
    print("Running sweep...")
    if n_jobs > 1 and HAS_JOBLIB:
        results = Parallel(n_jobs=n_jobs)(
            delayed(run_single_config)(
                config, params, dataset_cache, oracle_losses, loss
            )
            for params in configs
        )
    else:
        results = []
        for i, params in enumerate(configs):
            if (i + 1) % 10 == 0:
                print(f"  Configuration {i+1}/{len(configs)}")
            result = run_single_config(
                config, params, dataset_cache, oracle_losses, loss
            )
            results.append(result)
    
    # Convert to DataFrame
    rows = []
    for r in results:
        row = r.params.copy()
        row['avg_loss'] = r.avg_loss
        row['cumulative_loss'] = r.cumulative_loss
        row['regret_proxy'] = r.regret_proxy
        row['runtime'] = r.runtime
        rows.append(row)
    
    df = pd.DataFrame(rows)
    
    # Sort by average loss
    df = df.sort_values('avg_loss')
    
    # Save results
    if output_dir:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = output_path / f"sweep_results_{timestamp}.csv"
        df.to_csv(csv_path, index=False)
        print(f"Results saved to {csv_path}")
        
        # Save best config
        best = df.iloc[0].to_dict()
        best_path = output_path / f"best_config_{timestamp}.json"
        with open(best_path, 'w') as f:
            json.dump(best, f, indent=2)
        print(f"Best config saved to {best_path}")
    
    return df


def run_multi_seed_sweep(
    config_path: str,
    seeds: List[int] = list(range(10)),
    output_dir: Optional[str] = None
) -> pd.DataFrame:
    """
    Run experiment across multiple seeds and compute mean±std.
    
    Args:
        config_path: Path to config file
        seeds: List of seeds to run
        output_dir: Output directory for results
        
    Returns:
        DataFrame with aggregated metrics (mean, std) per method
    """
    print(f"Running multi-seed sweep with {len(seeds)} seeds...")
    print(f"Seeds: {seeds}")
    
    # Load base config
    config = load_config(config_path)
    
    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if output_dir:
        out_path = Path(output_dir)
    else:
        out_path = Path(config.experiment.output_dir) / f"{config.experiment.name}_multiseed" / timestamp
    out_path.mkdir(parents=True, exist_ok=True)
    
    # Store all results
    all_results = []
    
    for seed in seeds:
        print(f"\n{'='*60}")
        print(f"Running seed {seed}...")
        print(f"{'='*60}")
        
        # Update seed in config
        config.experiment.seed = seed
        set_seed(seed)
        
        # Create dataset
        dataset = create_dataset_from_full_config(config)
        
        # Create loss function
        loss = create_loss(
            config.evaluation.loss_type,
            delta=config.evaluation.huber_delta if config.evaluation.loss_type == 'huber' else None
        )
        
        # Compute oracle losses
        oracle = RollingOracle(
            d=dataset.d,
            window_size=config.evaluation.oracle_window,
            ridge_alpha=config.evaluation.oracle_ridge_alpha
        )
        oracle_losses = oracle.compute_losses(dataset, loss)
        
        # Run each learner
        for learner_config in config.learners:
            print(f"  Evaluating {learner_config.name}...")
            
            learner = create_learner_from_config(
                config=learner_config,
                d=dataset.d,
                loss=loss,
                constraint_radius=config.model.constraint_radius
            )
            
            result = run_online_evaluation(
                learner=learner,
                dataset=dataset,
                oracle_losses=oracle_losses,
                verbose=False
            )
            
            # Store result
            all_results.append({
                'seed': seed,
                'method': result.learner_name,
                'env': config.experiment.name,
                'cumulative_loss': result.summary['cumulative_loss'],
                'average_loss': result.summary['average_loss'],
                'regret_proxy': result.summary.get('regret_proxy', 0),
                'n_restarts': result.n_restarts,
                'runtime_sec': result.runtime_sec,
            })
    
    # Convert to DataFrame
    df = pd.DataFrame(all_results)
    
    # Compute mean±std across seeds
    agg_df = df.groupby(['method', 'env']).agg({
        'cumulative_loss': ['mean', 'std'],
        'average_loss': ['mean', 'std'],
        'regret_proxy': ['mean', 'std'],
        'n_restarts': ['mean', 'std'],
        'runtime_sec': ['mean', 'std'],
    }).reset_index()
    
    # Flatten column names
    agg_df.columns = ['_'.join(col).strip('_') for col in agg_df.columns.values]
    
    # Save results
    df.to_csv(out_path / 'all_runs.csv', index=False)
    agg_df.to_csv(out_path / 'aggregated.csv', index=False)
    
    print(f"\n{'='*60}")
    print("Multi-seed sweep complete!")
    print(f"Results saved to: {out_path}")
    print(f"{'='*60}\n")
    
    # Print aggregated table
    print("\nAggregated Results (mean±std):")
    print(agg_df.to_string(index=False))
    
    return agg_df


def main():
    """Command-line interface for sweep."""
    parser = argparse.ArgumentParser(description="Run hyperparameter sweep")
    parser.add_argument(
        "--config", "-c",
        type=str,
        required=True,
        help="Path to base config file"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="outputs/sweeps",
        help="Output directory"
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=['param', 'multiseed'],
        default='param',
        help="Sweep mode: 'param' for parameter grid, 'multiseed' for seed sweep"
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="0,1,2,3,4,5,6,7,8,9",
        help="Comma-separated seed values for multiseed mode"
    )
    parser.add_argument(
        "--n-jobs", "-j",
        type=int,
        default=1,
        help="Number of parallel jobs (param mode only)"
    )
    parser.add_argument(
        "--eta0",
        type=str,
        default="0.01,0.05,0.1,0.2",
        help="Comma-separated eta0 values (param mode only)"
    )
    parser.add_argument(
        "--alpha",
        type=str,
        default="0.05,0.1,0.2,0.5",
        help="Comma-separated alpha values (param mode only)"
    )
    
    args = parser.parse_args()
    
    if args.mode == 'multiseed':
        # Multi-seed sweep
        seeds = [int(x) for x in args.seeds.split(',')]
        df = run_multi_seed_sweep(
            config_path=args.config,
            seeds=seeds,
            output_dir=args.output
        )
    else:
        # Parameter grid sweep
        # Parse parameter lists
        eta0_values = [float(x) for x in args.eta0.split(',')]
        alpha_values = [float(x) for x in args.alpha.split(',')]
        
        param_grid = {
            'type': ['va_omd'],
            'eta0': eta0_values,
            'alpha': alpha_values,
            'volatility_mode': ['residual', 'gradient'],
        }
        
        # Run sweep
        df = run_sweep(
            config_path=args.config,
            param_grid=param_grid,
            n_jobs=args.n_jobs,
            output_dir=args.output
        )
        
        # Print top results
        print("\nTop 10 configurations:")
        print(df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
