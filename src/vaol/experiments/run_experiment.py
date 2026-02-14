"""
Main experiment runner for VAOL.
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

from vaol.config import FullConfig, LearnerConfig, load_config
from vaol.data.loaders import create_dataset_from_full_config
from vaol.data.base import TimeSeriesDataset
from vaol.eval.protocol import RunResult, run_online_evaluation
from vaol.eval.oracles import RollingOracle
from vaol.eval.detector_metrics import (
    evaluate_detector_performance,
    compute_segment_losses,
    compute_recovery_times,
    create_detector_summary_table
)
from vaol.experiments.plots import create_all_plots
from vaol.experiments.plots_v2 import create_v2_plots
from vaol.experiments.tables import create_summary_table
from vaol.losses.base import create_loss
from vaol.online.base import OnlineLearner, create_learner
from vaol.online.restart import RestartWrapper
from vaol.utils.seed import set_seed
from vaol.utils.logging import ExperimentLogger


def create_learner_from_config(
    config: LearnerConfig,
    d: int,
    loss,
    constraint_radius: float
) -> OnlineLearner:
    """
    Create online learner from configuration.
    
    Args:
        config: Learner configuration
        d: Feature dimension
        loss: Loss function
        constraint_radius: L2 ball radius
        
    Returns:
        Configured OnlineLearner
    """
    # Common kwargs
    kwargs = {
        'd': d,
        'loss': loss,
        'constraint_radius': constraint_radius,
        'name': config.name,
    }
    
    # Type-specific kwargs
    if config.type == 'ogd':
        kwargs['eta'] = config.eta0
    elif config.type == 'adagrad':
        kwargs['eta0'] = config.eta0
        kwargs['eps'] = config.eps
        kwargs['eta_min'] = config.eta_min
        kwargs['eta_max'] = config.eta_max
    elif config.type == 'rmsprop':
        kwargs['eta0'] = config.eta0
        kwargs['beta'] = config.beta
        kwargs['eps'] = config.eps
        kwargs['eta_min'] = config.eta_min
        kwargs['eta_max'] = config.eta_max
    elif config.type == 'va_omd':
        kwargs['eta0'] = config.eta0
        kwargs['alpha'] = config.alpha
        kwargs['eps'] = config.eps
        kwargs['eta_min'] = config.eta_min
        kwargs['eta_max'] = config.eta_max
        kwargs['rho'] = config.rho
        kwargs['volatility_mode'] = config.volatility_mode
    elif config.type == 'vs_adagrad':
        kwargs['eta0'] = config.eta0
        kwargs['eps'] = config.eps
        kwargs['eta_min'] = config.eta_min
        kwargs['eta_max'] = config.eta_max
        kwargs['alpha'] = config.alpha
        kwargs['rho'] = config.rho
        kwargs['gamma_min'] = config.gamma_min
        kwargs['gamma_max'] = config.gamma_max
        kwargs['volatility_mode'] = config.volatility_mode
    else:
        raise ValueError(f"Unknown learner type: {config.type}")
    
    # Create base learner
    learner = create_learner(config.type, **kwargs)
    
    # Optionally wrap with restart
    if config.use_restart:
        learner = RestartWrapper(
            learner=learner,
            detector_type=config.detector_type,
            detector_threshold=config.detector_threshold,
            detector_warmup=config.detector_warmup,
            persistence=config.detector_persistence,
            cooldown=config.detector_cooldown,
            signal=config.detector_signal,
            reset_weights=config.restart_weights,
            name=f"{config.name}_restart"
        )
    
    return learner


def run_experiment(config: FullConfig, output_dir: Path) -> List[RunResult]:
    """
    Run a complete experiment.
    
    Args:
        config: Full experiment configuration
        output_dir: Directory to save outputs
        
    Returns:
        List of RunResults for each learner
    """
    # Set seed
    set_seed(config.experiment.seed)
    
    # Create dataset
    print("Creating dataset...")
    dataset = create_dataset_from_full_config(config)
    print(f"  Dataset: T={dataset.T}, d={dataset.d}")
    
    # Create loss function
    loss = create_loss(
        config.evaluation.loss_type,
        delta=config.evaluation.huber_delta if config.evaluation.loss_type == 'huber' else None
    )
    
    # Compute oracle losses
    print("Computing oracle losses...")
    oracle = RollingOracle(
        d=dataset.d,
        window_size=config.evaluation.oracle_window,
        ridge_alpha=config.evaluation.oracle_ridge_alpha
    )
    oracle_losses = oracle.compute_losses(dataset, loss)
    
    # Run each learner
    results = []
    for learner_config in config.learners:
        print(f"Evaluating {learner_config.name}...")
        
        # Create learner
        learner = create_learner_from_config(
            config=learner_config,
            d=dataset.d,
            loss=loss,
            constraint_radius=config.model.constraint_radius
        )
        
        # Run evaluation
        result = run_online_evaluation(
            learner=learner,
            dataset=dataset,
            oracle_losses=oracle_losses,
            verbose=False
        )
        
        # Add oracle losses to DataFrame
        result.logs_df['oracle_loss'] = oracle_losses
        result.logs_df['regret'] = result.logs_df['loss'] - oracle_losses
        result.logs_df['cumulative_regret'] = result.logs_df['regret'].cumsum()
        
        print(f"  avg_loss={result.summary['average_loss']:.4f}, "
              f"regret_proxy={result.summary.get('regret_proxy', 0):.2f}")
        
        results.append(result)
        
        # Save learner logs
        log_path = output_dir / f"logs_{learner_config.name}.csv"
        result.logs_df.to_csv(log_path, index=False)
        
        # V5: Verify RMSProp has time-varying eta_t
        if learner_config.type == 'rmsprop':
            if 'eta' in result.logs_df.columns:
                eta_unique = result.logs_df['eta'].nunique()
                if eta_unique <= 10:
                    import warnings
                    warnings.warn(
                        f"RMSProp {learner_config.name} has only {eta_unique} unique eta values. "
                        f"Expected time-varying learning rate with many unique values."
                    )
    
    return results, dataset


def save_results(
    results: List[RunResult],
    dataset: TimeSeriesDataset,
    config: FullConfig,
    output_dir: Path
) -> None:
    """
    Save all experiment results.
    
    Args:
        results: List of run results
        dataset: Dataset used
        config: Configuration
        output_dir: Output directory
    """
    # Save summary JSON
    summary = {
        'experiment': config.experiment.name,
        'seed': config.experiment.seed,
        'dataset': {
            'type': config.data.type,
            'T': dataset.T,
            'd': dataset.d,
        },
        'learners': {}
    }
    
    for result in results:
        summary['learners'][result.learner_name] = result.summary
    
    # Add metadata if available
    if 'changepoints' in dataset.meta:
        summary['dataset']['changepoints'] = dataset.meta['changepoints']
    if 'n_regimes' in dataset.meta:
        summary['dataset']['n_regimes'] = dataset.meta['n_regimes']
    
    summary_path = output_dir / "summary.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    
    print(f"Summary saved to {summary_path}")


def main(config_path: Optional[str] = None) -> None:
    """
    Main entry point for experiments.
    
    Args:
        config_path: Path to config file (or None to use command line)
    """
    # Parse arguments
    if config_path is None:
        parser = argparse.ArgumentParser(description="Run VAOL experiment")
        parser.add_argument(
            "--config", "-c",
            type=str,
            required=True,
            help="Path to YAML config file"
        )
        parser.add_argument(
            "--output", "-o",
            type=str,
            default=None,
            help="Output directory (overrides config)"
        )
        parser.add_argument(
            "--seed", "-s",
            type=int,
            default=None,
            help="Random seed (overrides config)"
        )
        args = parser.parse_args()
        config_path = args.config
        output_override = args.output
        seed_override = args.seed
    else:
        output_override = None
        seed_override = None
    
    # Load config
    print(f"Loading config from {config_path}")
    config = load_config(config_path)
    
    # Override seed if provided
    if seed_override is not None:
        config.experiment.seed = seed_override
    
    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if output_override:
        output_dir = Path(output_override)
    else:
        output_dir = Path(config.experiment.output_dir) / config.experiment.name / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir}")
    
    # Run experiment
    with ExperimentLogger(output_dir, config.experiment.name) as logger:
        logger.info(f"Configuration: {config_path}")
        logger.info(f"Seed: {config.experiment.seed}")
        
        results, dataset = run_experiment(config, output_dir)
        
        # Save results
        save_results(results, dataset, config, output_dir)
        
        # Create plots
        if config.plots.generate_plots:
            logger.info("Generating plots...")
            create_all_plots(
                results=results,
                dataset=dataset,
                output_dir=output_dir,
                config=config.plots
            )
        
        # V2: Generate segment analysis and detector metrics
        has_changepoints = 'changepoints' in dataset.meta and dataset.meta['changepoints'] is not None
        if has_changepoints and (config.evaluation.compute_segment_metrics or 
                                  config.evaluation.compute_recovery_times or
                                  config.plots.plot_segment_losses or
                                  config.plots.plot_recovery_times or
                                  config.plots.plot_rolling_zoom):
            logger.info("Generating V2 analysis (segment metrics, detector performance)...")
            
            changepoints = dataset.meta['changepoints']
            
            # Compute detector metrics for learners with restart
            detector_results = []
            for result in results:
                if hasattr(result, 'detector_events') and result.detector_events:
                    metrics = evaluate_detector_performance(
                        detected_changepoints=result.detector_events,
                        true_changepoints=changepoints,
                        tolerance=config.evaluation.detection_tolerance,
                        T=dataset.T
                    )
                    detector_results.append({
                        'learner': result.learner_name,
                        **metrics
                    })
            
            # Save detector metrics table
            if detector_results:
                # Convert list of dicts to DataFrame
                detector_df = pd.DataFrame(detector_results)
                detector_table_path = output_dir / "detector_metrics.csv"
                detector_df.to_csv(detector_table_path, index=False)
                logger.info(f"Detector metrics saved to {detector_table_path}")
            
            # Compute segment losses
            segment_data = None
            if config.evaluation.compute_segment_metrics:
                segment_data = {}
                for result in results:
                    losses = result.logs_df['loss'].values
                    seg_losses, segments = compute_segment_losses(
                        losses=losses,
                        changepoints=changepoints,
                        T=dataset.T
                    )
                    segment_data[result.learner_name] = [
                        {
                            'start': seg[0],
                            'end': seg[1],
                            'mean_loss': seg_losses[i],
                            'std_loss': np.std(losses[seg[0]:seg[1]]) if seg[1] > seg[0] else 0.0
                        }
                        for i, seg in enumerate(segments)
                    ]
                
                segment_table_path = output_dir / "segment_loss_table.csv"
                # Convert to DataFrame and save
                seg_df = pd.DataFrame([
                    {
                        'learner': learner,
                        'segment': i,
                        'start': seg['start'],
                        'end': seg['end'],
                        'mean_loss': seg['mean_loss'],
                        'std_loss': seg['std_loss']
                    }
                    for learner, segments in segment_data.items()
                    for i, seg in enumerate(segments)
                ])
                seg_df.to_csv(segment_table_path, index=False)
                logger.info(f"Segment losses saved to {segment_table_path}")
            
            # Compute recovery times
            recovery_data = None
            if config.evaluation.compute_recovery_times:
                recovery_data = {}
                for result in results:
                    losses = result.logs_df['loss'].values
                    rec_times = compute_recovery_times(
                        losses=losses,
                        changepoints=changepoints,
                        window_before=50,
                        threshold_factor=1.5
                    )
                    recovery_data[result.learner_name] = rec_times
                
                recovery_table_path = output_dir / "recovery_time_table.csv"
                # Convert to DataFrame and save
                rec_df = pd.DataFrame([
                    {
                        'learner': learner,
                        'changepoint': cp,
                        'recovery_time': rt
                    }
                    for learner, cp_dict in recovery_data.items()
                    for cp, rt in cp_dict.items()
                ])
                rec_df.to_csv(recovery_table_path, index=False)
                logger.info(f"Recovery times saved to {recovery_table_path}")
            
            # Generate V2 plots
            if config.plots.generate_plots:
                create_v2_plots(
                    results=results,
                    dataset=dataset,
                    output_dir=output_dir,
                    config=config.plots
                )
        
        # Create summary table
        logger.info("Creating summary table...")
        table = create_summary_table(results)
        table_path = output_dir / "summary_table.csv"
        table.to_csv(table_path, index=False)
        print(f"Summary table saved to {table_path}")
        
        # Print table
        print("\n" + "="*60)
        print("SUMMARY")
        print("="*60)
        print(table.to_string(index=False))
    
    print(f"\nAll outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
