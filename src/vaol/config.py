"""
Configuration dataclasses and YAML loader for VAOL experiments.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml


@dataclass
class ExperimentConfig:
    """Top-level experiment configuration."""
    name: str = "experiment"
    seed: int = 42
    output_dir: str = "outputs"


@dataclass
class SyntheticDataConfig:
    """Configuration for synthetic data generation."""
    type: str = "piecewise"  # "piecewise", "smooth", "volatility_shock"
    T: int = 5000
    p: int = 5  # AR order
    noise_std: float = 0.1
    
    # Piecewise specific
    n_regimes: int = 5
    changepoints: Optional[List[int]] = None  # Auto-computed if None
    regime_coef_scale: float = 0.5
    regime_noise_stds: Optional[List[float]] = None
    drift_strength: float = 1.0  # Multiplier for coefficient changes (V3)
    sigma_shock: float = 1.0  # Multiplier for noise std changes (V3)
    
    # Smooth drift specific
    coef_drift_std: float = 0.001
    coef_bounds: Optional[tuple] = None  # (min, max) for stability
    
    # Volatility shock specific
    shock_times: Optional[List[int]] = None
    shock_multipliers: Optional[List[float]] = None


@dataclass
class RealDataConfig:
    """Configuration for real data loading."""
    source: str = "temperature"  # "temperature", "finance", "custom"
    path: Optional[str] = None
    date_col: str = "date"
    value_col: str = "value"
    standardize: bool = True
    handle_missing: str = "ffill"  # "ffill", "drop"


@dataclass
class DataConfig:
    """Data configuration wrapper."""
    type: str = "synthetic"  # "synthetic" or "real"
    synthetic: SyntheticDataConfig = field(default_factory=SyntheticDataConfig)
    real: RealDataConfig = field(default_factory=RealDataConfig)


@dataclass
class ModelConfig:
    """Model/feature configuration."""
    p: int = 5  # Lag order
    include_intercept: bool = True
    constraint_radius: float = 10.0  # L2 ball radius R


@dataclass
class LearnerConfig:
    """Configuration for an online learner."""
    name: str = "ogd"
    type: str = "ogd"  # "ogd", "adagrad", "rmsprop", "va_omd", "vs_adagrad"
    
    # Common parameters
    eta0: float = 0.1  # Base learning rate
    eps: float = 1e-8  # Numerical stability
    eta_min: float = 1e-4  # Minimum learning rate (for clipping)
    eta_max: Optional[float] = None  # Maximum learning rate (default: eta0)
    
    # AdaGrad/RMSProp specific
    beta: float = 0.9  # Decay for RMSProp
    
    # VA-OMD/VS-AdaGrad specific
    alpha: float = 0.1  # EMA decay for volatility
    rho: float = 0.995  # Discount factor for cumulative volatility
    volatility_mode: str = "residual"  # "residual" or "gradient"
    
    # VS-AdaGrad specific
    gamma_min: float = 0.1  # Minimum global multiplier
    gamma_max: float = 2.0  # Maximum global multiplier
    
    # Restart/detector settings
    use_restart: bool = False
    detector_type: str = "page_hinkley"  # "page_hinkley", "cusum"
    detector_threshold: float = 50.0
    detector_warmup: int = 30
    detector_persistence: int = 5  # V4: consecutive steps above threshold
    detector_cooldown: int = 200  # V4: steps to wait after trigger
    restart_weights: bool = False
    detector_signal: str = "residual"  # "residual" or "loss"


@dataclass
class EvaluationConfig:
    """Evaluation protocol configuration."""
    oracle_window: int = 100  # Rolling window for oracle
    oracle_ridge_alpha: float = 0.01  # Ridge regularization
    compute_regret: bool = True
    loss_type: str = "square"  # "square" or "huber"
    huber_delta: float = 1.0
    
    # V2: Detector and segment analysis
    compute_segment_metrics: bool = False
    compute_recovery_times: bool = False
    recovery_threshold: float = 0.1  # Max loss increase for recovery
    detection_tolerance: int = 50  # Max delay for matching detections to CPs


@dataclass
class PlotConfig:
    """Plot generation configuration."""
    generate_plots: bool = True
    save_pdf: bool = True
    save_png: bool = True
    figsize: tuple = (10, 6)
    dpi: int = 150
    style: str = "seaborn-v0_8-whitegrid"
    
    # V2: Segment and detector plots
    plot_segment_losses: bool = False
    plot_recovery_times: bool = False
    plot_rolling_zoom: bool = False
    rolling_zoom_window: int = 200  # Window around each changepoint


@dataclass
class FullConfig:
    """Complete experiment configuration."""
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    learners: List[LearnerConfig] = field(default_factory=list)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    plots: PlotConfig = field(default_factory=PlotConfig)


def _dict_to_dataclass(cls, data: Dict[str, Any]) -> Any:
    """Recursively convert dict to dataclass."""
    if data is None:
        return cls()
    
    fieldtypes = {f.name: f.type for f in cls.__dataclass_fields__.values()}
    kwargs = {}
    
    for key, value in data.items():
        if key in fieldtypes:
            field_type = fieldtypes[key]
            # Handle nested dataclasses
            if hasattr(field_type, '__dataclass_fields__'):
                kwargs[key] = _dict_to_dataclass(field_type, value)
            elif isinstance(value, dict) and key in ['synthetic', 'real']:
                # Special handling for nested configs
                if key == 'synthetic':
                    kwargs[key] = _dict_to_dataclass(SyntheticDataConfig, value)
                elif key == 'real':
                    kwargs[key] = _dict_to_dataclass(RealDataConfig, value)
            else:
                kwargs[key] = value
    
    return cls(**kwargs)


def load_config(config_path: Union[str, Path]) -> FullConfig:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to YAML config file
        
    Returns:
        FullConfig object with all settings
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        raw = yaml.safe_load(f)
    
    # Parse each section
    config = FullConfig()
    
    if 'experiment' in raw:
        config.experiment = _dict_to_dataclass(ExperimentConfig, raw['experiment'])
    
    if 'data' in raw:
        data_raw = raw['data']
        config.data = DataConfig(
            type=data_raw.get('type', 'synthetic'),
            synthetic=_dict_to_dataclass(
                SyntheticDataConfig, 
                data_raw.get('synthetic', {})
            ),
            real=_dict_to_dataclass(
                RealDataConfig,
                data_raw.get('real', data_raw if data_raw.get('type') == 'real' else {})
            )
        )
    
    if 'model' in raw:
        config.model = _dict_to_dataclass(ModelConfig, raw['model'])
    
    if 'learners' in raw:
        config.learners = [
            _dict_to_dataclass(LearnerConfig, lc) for lc in raw['learners']
        ]
    else:
        # Default learners
        config.learners = [LearnerConfig(name="ogd", type="ogd")]
    
    if 'evaluation' in raw:
        config.evaluation = _dict_to_dataclass(EvaluationConfig, raw['evaluation'])
    
    if 'plots' in raw:
        config.plots = _dict_to_dataclass(PlotConfig, raw['plots'])
    
    return config


def save_config(config: FullConfig, path: Union[str, Path]) -> None:
    """Save configuration to YAML file."""
    from dataclasses import asdict
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(path, 'w') as f:
        yaml.dump(asdict(config), f, default_flow_style=False, sort_keys=False)
