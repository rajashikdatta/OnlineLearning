"""Evaluation modules for VAOL."""

from vaol.eval.protocol import (
    RunResult,
    run_online_evaluation,
    evaluate_learner,
)
from vaol.eval.oracles import RollingOracle
from vaol.eval.rolling import RollingEvaluator
from vaol.eval.detector_metrics import (
    evaluate_detector_performance,
    compute_segment_losses,
    compute_recovery_times,
    create_detector_summary_table,
)

__all__ = [
    "RunResult",
    "run_online_evaluation",
    "evaluate_learner",
    "RollingOracle",
    "RollingEvaluator",
    "evaluate_detector_performance",
    "compute_segment_losses",
    "compute_recovery_times",
    "create_detector_summary_table",
]
