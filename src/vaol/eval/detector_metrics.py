"""
Detector evaluation metrics for changepoint detection.
"""

from typing import List, Dict, Tuple

import numpy as np


def evaluate_detector_performance(
    detected_changepoints: List[int],
    true_changepoints: List[int],
    tolerance: int = 50,
    T: int = None
) -> Dict[str, float]:
    """
    Evaluate drift detector performance against known changepoints.
    
    Computes precision, recall, mean delay, and false alarm rate.
    
    A detection is considered correct if it occurs within `tolerance` steps
    after a true changepoint.
    
    Args:
        detected_changepoints: List of time steps where drift was detected
        true_changepoints: List of true changepoint times
        tolerance: Maximum delay (in steps) to count as successful detection
        T: Total number of time steps (for false alarm rate)
        
    Returns:
        Dictionary with metrics:
            - precision: fraction of detections that are true positives
            - recall: fraction of true changepoints detected
            - mean_delay: average delay of successful detections
            - false_alarms: number of false positive detections
            - n_detected: total number of detections
            - n_true: total number of true changepoints
    """
    if not true_changepoints:
        # No true changepoints
        return {
            'precision': 0.0 if detected_changepoints else 1.0,
            'recall': 1.0,
            'mean_delay': 0.0,
            'false_alarms': len(detected_changepoints),
            'n_detected': len(detected_changepoints),
            'n_true': 0
        }
    
    true_cps = np.array(sorted(true_changepoints))
    detected_cps = np.array(sorted(detected_changepoints)) if detected_changepoints else np.array([])
    
    # Match detections to true changepoints
    true_positives = 0
    delays = []
    matched_true = set()
    matched_detected = set()
    
    for det_cp in detected_cps:
        # Find closest true changepoint that comes before or at detection
        candidates = true_cps[true_cps <= det_cp]
        if len(candidates) > 0:
            closest_true = candidates[-1]  # Most recent true cp before detection
            delay = det_cp - closest_true
            
            # Check if within tolerance and not already matched
            if delay <= tolerance and closest_true not in matched_true:
                true_positives += 1
                delays.append(delay)
                matched_true.add(closest_true)
                matched_detected.add(det_cp)
    
    # Compute metrics
    n_detected = len(detected_cps)
    n_true = len(true_cps)
    
    precision = true_positives / n_detected if n_detected > 0 else 0.0
    recall = true_positives / n_true if n_true > 0 else 0.0
    mean_delay = np.mean(delays) if delays else 0.0
    false_alarms = n_detected - true_positives
    
    return {
        'precision': float(precision),
        'recall': float(recall),
        'mean_delay': float(mean_delay),
        'false_alarms': int(false_alarms),
        'n_detected': int(n_detected),
        'n_true': int(n_true)
    }


def compute_segment_losses(
    losses: np.ndarray,
    changepoints: List[int],
    T: int = None
) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    """
    Compute average loss per segment defined by changepoints.
    
    Args:
        losses: Array of per-step losses, shape (T,)
        changepoints: List of changepoint times
        T: Total length (if None, use len(losses))
        
    Returns:
        segment_losses: Array of average loss per segment
        segments: List of (start, end) tuples for each segment
    """
    if T is None:
        T = len(losses)
    
    # Define segment boundaries
    boundaries = [0] + sorted(changepoints) + [T]
    segments = [(boundaries[i], boundaries[i+1]) for i in range(len(boundaries)-1)]
    
    # Compute average loss per segment
    segment_losses = []
    for start, end in segments:
        if end > start:
            seg_loss = np.mean(losses[start:end])
            segment_losses.append(seg_loss)
        else:
            segment_losses.append(0.0)
    
    return np.array(segment_losses), segments


def compute_recovery_times(
    losses: np.ndarray,
    changepoints: List[int],
    window_before: int = 50,
    threshold_factor: float = 1.5
) -> Dict[int, int]:
    """
    Compute recovery time after each changepoint.
    
    Recovery time is defined as the number of steps after a changepoint
    until the rolling average loss returns below threshold_factor times
    the pre-changepoint baseline loss.
    
    Args:
        losses: Array of per-step losses
        changepoints: List of changepoint times
        window_before: Window size to compute baseline loss before changepoint
        threshold_factor: Multiplier for baseline to define recovery threshold
        
    Returns:
        Dictionary mapping changepoint -> recovery_time (or -1 if no recovery)
    """
    recovery_times = {}
    T = len(losses)
    
    for cp in changepoints:
        # Compute baseline loss before changepoint
        start_baseline = max(0, cp - window_before)
        if cp > start_baseline:
            baseline_loss = np.mean(losses[start_baseline:cp])
        else:
            baseline_loss = 1.0  # Default
        
        threshold = threshold_factor * baseline_loss
        
        # Look for recovery after changepoint
        recovery_time = -1
        for t in range(cp + 1, T):
            # Use rolling average
            window_start = max(cp, t - 10)
            current_loss = np.mean(losses[window_start:t+1])
            
            if current_loss < threshold:
                recovery_time = t - cp
                break
        
        recovery_times[cp] = recovery_time
    
    return recovery_times


def create_detector_summary_table(
    detector_results: Dict[str, Dict],
    true_changepoints: List[int]
) -> Dict[str, Dict[str, float]]:
    """
    Create summary table of detector performance across methods.
    
    Args:
        detector_results: Dict mapping method_name -> {'detected_cps': [...], 'T': int}
        true_changepoints: List of true changepoints
        
    Returns:
        Dict mapping method_name -> metrics dict
    """
    summary = {}
    
    for method_name, result in detector_results.items():
        detected_cps = result.get('detected_cps', [])
        T = result.get('T', None)
        
        metrics = evaluate_detector_performance(
            detected_changepoints=detected_cps,
            true_changepoints=true_changepoints,
            tolerance=50,
            T=T
        )
        summary[method_name] = metrics
    
    return summary
