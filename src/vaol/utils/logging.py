"""
Logging utilities for VAOL experiments.
"""

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional


def setup_logging(
    log_dir: Optional[Path] = None,
    level: int = logging.INFO,
    name: str = "vaol"
) -> logging.Logger:
    """
    Set up logging for experiments.
    
    Args:
        log_dir: Directory for log file (if None, console only)
        level: Logging level
        name: Logger name
        
    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Clear existing handlers
    logger.handlers = []
    
    # Formatter
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler (if log_dir provided)
    if log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = log_dir / f"experiment_{timestamp}.log"
        
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        
        logger.info(f"Logging to: {log_file}")
    
    return logger


def get_logger(name: str = "vaol") -> logging.Logger:
    """Get existing logger or create default one."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        setup_logging(name=name)
    return logger


class ExperimentLogger:
    """
    Context manager for experiment logging.
    
    Usage:
        with ExperimentLogger(output_dir, "my_experiment") as logger:
            logger.info("Starting experiment")
            # ... run experiment ...
    """
    
    def __init__(
        self,
        output_dir: Path,
        experiment_name: str,
        level: int = logging.INFO
    ):
        self.output_dir = Path(output_dir)
        self.experiment_name = experiment_name
        self.level = level
        self.logger: Optional[logging.Logger] = None
        self.start_time: Optional[datetime] = None
    
    def __enter__(self) -> logging.Logger:
        self.start_time = datetime.now()
        self.logger = setup_logging(
            log_dir=self.output_dir,
            level=self.level,
            name=f"vaol.{self.experiment_name}"
        )
        self.logger.info(f"=" * 60)
        self.logger.info(f"Starting experiment: {self.experiment_name}")
        self.logger.info(f"Output directory: {self.output_dir}")
        self.logger.info(f"=" * 60)
        return self.logger
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.logger is not None and self.start_time is not None:
            elapsed = datetime.now() - self.start_time
            self.logger.info(f"=" * 60)
            if exc_type is None:
                self.logger.info(f"Experiment completed successfully")
            else:
                self.logger.error(f"Experiment failed: {exc_val}")
            self.logger.info(f"Total time: {elapsed}")
            self.logger.info(f"=" * 60)
        return False  # Don't suppress exceptions
