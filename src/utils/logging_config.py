"""
Logging Configuration for Bangla Voice Cloning.

Sets up structured logging with loguru.
"""

import sys
from pathlib import Path

from loguru import logger


def setup_logging(
    log_level: str = "INFO",
    log_file: str | Path | None = None,
    log_format: str | None = None,
    json_logs: bool = False
) -> None:
    """
    Configure application logging.
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        log_file: Optional file to write logs to
        log_format: Custom log format
        json_logs: Whether to output JSON logs (for production)
    """
    # Remove default handler
    logger.remove()
    
    # Default format
    if log_format is None:
        if json_logs:
            log_format = "{message}"
        else:
            log_format = (
                "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
                "<level>{level: <8}</level> | "
                "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
                "<level>{message}</level>"
            )
    
    # Console handler
    if json_logs:
        logger.add(
            sys.stdout,
            level=log_level,
            format=log_format,
            serialize=True,
            backtrace=True,
            diagnose=False
        )
    else:
        logger.add(
            sys.stdout,
            level=log_level,
            format=log_format,
            colorize=True,
            backtrace=True,
            diagnose=True
        )
    
    # File handler
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        logger.add(
            log_path,
            level=log_level,
            format=log_format if not json_logs else "{message}",
            serialize=json_logs,
            rotation="10 MB",
            retention="7 days",
            compression="gz",
            backtrace=True,
            diagnose=True
        )
    
    logger.info(f"Logging configured: level={log_level}, file={log_file}")


def get_logger(name: str):
    """
    Get a logger instance.
    
    Args:
        name: Logger name (typically module name)
        
    Returns:
        Logger instance
    """
    return logger.bind(name=name)


class LogContext:
    """
    Context manager for structured logging.
    
    Example:
        >>> with LogContext(request_id="123", user_id="456"):
        ...     logger.info("Processing request")
    """
    
    def __init__(self, **kwargs):
        self.context = kwargs
        self._token = None
    
    def __enter__(self):
        self._token = logger.contextualize(**self.context)
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._token:
            self._token.__exit__(exc_type, exc_val, exc_tb)
