"""
API Server Script for Bangla Voice Cloning.

Usage:
    python -m scripts.serve --host 0.0.0.0 --port 8000
    python -m scripts.serve --reload  # Development mode
"""

import argparse
from pathlib import Path

import uvicorn
from loguru import logger


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Start the Bangla Voice Cloning API server",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        "--host", type=str, default="0.0.0.0",
        help="Host to bind to"
    )
    parser.add_argument(
        "--port", type=int, default=8000,
        help="Port to bind to"
    )
    parser.add_argument(
        "--reload", action="store_true",
        help="Enable auto-reload (development mode)"
    )
    parser.add_argument(
        "--workers", type=int, default=1,
        help="Number of worker processes"
    )
    parser.add_argument(
        "--log-level", type=str, default="info",
        help="Logging level"
    )
    parser.add_argument(
        "--ssl-keyfile", type=Path, default=None,
        help="SSL key file for HTTPS"
    )
    parser.add_argument(
        "--ssl-certfile", type=Path, default=None,
        help="SSL certificate file for HTTPS"
    )
    
    return parser.parse_args()


def main():
    """Start the API server."""
    args = parse_args()
    
    logger.info("=" * 60)
    logger.info("Bangla Voice Cloning - API Server")
    logger.info("=" * 60)
    logger.info(f"Starting server on http://{args.host}:{args.port}")
    logger.info(f"API docs: http://{args.host}:{args.port}/docs")
    
    ssl_config = {}
    if args.ssl_keyfile and args.ssl_certfile:
        ssl_config = {
            "ssl_keyfile": str(args.ssl_keyfile),
            "ssl_certfile": str(args.ssl_certfile)
        }
        logger.info("SSL enabled")
    
    uvicorn.run(
        "src.api:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        workers=args.workers if not args.reload else 1,
        log_level=args.log_level,
        **ssl_config
    )


if __name__ == "__main__":
    main()
