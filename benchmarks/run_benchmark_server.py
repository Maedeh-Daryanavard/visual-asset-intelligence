"""Launch a controlled API server for performance benchmarking."""

import argparse
import json
import os

import torch
import uvicorn

from visual_asset_intelligence.core.config import get_settings


def build_parser():
    """Create server configuration arguments."""

    parser = argparse.ArgumentParser(
        description="Launch the recommendation benchmark server."
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--interop-threads",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--port",
        type=int,
        default=8000,
    )

    return parser


def main():
    """Configure and launch the benchmark server."""

    parser = build_parser()
    args = parser.parse_args()

    if args.threads < 1:
        parser.error("Threads must be positive.")

    if args.interop_threads < 1:
        parser.error("Interop threads must be positive.")

    if not 1 <= args.port <= 65535:
        parser.error("Invalid port number.")

    settings = get_settings()

    if settings.db_name != "visual_asset_intelligence":
        raise RuntimeError("Benchmark requires the main database.")

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(args.interop_threads)

    runtime = {
        "pid": os.getpid(),
        "database": settings.db_name,
        "torch_version": str(torch.__version__),
        "torch_threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "cuda_available": torch.cuda.is_available(),
        "host": "127.0.0.1",
        "port": args.port,
        "workers": 1,
        "access_log": False,
    }

    print(
        json.dumps(runtime, indent=2),
        flush=True,
    )

    uvicorn.run(
        "visual_asset_intelligence.main:app",
        host="127.0.0.1",
        port=args.port,
        workers=1,
        reload=False,
        access_log=False,
        log_level="info",
    )


if __name__ == "__main__":
    main()
