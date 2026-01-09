"""
VisionBox CLI

Command-line interface for the VisionBox platform.
"""

import argparse
import sys
import asyncio


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        prog="visionbox",
        description="VisionBox AI Platform CLI"
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Serve command
    serve_parser = subparsers.add_parser("serve", help="Start the API server")
    serve_parser.add_argument("--host", default="0.0.0.0", help="Host to bind to")
    serve_parser.add_argument("--port", type=int, default=8000, help="Port to bind to")
    serve_parser.add_argument("--reload", action="store_true", help="Enable auto-reload")
    serve_parser.add_argument("--workers", type=int, default=1, help="Number of workers")
    
    # Init command
    init_parser = subparsers.add_parser("init", help="Initialize database")
    init_parser.add_argument("--seed", action="store_true", help="Seed with default data")
    init_parser.add_argument("--reset", action="store_true", help="Reset database (WARNING: destroys data)")
    
    # Pipeline commands
    pipeline_parser = subparsers.add_parser("pipeline", help="Pipeline management")
    pipeline_subparsers = pipeline_parser.add_subparsers(dest="pipeline_command")
    
    pipeline_list = pipeline_subparsers.add_parser("list", help="List pipelines")
    pipeline_start = pipeline_subparsers.add_parser("start", help="Start a pipeline")
    pipeline_start.add_argument("name", help="Pipeline name or ID")
    pipeline_stop = pipeline_subparsers.add_parser("stop", help="Stop a pipeline")
    pipeline_stop.add_argument("name", help="Pipeline name or ID")
    
    # Model commands
    model_parser = subparsers.add_parser("model", help="Model management")
    model_subparsers = model_parser.add_subparsers(dest="model_command")
    
    model_list = model_subparsers.add_parser("list", help="List available models")
    model_list.add_argument("--type", choices=["detection", "tracking", "embedding", "vlm"], help="Filter by type")
    model_list.add_argument("--downloaded", action="store_true", help="Show only downloaded models")
    
    model_download = model_subparsers.add_parser("download", help="Download a model")
    model_download.add_argument("model_id", help="Model ID to download")
    model_download.add_argument("--variant", help="Model variant")
    model_download.add_argument("--force", action="store_true", help="Force re-download")
    
    model_info = model_subparsers.add_parser("info", help="Show model details")
    model_info.add_argument("model_id", help="Model ID")
    
    model_remove = model_subparsers.add_parser("remove", help="Remove a downloaded model")
    model_remove.add_argument("model_id", help="Model ID to remove")
    
    model_pull_all = model_subparsers.add_parser("pull-all", help="Download all default models")
    
    # Version command
    version_parser = subparsers.add_parser("version", help="Show version")
    
    args = parser.parse_args()
    
    if args.command == "serve":
        serve(args)
    elif args.command == "init":
        init_db(args)
    elif args.command == "pipeline":
        handle_pipeline(args)
    elif args.command == "model":
        handle_model(args)
    elif args.command == "version":
        from visionbox import __version__
        print(f"VisionBox v{__version__}")
    else:
        parser.print_help()
        sys.exit(1)


def serve(args):
    """Start the API server."""
    import uvicorn
    
    uvicorn.run(
        "visionbox.api.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        workers=args.workers if not args.reload else 1,
    )


def init_db(args):
    """Initialize the database."""
    from visionbox.db.session import init_database, reset_database
    
    if args.reset:
        confirm = input("This will DELETE all data. Type 'yes' to confirm: ")
        if confirm.lower() != "yes":
            print("Aborted.")
            return
        reset_database()
        print("Database reset complete.")
    else:
        init_database(seed_data=args.seed)
        print("Database initialized.")


def handle_pipeline(args):
    """Handle pipeline commands."""
    if args.pipeline_command == "list":
        from visionbox.db import DatabaseSession, Pipeline
        with DatabaseSession() as session:
            pipelines = session.query(Pipeline).all()
            if not pipelines:
                print("No pipelines found.")
            for p in pipelines:
                print(f"{p.name} [{p.status.value}] - {p.id}")
    
    elif args.pipeline_command == "start":
        print(f"Starting pipeline: {args.name}")
        # TODO: Implement pipeline start
        
    elif args.pipeline_command == "stop":
        print(f"Stopping pipeline: {args.name}")
        # TODO: Implement pipeline stop


def handle_model(args):
    """Handle model commands."""
    from visionbox.model_hub import model_registry, ModelDownloader, DownloadProgress
    from visionbox.model_hub.downloader import DownloadStatus
    from visionbox.core import get_settings
    
    settings = get_settings()
    model_registry.set_cache_dir(settings.inference.models_dir)
    
    if args.model_command == "list":
        models = model_registry.list_models(
            model_type=args.type if hasattr(args, 'type') else None,
            edge_only=False,
        )
        
        if hasattr(args, 'downloaded') and args.downloaded:
            models = [m for m in models if m.is_downloaded]
        
        if not models:
            print("No models found.")
            return
        
        print(f"{'ID':<15} {'Name':<15} {'Type':<12} {'Format':<8} {'Status':<12}")
        print("-" * 65)
        for m in models:
            status = "✓ Downloaded" if m.is_downloaded else "○ Pending"
            print(f"{m.model_id:<15} {m.name:<15} {m.model_type:<12} {m.format.value:<8} {status:<12}")
    
    elif args.model_command == "download":
        downloader = ModelDownloader()
        
        def on_progress(progress: DownloadProgress):
            pct = int(progress.progress * 100)
            downloaded_mb = progress.downloaded_bytes / (1024 * 1024)
            total_mb = progress.total_bytes / (1024 * 1024) if progress.total_bytes > 0 else 0
            speed_mbps = progress.speed_bps / (1024 * 1024) if progress.speed_bps > 0 else 0
            
            bar = "█" * (pct // 5) + "░" * (20 - pct // 5)
            print(f"\r[{bar}] {pct:>3}% | {downloaded_mb:.1f}/{total_mb:.1f} MB | {speed_mbps:.1f} MB/s", end="", flush=True)
        
        print(f"Downloading {args.model_id}...")
        result = asyncio.run(downloader.download(
            args.model_id,
            variant=args.variant if hasattr(args, 'variant') else None,
            force=args.force if hasattr(args, 'force') else False,
            on_progress=on_progress,
        ))
        print()  # New line after progress bar
        
        if result.status == DownloadStatus.COMPLETED:
            print(f"✓ Download complete: {result.model_id}")
        elif result.status == DownloadStatus.FAILED:
            print(f"✗ Download failed: {result.error}")
    
    elif args.model_command == "info":
        model = model_registry.get(args.model_id)
        if not model:
            print(f"Model not found: {args.model_id}")
            return
        
        print(f"Model: {model.name}")
        print(f"  ID: {model.model_id}")
        print(f"  Description: {model.description}")
        print(f"  Version: {model.version}")
        print(f"  Type: {model.model_type}")
        print(f"  Format: {model.format.value}")
        print(f"  Precision: {model.precision}")
        print(f"  Input Size: {model.input_size}")
        print(f"  GPU Memory: {model.gpu_memory_mb} MB")
        print(f"  Edge Optimized: {'Yes' if model.edge_optimized else 'No'}")
        print(f"  Variants: {', '.join(model.variants)}")
        print(f"  Source: {model.source.value}")
        if model.repo_id:
            print(f"  HuggingFace: {model.repo_id}")
        print(f"  Downloaded: {'Yes' if model.is_downloaded else 'No'}")
        if model.local_path:
            print(f"  Local Path: {model.local_path}")
    
    elif args.model_command == "remove":
        from pathlib import Path
        
        model = model_registry.get(args.model_id)
        if not model:
            print(f"Model not found: {args.model_id}")
            return
        
        if not model.is_downloaded or not model.local_path:
            print(f"Model not downloaded: {args.model_id}")
            return
        
        path = Path(model.local_path)
        if path.exists():
            confirm = input(f"Delete {path}? (yes/no): ")
            if confirm.lower() == "yes":
                path.unlink()
                model_registry.update_status(args.model_id, False, None)
                print(f"✓ Removed: {args.model_id}")
            else:
                print("Aborted.")
    
    elif args.model_command == "pull-all":
        downloader = ModelDownloader()
        
        print("Downloading all default models...")
        results = asyncio.run(downloader.download_all_defaults())
        
        success = sum(1 for r in results.values() if r.status == DownloadStatus.COMPLETED)
        failed = sum(1 for r in results.values() if r.status == DownloadStatus.FAILED)
        
        print(f"\n✓ {success} models downloaded, {failed} failed")
    
    else:
        print("Usage: visionbox model <list|download|info|remove|pull-all>")


if __name__ == "__main__":
    main()

