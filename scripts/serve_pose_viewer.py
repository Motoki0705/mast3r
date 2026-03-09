#!/usr/bin/env python3
import argparse
import functools
import http.server
import socketserver
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve a generated MASt3R pose viewer.")
    parser.add_argument(
        "--viewer-dir",
        type=Path,
        default=REPO_ROOT / "results" / "scene" / "viewer",
        help="Directory containing index.html.",
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(args.viewer_dir))
    with socketserver.TCPServer((args.host, args.port), handler) as httpd:
        print(f"Serving {args.viewer_dir} at http://{args.host}:{args.port}/")
        httpd.serve_forever()


if __name__ == "__main__":
    main()
