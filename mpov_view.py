import argparse
from pathlib import Path
import threading
import time
def run(source="0", engine="arcface", demo=False, port=8766, headless=False, duration=None, on_admin=None, report=None, mirror=True, threshold=None, web=False, device="auto", inference_hz=15, screenshot=None, camera_mode="smooth"):
    if not web:
        from mpov.native import run_native
        return run_native(source, engine, demo, headless, duration, on_admin, report, mirror, threshold, device, inference_hz, screenshot, camera_mode)
    import webbrowser
    import uvicorn
    from mpov.app import Feed, create_app
    feed = Feed(source, engine, demo, mirror, threshold, duration, on_admin, report)
    server = uvicorn.Server(uvicorn.Config(create_app(feed), host="127.0.0.1", port=port, log_level="warning", access_log=False))

    def supervise():
        while not server.started and not server.should_exit:
            time.sleep(0.05)
        if server.should_exit:
            return
        if not headless:
            webbrowser.open(f"http://127.0.0.1:{port}")
        feed.stop.wait()
        if duration is not None or headless:
            server.should_exit = True

    threading.Thread(target=supervise, name="mpov-window", daemon=True).start()
    server.run()
    if feed.error:
        raise RuntimeError(feed.error)
    return feed.admin_seen


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0", help="Camera index or local video path")
    parser.add_argument("--engine", choices=("arcface", "sface"), default="arcface")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--duration", type=float)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--no-mirror", action="store_true")
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--web", action="store_true", help="Use the previous browser prototype")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--inference-hz", type=int, default=15)
    parser.add_argument("--screenshot", type=Path, help="Save a native preview only when explicitly requested")
    parser.add_argument("--camera-mode", choices=("smooth", "detail"), default="smooth", help="640x480 for smooth capture, or 1280x720 for detail")
    args = parser.parse_args()
    if args.duration is not None and args.duration <= 0:
        parser.error("--duration must be positive")
    if args.headless and args.duration is None:
        parser.error("--headless requires --duration")
    if not 1 <= args.inference_hz <= 60:
        parser.error("--inference-hz must be between 1 and 60")
    if args.web and (args.device != "auto" or args.screenshot):
        parser.error("--device and --screenshot apply to the native viewer")
    run(args.source, args.engine, args.demo, args.port, args.headless, args.duration, report=args.report, mirror=not args.no_mirror, threshold=args.threshold, web=args.web, device=args.device, inference_hz=args.inference_hz, screenshot=args.screenshot, camera_mode=args.camera_mode)
