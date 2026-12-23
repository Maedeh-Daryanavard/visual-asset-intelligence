"""Report a recent UTC telemetry window without inference or database writes."""

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from visual_asset_intelligence.mlops.monitoring import DEFAULT_MONITORING_DIR
from visual_asset_intelligence.mlops.monitoring_metrics import performance_report
from visual_asset_intelligence.mlops.telemetry import DEFAULT_MAX_EVENTS, TelemetryStore


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DEFAULT_MONITORING_DIR)
    parser.add_argument("--window-minutes", type=int, default=60)
    parser.add_argument("--limit", type=int, default=DEFAULT_MAX_EVENTS)
    parser.add_argument(
        "--end-utc",
        type=datetime.fromisoformat,
        help="Optional exclusive UTC window end, e.g. 2026-12-23T12:00:00+00:00",
    )
    parser.add_argument("--output", type=Path, help="Optional new aggregate JSON file")
    args = parser.parse_args(argv)
    if not 1 <= args.window_minutes <= 24 * 60:
        parser.error("--window-minutes must be between 1 and 1440.")

    events = TelemetryStore(args.directory / "events.sqlite3").recent(args.limit)
    end = args.end_utc or datetime.now(timezone.utc)
    report = performance_report(
        events,
        start=end - timedelta(minutes=args.window_minutes),
        end=end,
        read_limit=args.limit,
    )
    content = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output is None:
        print(content, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(content)
        print("Monitoring report:", args.output)
        print("Recorded operations in window:", report["totals"]["operations"])


if __name__ == "__main__":
    main()
