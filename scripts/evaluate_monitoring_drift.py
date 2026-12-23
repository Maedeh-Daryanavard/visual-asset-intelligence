"""Read-only comparison of retained fresh predictions with a verified baseline."""

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from visual_asset_intelligence.mlops.drift import DEFAULT_MIN_SAMPLES, drift_report
from visual_asset_intelligence.mlops.drift_baseline import read_baseline
from visual_asset_intelligence.mlops.monitoring import DEFAULT_MONITORING_DIR
from visual_asset_intelligence.mlops.telemetry import DEFAULT_MAX_EVENTS, TelemetryStore


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--directory", type=Path, default=DEFAULT_MONITORING_DIR)
    parser.add_argument("--window-minutes", type=int, default=60)
    parser.add_argument("--limit", type=int, default=DEFAULT_MAX_EVENTS)
    parser.add_argument("--min-samples", type=int, default=DEFAULT_MIN_SAMPLES)
    parser.add_argument("--end-utc", type=datetime.fromisoformat)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if not 1 <= args.window_minutes <= 1440:
        parser.error("--window-minutes must be between 1 and 1440.")
    baseline = read_baseline(args.baseline)
    events = TelemetryStore(args.directory / "events.sqlite3").recent(args.limit)
    end = args.end_utc or datetime.now(timezone.utc)
    report = drift_report(
        baseline,
        events,
        start=end - timedelta(minutes=args.window_minutes),
        end=end,
        read_limit=args.limit,
        min_samples=args.min_samples,
    )
    content = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output is None:
        print(content, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(content)
        print("Drift report:", args.output)
        print("Report status:", report["status"])


if __name__ == "__main__":
    main()
