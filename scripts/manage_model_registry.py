"""Register, inspect or verify the local model pipelines without loading models."""

import argparse
import json
from pathlib import Path

from visual_asset_intelligence.mlops.registry import (
    DEFAULT_REGISTRY_DIR,
    DEFAULT_SCENE_CHECKPOINT,
    DEFAULT_STUDENT_CHECKPOINT,
    DEFAULT_TEACHER_CHECKPOINT,
    ModelRegistry,
    build_student_record,
    build_teacher_record,
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry-dir", type=Path, default=DEFAULT_REGISTRY_DIR)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in (
        "register-teacher",
        "verify-teacher",
        "register-student",
        "verify-student",
    ):
        command = commands.add_parser(name)
        command.add_argument("--root", type=Path, default=Path("."))
        student = name.endswith("-student")
        default_checkpoint = (
            DEFAULT_STUDENT_CHECKPOINT if student else DEFAULT_TEACHER_CHECKPOINT
        )
        command.add_argument("--checkpoint", type=Path, default=default_checkpoint)
        if student:
            command.add_argument("--expected-sha256", required=True)
        command.add_argument(
            "--scene-checkpoint", type=Path, default=DEFAULT_SCENE_CHECKPOINT
        )
        if name.startswith("verify-"):
            command.add_argument("--pipeline-version", required=True)
    commands.add_parser("list")
    show = commands.add_parser("show")
    show.add_argument("--pipeline-version", required=True)

    args = parser.parse_args(argv)
    registry = ModelRegistry(args.registry_dir)
    try:
        if args.command == "list":
            result = {
                "records": [
                    record.model_dump(mode="json") for record in registry.list_records()
                ]
            }
        elif args.command == "show":
            record = registry.get(args.pipeline_version)
            result = {"record": record.model_dump(mode="json")}
        else:
            if args.command.endswith("-student"):
                record = build_student_record(
                    args.root,
                    args.checkpoint,
                    args.scene_checkpoint,
                    expected_sha256=args.expected_sha256,
                )
            else:
                record = build_teacher_record(
                    args.root, args.checkpoint, args.scene_checkpoint
                )
            if args.command.startswith("register-"):
                status = registry.register(record)
            else:
                registry.verify(args.pipeline_version, record)
                status = "verified"
            result = {"status": status, "record": record.model_dump(mode="json")}
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Registry error: {exc}\n")

    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
