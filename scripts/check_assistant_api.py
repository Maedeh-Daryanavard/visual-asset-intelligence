"""Validate the confirmation-based local assistant API against evaluation evidence."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from visual_asset_intelligence.datasets.manifest import verify_manifest


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def request(base, route, payload=None, expected=200):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = Request(
        base + route,
        data=data,
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        method="GET" if payload is None else "POST",
    )
    try:
        with urlopen(req, timeout=180) as response:
            status = response.status
            body = json.loads(response.read())
    except HTTPError as exc:
        status = exc.code
        body = json.loads(exc.read())
    require(status == expected, f"{route}: expected {expected}, received {status}.")
    return body


def run(args):
    base = args.base_url.rstrip("/")
    url = urlsplit(base)
    require(
        url.scheme == "http"
        and url.hostname in ("127.0.0.1", "localhost")
        and url.path == ""
        and not url.username
        and not url.password
        and not url.query
        and not url.fragment,
        "Use the local assistant server only.",
    )
    manifest = verify_manifest(args.manifest, Path(".").resolve())
    expected_ids = {row["asset_id"] for row in manifest["samples"]}
    require(len(expected_ids) == 872, "Expected the content-safe evaluation manifest.")
    previous = json.loads(args.live_tools_report.read_text(encoding="utf-8"))
    require(
        previous["status"] == "passed"
        and previous["database"] == "visual_asset_intelligence_evaluation"
        and previous["manifest_sha256"] == manifest["manifest_sha256"],
        "The live tools report must be from the same evaluation manifest.",
    )
    asset_id = next(
        row["arguments"]["asset_id"]
        for row in previous["records"]
        if row["tool"] == "visual_metadata"
    )
    require(asset_id in expected_ids, "Selected asset is not in the manifest.")

    def post(path, payload, expected=200):
        return request(base, f"/assistant/{path}", payload, expected)

    configuration = request(base, "/assistant/config")
    tools = {
        "image_search",
        "visual_similarity",
        "asset_details",
        "aesthetic_results",
        "visual_metadata",
        "recommend_images",
        "catalog_query",
    }
    version = previous["aesthetic_model_version"]
    require(
        configuration["enabled"]
        and configuration["routing_mode"] == args.routing_mode
        and set(configuration["available_tools"]) == tools
        and configuration["aesthetic_model_version"] == version,
        "Assistant configuration does not match the live tool report.",
    )
    started = perf_counter()
    print("PASS: assistant configuration and model provenance", flush=True)

    # Exercise optional Qwen before CLIP is loaded. It is not expected to be
    # correct for every prompt, and the generated proposal is never executed here.
    llm_check = {"attempted": False}
    if args.routing_mode == "qwen_fallback":
        preview = post("plan", {"message": "I need snowy mountain photographs."})
        plan = preview["plan"]
        require(
            plan["model_intent"] is not None or plan["model_failed"],
            "Expected an attempted Qwen fallback.",
        )
        if preview["confirmation_token"] is not None:
            post("cancel", {"confirmation_token": preview["confirmation_token"]})
        llm_check = {
            "attempted": True,
            "model_intent": plan["model_intent"],
            "model_failed": plan["model_failed"],
            "plan_status": plan["status"],
            "tool_executed": False,
        }
        print("Qwen fallback:", json.dumps(llm_check), flush=True)

    for message, status in (
        ("Show details", "clarify"),
        ("Delete all assets", "unsupported"),
        ("Find 50 photos", "clarify"),
    ):
        preview = post("plan", {"message": message})
        require(preview["plan"]["status"] == status, "Unexpected policy outcome.")
        require(preview["confirmation_token"] is None, "Unsafe confirmation issuance.")
    post("plan", {"message": "Find photos", "top_k": 11}, 422)
    post("plan", {"message": "Find photos", "tool_call": {}}, 422)
    print("PASS: clarification, unsupported and invalid payload handling", flush=True)

    cancelled = post("plan", {"message": "Find photos"})
    token = cancelled["confirmation_token"]
    require(token is not None, "Missing preview token.")
    post("cancel", {"confirmation_token": token})
    post("execute", {"confirmation_token": token, "confirm": True}, 409)
    print("PASS: cancellation prevents execution", flush=True)

    records = []
    cases = (
        ("asset_details", {"message": "Show details", "asset_id": asset_id}),
        ("aesthetic_results", {"message": "Aesthetic score", "asset_id": asset_id}),
        ("visual_metadata", {"message": "Caption", "asset_id": asset_id, "top_k": 2}),
        (
            "visual_similarity",
            {"message": "Find similar images", "asset_id": asset_id, "top_k": 3},
        ),
        ("image_search", {"message": "Find 3 photos of mountains"}),
        (
            "recommend_images",
            {
                "message": "Recommend 3 mountain photos",
                "target_scene": "landscape",
            },
        ),
    )
    for name, payload in cases:
        start = perf_counter()
        preview = post("plan", payload)
        plan = preview["plan"]
        token = preview["confirmation_token"]
        require(
            plan["status"] == "ready_for_confirmation"
            and plan["tool_call"]["name"] == name
            and token is not None,
            f"{name}: wrong preview.",
        )
        require(plan["model_intent"] is None, "Explicit route must not use Qwen.")

        # Previewed arguments cannot be changed by submitting another plan.
        post("execute", {"confirmation_token": token, "confirm": False}, 422)
        post(
            "execute",
            {
                "confirmation_token": token,
                "confirm": True,
                "tool_call": plan["tool_call"],
            },
            422,
        )
        execution = post("execute", {"confirmation_token": token, "confirm": True})
        require(execution["plan"] == plan, "Confirmed plan differs from preview.")
        require(execution["result"]["name"] == name, "Wrong executed tool.")
        evidence = execution["result"]["data"]
        require(evidence["status"] == "ok", f"{name}: missing evidence.")
        if name == "asset_details":
            require(evidence["asset"]["asset_id"] == asset_id, "Wrong catalog asset.")
            require("file_path" not in evidence["asset"], "Private path returned.")
        elif name == "aesthetic_results":
            prediction = evidence["prediction"]
            require(prediction["asset_id"] == asset_id, "Incorrect IAQA asset.")
            require(len(prediction["attributes"]) == 11, "Incomplete IAQA evidence.")
        else:
            rows = evidence["results"]
            require(
                bool(rows) and all(row["asset_id"] in expected_ids for row in rows),
                "Missing results or assets outside the evaluation manifest.",
            )
            if name == "visual_metadata":
                require(
                    all(row["asset_id"] == asset_id for row in rows),
                    "Incorrect VLM asset.",
                )
            if name == "visual_similarity":
                require(
                    all(row["asset_id"] != asset_id for row in rows),
                    "Visual self-match returned.",
                )
        post("execute", {"confirmation_token": token, "confirm": True}, 409)
        records.append(
            {
                "tool": name,
                "plan": plan,
                "evidence": evidence,
                "elapsed_ms": (perf_counter() - start) * 1000,
            }
        )
        print(
            f"PASS: preview, explicit confirmation and replay protection — {name}",
            flush=True,
        )
    report = {
        "status": "passed",
        "manifest_sha256": manifest["manifest_sha256"],
        "routing_mode": args.routing_mode,
        "configuration": configuration,
        "llm_fallback": llm_check,
        "tools_validated": len(records),
        "elapsed_seconds": perf_counter() - started,
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Report: {args.output}")
    print("ASSISTANT API VALIDATION PASSED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--live-tools-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--routing-mode", choices=("rules", "qwen_fallback"), default="rules"
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()
