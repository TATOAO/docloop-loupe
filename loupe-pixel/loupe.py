"""Batch entry point for the loupe-pixel comparator/1 candidate."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from jsonschema import Draft202012Validator
from referencing import Registry, Resource

ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT / "docloop.impl.json").read_bytes())
SCHEMAS = Path(os.getenv("DOCLOOP_SPEC", ROOT.parents[1] / "docloop-spec")) / "schemas"
CAPS = MANIFEST["capabilities"]["comparator"]
THRESHOLD = "x-loupe-pixel.threshold"
EXIT = {"invalid_request": 2, "invalid_input": 2, "unsupported_feature": 3, "unsupported_op": 3, "timeout": 4}


class Failure(Exception):
    def __init__(self, code, message):
        self.error = {"code": code, "message": message}


def validate(request):
    base = "https://docloop.invalid/schemas/"
    if not SCHEMAS.is_dir():
        raise Failure("environment", "Set DOCLOOP_SPEC to a checkout of docloop-spec")
    registry = Registry().with_resources(
        (base + name, Resource.from_contents(json.loads((SCHEMAS / name).read_bytes())))
        for name in ("common.schema.json", "diff.schema.json")
    )
    def check(ref, data):
        validator = Draft202012Validator({"$ref": base + ref}, registry=registry)
        error = next(validator.iter_errors(data), None)
        if error:
            raise Failure("invalid_request", error.message[:512])

    check("common.schema.json#/$defs/Request", request)
    if (request["interface"], request["method"]) != ("comparator", "compare"):
        raise Failure("unsupported_op", "expected comparator.compare")
    check("diff.schema.json#/$defs/CompareParams", request["params"])


def view(side):
    value = {"revisions": "final", "comments": False, **side.get("view", {})}
    if value["revisions"] != "markup":
        value["comments"] = False
    return value


def compare(params, directory, deadline):
    if params["mode"] != "render":
        raise Failure("unsupported_feature", "only render comparisons are available")
    left_view = view(params["left"])
    if left_view != view(params["right"]):
        raise Failure("invalid_request", "render views differ")
    for key in ("outputs", "metrics"):
        unknown = set(params.get(key, [])) - set(CAPS[key])
        if unknown:
            raise Failure("unsupported_feature", f"unsupported {key}: {sorted(unknown)}")
    threshold = params.get("options", {}).get(THRESHOLD, 0)
    if type(threshold) is not int or not 0 <= threshold <= 255:
        raise Failure("invalid_request", f"{THRESHOLD} must be an integer in 0..255")
    job = {"metrics": params.get("metrics", CAPS["metrics"]), "dpi": int(params.get("dpi", 144)),
           "threshold": threshold}
    for side in ("left", "right"):
        pdf = params[side]["pdf"]
        path = directory / pdf["path"].replace("\\", "/")
        job[side] = {**pdf, "path": str(path)}

    try:
        proc = subprocess.run([sys.executable, "-B", str(ROOT / "pixels.py")],
                              input=json.dumps(job).encode(), capture_output=True,
                              timeout=max(0, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        raise Failure("timeout", "PDF comparison exceeded deadline_ms") from None
    if proc.returncode:
        raise Failure("internal", f"PDF worker exited with code {proc.returncode}")
    report = json.loads(proc.stdout)
    if "code" in report:
        raise Failure(**report)
    return {**report, "view": left_view}


def provenance():
    arch = "arm64" if platform.machine().lower() in ("aarch64", "arm64") else "x64"
    host = platform.system().lower() + "-" + arch
    info = {"impl": MANIFEST["id"], "version": MANIFEST["version"], "interface": "comparator/1",
            "started_at": datetime.now(timezone.utc).isoformat(), "host": {"platform": host}}
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, timeout=5)
        info["commit"] = commit.strip()
        if subprocess.check_output(["git", "status", "--porcelain", "--", "."], cwd=ROOT, timeout=5):
            info["x-loupe-pixel.dirty"] = True
    except (OSError, subprocess.SubprocessError):
        pass
    return info


def write(path, value):
    data = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    path.write_bytes(data)
    return {"path": path.name, "sha256": hashlib.sha256(data).hexdigest()}


def run(path, out):
    start = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    info = provenance()
    response = {"schema": "docloop.response/1", "id": "", "provenance": info, "warnings": []}
    try:
        try:
            request = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as exc:
            raise Failure("invalid_request", str(exc)) from exc
        if not isinstance(request, dict):
            raise Failure("invalid_request", "request must be an object")
        response["id"] = str(request.get("id", ""))
        validate(request)
        deadline = start + request.get("deadline_ms", 120_000) / 1000
        report = compare(request["params"], path.resolve().parent, deadline)
        if time.monotonic() >= deadline:
            raise Failure("timeout", "PDF comparison exceeded deadline_ms")
        info["inputs"] = {side: "sha256:" + report[side]["sha256"] for side in ("left", "right")}
        response.update(status="ok", result={"report": write(out / "report.json", report)})
    except Failure as exc:
        response.update(status="error", error=exc.error)
    except (OSError, subprocess.SubprocessError) as exc:
        response.update(status="error", error={"code": "environment", "message": str(exc)})
    info["duration_ms"] = round((time.monotonic() - start) * 1000)
    write(out / "response.json", response)
    return 0 if response["status"] == "ok" else EXIT.get(response["error"]["code"], 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("describe")
    batch = commands.add_parser("run")
    batch.add_argument("--request", required=True, type=Path)
    batch.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "describe":
        print(json.dumps(MANIFEST))
    else:
        sys.exit(run(args.request, args.out))
