"""Batch entry point for comparator/1 and a shortcut for two PDFs."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from jsonschema import Draft202012Validator
from referencing import Registry, Resource

ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT / "docloop.impl.json").read_bytes())
CAPS = MANIFEST["capabilities"]["comparator"]
SIDES = ("left", "right")
PREFIX = "x-loupe-scan."
BASE = "https://docloop.invalid/schemas/"
DEFAULT_MS = 120_000
MAX_REQUEST = 1024**2
EXIT = {"invalid_request": 2, "invalid_input": 2, "unsupported_feature": 3, "unsupported_op": 3, "timeout": 4}


class Failure(Exception):
    def __init__(self, code, message, **details):
        super().__init__(message)
        self.error = {"code": code, "message": message[:512], **details}


def read_request(path):
    try:
        if not path.is_file():
            raise Failure("invalid_request", "missing request file")
        with path.open("rb") as stream:
            data = stream.read(MAX_REQUEST + 1)
        if len(data) > MAX_REQUEST:
            raise Failure("unsupported_feature", "request exceeds 1 MiB")
        request = json.loads(data.decode("utf-8-sig"))
        json.dumps(request, allow_nan=False)  # reject NaN, Infinity and overflowing exponents
    except (OSError, ValueError, RecursionError) as exc:
        raise Failure("invalid_request", str(exc)) from exc
    return request


def schemas():
    folder = Path(os.environ.get("DOCLOOP_SPEC", ROOT.parents[1] / "docloop-spec")) / "schemas"
    try:
        return Registry().with_resources(
            (BASE + name, Resource.from_contents(json.loads((folder / name).read_bytes())))
            for name in ("common.schema.json", "diff.schema.json")
        )
    except (OSError, ValueError) as exc:
        raise Failure("environment", "set DOCLOOP_SPEC to a checkout of docloop-spec") from exc


def check(registry, definition, value, code="invalid_request"):
    validator = Draft202012Validator({"$ref": BASE + definition}, registry=registry)
    error = next(validator.iter_errors(value), None)
    if error:
        raise Failure(code, error.message)


def view(bundle):
    result = {"revisions": "final", "comments": False, **bundle.get("view", {})}
    if result["revisions"] != "markup":
        result["comments"] = False
    return result


def prepare(params, directory, out, warnings):
    if params["mode"] != "render":
        raise Failure("unsupported_feature", "only PDF render bundles are supported")
    if view(params["left"]) != view(params["right"]):
        raise Failure("invalid_request", "render views differ")
    for key in ("metrics", "outputs"):
        unknown = set(params.get(key, [])) - set(CAPS[key])
        if unknown:
            raise Failure("unsupported_feature", f"unsupported {key}: {sorted(unknown)}")
    options = params.get("options", {})
    for key, value in options.items():
        if key.startswith(PREFIX):
            if key not in (PREFIX + "ocr", PREFIX + "crops"):
                raise Failure("invalid_request", f"unknown option {key}")
            if not isinstance(value, bool):
                raise Failure("invalid_request", f"{key} must be boolean")
    job = {"dpi": int(params.get("dpi", 144)), "metrics": params.get("metrics", CAPS["metrics"]),
           "ocr": options.get(PREFIX + "ocr", False),
           "crops": str(out.absolute()) if options.get(PREFIX + "crops") else None}
    ignored = ["tolerance"] if params.get("tolerance") else []
    for side in SIDES:
        pdf = params[side]["pdf"]
        path = directory / pdf["path"].replace("\\", "/")
        if not path.is_file():
            raise Failure("invalid_input", f"missing {side} PDF")
        job[side] = {"path": str(path)}
        if "sha256" in pdf:
            job[side]["sha256"] = pdf["sha256"]
        ignored.extend(f"{side}.{key}" for key in ("layout", "document") if key in params[side])
    for field in ignored:
        warnings.append({"code": "unsupported_feature", "feature": PREFIX + field,
                         "message": f"{field} is ignored when comparing page images"})
    return job


def compare(job, deadline):
    try:
        process = subprocess.run([sys.executable, "-B", str(ROOT / "worker.py")],
                                 input=json.dumps(job).encode(), capture_output=True, check=False,
                                 timeout=max(0, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        raise Failure("timeout", "comparison exceeded deadline_ms") from None
    if process.returncode:
        raise Failure("internal", f"comparison worker exited with code {process.returncode}")
    result = json.loads(process.stdout)
    if "error" in result:
        raise Failure(**result["error"])
    return result


def provenance():
    arch = "arm64" if platform.machine().lower() in ("arm64", "aarch64") else "x64"
    system = platform.system().lower().replace("darwin", "macos")
    info = {"impl": MANIFEST["id"], "version": MANIFEST["version"], "interface": "comparator/1",
            "host": {"platform": f"{system}-{arch}"}, "started_at": datetime.now(UTC).isoformat()}
    try:
        def git(*args):
            return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=ROOT,
                                           stderr=subprocess.DEVNULL, timeout=1).strip()

        info["commit"] = git("rev-parse", "HEAD").decode("ascii")
        info[PREFIX + "dirty"] = bool(git("status", "--porcelain", "--", "."))
    except (OSError, subprocess.SubprocessError):
        pass  # standalone installation
    return info


def save(path, obj):
    data = (json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode(
        "utf-8", "backslashreplace")
    path.write_bytes(data)
    return {"path": path.name, "sha256": hashlib.sha256(data).hexdigest()}


def show(report, response, out):
    def printable(value):
        return repr(value)[1:-1]  # escape control characters in document text

    for warning in response["warnings"]:
        print("Warning:", printable(warning.get("message", warning["code"])))
    diffs = report["diffs"]
    count = f"{len(diffs)} finding" + ("" if len(diffs) == 1 else "s")
    print(f"{report[PREFIX + 'verdict']} | {count} | {out / 'report.json'}")
    if not diffs:
        print("A scan can hide small changes. Check important details on both originals.")
    for diff in diffs:
        preview = diff.get("evidence", {}).get("preview", "")
        print(diff["id"], printable(diff.get("message", diff["kind"])), preview)
        for side in SIDES:
            place = diff.get(side)
            if place:
                text = repr(place["text"]) if place.get("text") else ""
                box = f"{place['bbox']} pt" if "bbox" in place else ""
                print(f"  {side} page {place['page'] + 1}", box, text)


def run(args):
    started = time.monotonic()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.command == "compare" and any(out.iterdir()):
        print("Use an empty output directory to keep old findings separate.", file=sys.stderr)
        return 2
    info = provenance()
    response = {"schema": "docloop.response/1", "id": "", "provenance": info, "warnings": []}
    direct = args.command == "compare"
    try:
        if direct:
            options = {PREFIX + "ocr": args.ocr, PREFIX + "crops": not args.no_crops}
            params = {"mode": "render", "dpi": args.dpi, "options": options}
            for side in SIDES:
                params[side] = {"kind": "render_bundle", "pdf": {"path": getattr(args, side)}}
            request = {"schema": "docloop.request/1", "id": "compare", "interface": "comparator",
                       "method": "compare", "params": params, "deadline_ms": args.deadline_ms}
            directory = Path.cwd()
        else:
            request = read_request(args.request)
            directory = args.request.absolute().parent
        if isinstance(request, dict) and isinstance(request.get("id"), str):
            response["id"] = request["id"]
        registry = schemas()
        check(registry, "common.schema.json#/$defs/Request", request)
        if (request["interface"], request["method"]) != ("comparator", "compare"):
            raise Failure("unsupported_op", "expected comparator.compare")
        check(registry, "diff.schema.json#/$defs/CompareParams", request["params"])
        deadline = started + min(request.get("deadline_ms", DEFAULT_MS), 86_400_000) / 1000
        job = prepare(request["params"], directory, out, response["warnings"])
        if direct:
            for side in SIDES:
                job[side]["allow_image"] = True
        result = compare(job, deadline)
        report = result["report"]
        report["view"] = view(request["params"]["left"])
        check(registry, "diff.schema.json#/$defs/Report", report, "internal")
        for side in SIDES:
            if "sha256" in job[side] and report[side]["sha256"] != job[side]["sha256"]:
                raise Failure("invalid_input", f"{side} PDF hash mismatch")
        if time.monotonic() >= deadline:
            raise Failure("timeout", "comparison exceeded deadline_ms")
        info["inputs"] = {side: "sha256:" + report[side]["sha256"] for side in SIDES}
        response["warnings"].extend(result["warnings"])
        response.update(status="partial" if result["partial"] else "ok",
                        result={"report": save(out / "report.json", report)})
    except Failure as exc:
        response.update(status="error", error=exc.error)
    except (OSError, ValueError, RecursionError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        code = "environment" if isinstance(exc, OSError) else "internal"
        response.update(status="error", error={"code": code, "message": str(exc)[:512]})
    info["duration_ms"] = round((time.monotonic() - started) * 1000)
    save(out / "response.json", response)
    if response["status"] == "error":
        if direct:
            print(response["error"]["message"], file=sys.stderr)
        return EXIT.get(response["error"]["code"], 1)
    if direct:
        show(report, response, out)
    return 0


def main():
    parser = argparse.ArgumentParser(prog="loupe-scan")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("describe", help="print the comparator manifest")
    batch = commands.add_parser("run", help="execute a DocLoop request")
    batch.add_argument("--request", required=True, type=Path)
    direct = commands.add_parser("compare", help="compare a scan and a digital PDF in either order",
                                 description="Supply two PDFs or a PDF and a single-page JPEG, PNG or TIFF scan.")
    direct.add_argument("left", metavar="LEFT")
    direct.add_argument("right", metavar="RIGHT")
    direct.add_argument("--ocr", action="store_true", help="read changed lines using the local OCR model")
    direct.add_argument("--no-crops", action="store_true", help="omit side-by-side PNG previews")
    direct.add_argument("--dpi", type=int, default=144, help="resolution of the raw pixel metric (default 144)")
    direct.add_argument("--deadline-ms", type=int, default=DEFAULT_MS, help="time budget in ms (default 120000)")
    for command in (direct, batch):
        command.add_argument("--out", required=True, type=Path, help="empty output directory")
    args = parser.parse_args()
    if args.command == "describe":
        print(json.dumps(MANIFEST))
        return 0
    try:
        return run(args)
    except OSError as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="backslashreplace")
    sys.exit(main())
