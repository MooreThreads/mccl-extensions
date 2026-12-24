#!/usr/bin/env python3
# Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the local M2N gtest matrix to completion despite individual hangs.

The wrapped binary runs all remaining cases in one process.  When one case
stops making progress, only that process is killed; a new process resumes at
the next not-yet-completed case.  Results are written after every segment so a
runner-level interruption still leaves a useful partial report.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import re
import signal
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path


STATUS_RE = re.compile(r"^\[\s*(RUN|OK|FAILED|SKIPPED)\s*\]\s+(\S+)")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_test_list(output: str) -> list[str]:
    tests: list[str] = []
    suite = ""
    for raw in output.splitlines():
        if raw and not raw[0].isspace() and raw.rstrip().endswith("."):
            suite = raw.strip().split("#", 1)[0].strip()
            continue
        if suite and raw[:1].isspace():
            case = raw.strip().split("#", 1)[0].strip()
            if case:
                tests.append(suite + case)
    return tests


def write_reports(output_dir: Path, payload: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "summary.json"
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")

    suite = ET.Element(
        "testsuite",
        name="basic_api_test_local_sweep",
        tests=str(len(payload["tests"])),
        failures=str(sum(v["status"] in ("FAILED", "CRASH") for v in payload["tests"].values())),
        errors=str(sum(v["status"] == "TIMEOUT" for v in payload["tests"].values())),
        skipped=str(sum(v["status"] in ("SKIPPED", "NOT_RUN") for v in payload["tests"].values())),
    )
    for name, result in payload["tests"].items():
        case = ET.SubElement(suite, "testcase", name=name, time=f'{result.get("duration_seconds", 0):.6f}')
        status = result["status"]
        if status == "TIMEOUT":
            ET.SubElement(case, "error", type="timeout", message=result.get("message", "case timed out"))
        elif status in ("FAILED", "CRASH"):
            ET.SubElement(case, "failure", type=status.lower(), message=result.get("message", status))
        elif status in ("SKIPPED", "NOT_RUN"):
            ET.SubElement(case, "skipped", message=result.get("message", status))
    ET.ElementTree(suite).write(output_dir / "junit.xml", encoding="utf-8", xml_declaration=True)


def parse_rank_matrix(value: str) -> list[int]:
    ranks: list[int] = []
    for raw in value.split(","):
        raw = raw.strip()
        if not raw:
            continue
        try:
            rank = int(raw)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"invalid rank count: {raw}") from exc
        if rank <= 0:
            raise argparse.ArgumentTypeError(f"rank counts must be positive: {rank}")
        if rank not in ranks:
            ranks.append(rank)
    if not ranks:
        raise argparse.ArgumentTypeError("rank matrix must contain at least one rank count")
    return ranks


def aggregate_rank_matrix(output_dir: Path, ranks: list[int], reports: list[dict], args: argparse.Namespace,
                          forwarded: list[str]) -> int:
    payload = {
        "schema": 2,
        "mode": "rank_matrix",
        "started_at": reports[0].get("started_at") if reports else utc_now(),
        "finished_at": utc_now(),
        "binary": str(Path(args.binary).resolve()),
        "forwarded_args": forwarded,
        "rank_matrix": ranks,
        "case_timeout_seconds": args.case_timeout,
        "startup_timeout_seconds": args.startup_timeout,
        "segments": [],
        "tests": {},
    }

    names = sorted({name for report in reports for name in report.get("tests", {})})
    failure_statuses = ("FAILED", "CRASH", "TIMEOUT", "NOT_RUN")
    for name in names:
        attempts = []
        for rank, report in zip(ranks, reports):
            result = report.get("tests", {}).get(name)
            if result is None:
                continue
            attempt = {"world_size": rank, **result}
            attempts.append(attempt)

        failed = next((attempt for attempt in attempts if attempt["status"] in failure_statuses), None)
        passed = next((attempt for attempt in attempts if attempt["status"] == "OK"), None)
        if failed is not None:
            aggregate = {
                "status": failed["status"],
                "message": f'world={failed["world_size"]}: {failed.get("message", failed["status"])}',
            }
        elif passed is not None:
            aggregate = {"status": "OK"}
        else:
            reasons = [
                f'world={attempt["world_size"]}: {attempt.get("message", attempt["status"])}'
                for attempt in attempts
            ]
            aggregate = {"status": "SKIPPED", "message": "; ".join(reasons)}
        aggregate["duration_seconds"] = sum(attempt.get("duration_seconds", 0) for attempt in attempts)
        aggregate["attempts"] = attempts
        payload["tests"][name] = aggregate

    counts: dict[str, int] = {}
    for result in payload["tests"].values():
        counts[result["status"]] = counts.get(result["status"], 0) + 1
    payload["counts"] = counts
    write_reports(output_dir, payload)
    print("M2N_SWEEP_MATRIX_SUMMARY " + json.dumps(counts, sort_keys=True))
    print(f"M2N_SWEEP_MATRIX_REPORT {output_dir / 'summary.json'}")
    return 0 if set(counts).issubset({"OK", "SKIPPED"}) else 1


def run_rank_matrix(args: argparse.Namespace, ranks: list[int], forwarded: list[str], output_dir: Path) -> int:
    if "-N" in forwarded:
        raise SystemExit("M2N_SWEEP_ERROR --rank-matrix cannot be combined with forwarded -N")

    reports: list[dict] = []
    runner = Path(__file__).resolve()
    for rank in ranks:
        rank_output = output_dir / f"world-{rank}"
        command = [
            str(runner),
            "--binary", str(Path(args.binary).resolve()),
            "--output-dir", str(rank_output),
            "--case-timeout", str(args.case_timeout),
            "--startup-timeout", str(args.startup_timeout),
            "--max-startup-retries", str(args.max_startup_retries),
            "--",
            *forwarded,
            "-N", str(rank),
        ]
        print(f"M2N_SWEEP_MATRIX_WORLD world={rank}")
        completed = subprocess.run(command, check=False)
        report_path = rank_output / "summary.json"
        if not report_path.is_file():
            print(f"M2N_SWEEP_ERROR world={rank} produced no report (exit={completed.returncode})")
            return 2
        reports.append(json.loads(report_path.read_text()))

    return aggregate_rank_matrix(output_dir, ranks, reports, args, forwarded)


def stop_process(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()


def run_segment(
    binary: Path,
    forwarded: list[str],
    remaining: list[str],
    segment_log: Path,
    startup_timeout: float,
    case_timeout: float,
) -> tuple[str, str | None, int, dict[str, dict]]:
    command = [str(binary), *forwarded, "--gtest_filter=" + ":".join(remaining)]
    proc = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=True,
    )
    assert proc.stdout is not None
    lines: queue.Queue[str | None] = queue.Queue()

    def read_lines() -> None:
        try:
            for line in proc.stdout:
                lines.put(line)
        finally:
            lines.put(None)

    reader = threading.Thread(target=read_lines, name="gtest-output-reader", daemon=True)
    reader.start()
    started = time.monotonic()
    deadline = started + startup_timeout
    current: str | None = None
    current_started = 0.0
    observed: dict[str, dict] = {}
    outcome = "EXIT"

    with segment_log.open("w", buffering=1) as log:
        log.write("# command: " + " ".join(command) + "\n")
        while True:
            now = time.monotonic()
            if now >= deadline and proc.poll() is None:
                outcome = "CASE_TIMEOUT" if current else "STARTUP_TIMEOUT"
                stop_process(proc)
                break

            try:
                line = lines.get(timeout=max(0.0, min(1.0, deadline - now)))
            except queue.Empty:
                continue
            if line is None:
                proc.wait()
                break
            sys.stdout.write(line)
            sys.stdout.flush()
            log.write(line)
            match = STATUS_RE.match(line.rstrip())
            if not match:
                continue
            status, name = match.groups()
            if name not in remaining:
                continue
            if status == "RUN":
                current = name
                current_started = time.monotonic()
                deadline = current_started + case_timeout
            else:
                elapsed = max(0.0, time.monotonic() - current_started) if current == name else 0.0
                observed[name] = {"status": status, "duration_seconds": elapsed}
                if current == name:
                    current = None
                    deadline = time.monotonic() + startup_timeout

    reader.join(timeout=5)
    return outcome, current, proc.returncode if proc.returncode is not None else -1, observed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", default=str(Path(__file__).with_name("basic_api_test_local")))
    parser.add_argument("--output-dir", default="basic_api_sweep_results")
    parser.add_argument("--case-timeout", type=float, default=30.0)
    parser.add_argument("--startup-timeout", type=float, default=120.0)
    parser.add_argument("--max-startup-retries", type=int, default=2)
    parser.add_argument(
        "--rank-matrix",
        type=parse_rank_matrix,
        help="comma-separated local world sizes; runs one isolated sweep per size and aggregates coverage",
    )
    parser.add_argument("test_args", nargs=argparse.REMAINDER, help="arguments after -- are forwarded to gtest")
    args = parser.parse_args()

    forwarded = args.test_args[1:] if args.test_args[:1] == ["--"] else args.test_args
    if any(value.startswith("--gtest_filter") for value in forwarded):
        parser.error("the sweep runner owns --gtest_filter")
    binary = Path(args.binary).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.rank_matrix is not None:
        return run_rank_matrix(args, args.rank_matrix, forwarded, output_dir)

    listed = subprocess.run(
        [str(binary), *forwarded, "--gtest_list_tests"],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
        timeout=args.startup_timeout,
    )
    if listed.returncode != 0:
        sys.stdout.write(listed.stdout)
        print(f"M2N_SWEEP_ERROR list_tests returned {listed.returncode}")
        return 2
    names = parse_test_list(listed.stdout)
    if not names:
        print("M2N_SWEEP_ERROR no gtest cases discovered")
        return 2

    payload = {
        "schema": 1,
        "started_at": utc_now(),
        "finished_at": None,
        "binary": str(binary),
        "forwarded_args": forwarded,
        "case_timeout_seconds": args.case_timeout,
        "startup_timeout_seconds": args.startup_timeout,
        "segments": [],
        "tests": {},
    }
    for name in names:
        if "DISABLED_" in name:
            payload["tests"][name] = {"status": "SKIPPED", "message": "gtest disabled"}
    write_reports(output_dir, payload)

    startup_failures = 0
    segment = 0
    while True:
        remaining = [name for name in names if name not in payload["tests"]]
        if not remaining:
            break
        segment += 1
        log_path = output_dir / f"segment-{segment:04d}.log"
        outcome, current, returncode, observed = run_segment(
            binary, forwarded, remaining, log_path, args.startup_timeout, args.case_timeout
        )
        payload["tests"].update(observed)
        segment_info = {
            "index": segment,
            "outcome": outcome,
            "returncode": returncode,
            "current_test": current,
            "log": log_path.name,
        }
        payload["segments"].append(segment_info)

        if outcome == "CASE_TIMEOUT" and current:
            payload["tests"][current] = {
                "status": "TIMEOUT",
                "duration_seconds": args.case_timeout,
                "message": f"no terminal gtest status within {args.case_timeout:g}s",
            }
            startup_failures = 0
        elif outcome == "STARTUP_TIMEOUT":
            startup_failures += 1
            if startup_failures > args.max_startup_retries:
                for name in remaining:
                    payload["tests"].setdefault(
                        name, {"status": "NOT_RUN", "message": "environment did not recover before retry limit"}
                    )
                write_reports(output_dir, payload)
                break
        else:
            startup_failures = 0
            if current and current not in payload["tests"]:
                payload["tests"][current] = {
                    "status": "CRASH",
                    "message": f"process exited {returncode} before terminal gtest status",
                }
            elif returncode != 0 and not observed:
                # No case can be blamed when the process fails before [ RUN ].
                startup_failures += 1
                if startup_failures > args.max_startup_retries:
                    for name in remaining:
                        payload["tests"].setdefault(
                            name, {"status": "NOT_RUN", "message": f"startup exited {returncode}"}
                        )
                    write_reports(output_dir, payload)
                    break
        write_reports(output_dir, payload)

    payload["finished_at"] = utc_now()
    counts: dict[str, int] = {}
    for result in payload["tests"].values():
        counts[result["status"]] = counts.get(result["status"], 0) + 1
    payload["counts"] = counts
    write_reports(output_dir, payload)
    print("M2N_SWEEP_SUMMARY " + json.dumps(counts, sort_keys=True))
    print(f"M2N_SWEEP_REPORT {output_dir / 'summary.json'}")
    return 0 if set(counts).issubset({"OK", "SKIPPED"}) else 1


if __name__ == "__main__":
    raise SystemExit(main())
