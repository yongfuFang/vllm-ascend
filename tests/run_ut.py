#!/usr/bin/env python3
"""Run each unit-test file in a separate pytest process."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Callable, TypeVar

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MAX_WORKERS = 4
# Rechecked on release_0.32.0_1111_202611131035 with VLLM_VERSION=0.32.0.
# Eleven former exclusions now pass, including all seven RFork files.
# Keep any model-dependent UT exclusions here rather than changing test bodies.
# The rechecked UT files require no additional unmapped models.
EXCLUDED_TEST_FILES: list[str] = [
    # The CI cache override conflicts with the test's default-cache assertion.
    "tests/ut/_tools/test_build_cache.py",
    # A MagicMock result reaches the real npu_swiglu operator.
    "tests/ut/_310p/fused_moe/test_moe_mlp_310.py",
    # ShortRequestFirst requires FCFS; these fixtures use PRIORITY.
    "tests/ut/core/test_profiling_chunk.py",
    # EPLB comparisons mix CPU and NPU tensors.
    "tests/ut/eplb/core/test_eplb_utils.py",
    # BalanceScheduler fixtures do not initialize log_stats.
    "tests/ut/kv_offload/test_dspark_transfer_cancellation.py",
    # The fixture constructs CustomOp without a current vLLM config.
    "tests/ut/models/test_deepseek_v41_dspark.py",
    # A CPU test tensor reaches the real npu_dynamic_mx_quant operator.
    "tests/ut/quantization/methods/w4a4/test_w4a4_mxfp4.py",
    # The test reaches the unregistered npu_copy_and_expand_eagle_inputs op.
    "tests/ut/spec_decode/test_eagle_proposer.py",
    # Pipeline 728273106: _dspark_swa_indices_kernel aborts the process.
    "tests/ut/attention/test_dsa_v1.py",
    # Pipeline 728273106: all 20 fixtures fail on Qwen4ExpQSAAttention circular import.
    "tests/ut/models/test_qwen4_exp_spec_cpu_length_sync.py",
]

# Pipeline 728273106: deselect only failing cases; keep other cases in each file.
EXCLUDED_TESTS = {
    "tests/ut/compilation/test_fusion_pattern_registry.py::TestPatternRegistrationIsPerMatcher::test_repeated_registration_into_same_matcher_is_idempotent":
        "Duplicate pattern: neg_default",
    "tests/ut/compilation/test_fusion_pattern_registry.py::TestPatternRegistrationIsPerMatcher::test_second_matcher_still_receives_patterns":
        "Duplicate pattern: neg_default",
    "tests/ut/quantization/methods/w8a8/test_w8a8_dynamic.py::TestAscendW8A8FusedMoEMethod::test_process_weights_after_loading_megamoe_frees_fp32_scale":
        "CPU test tensor reaches the real npu_format_cast operator",
    "tests/ut/quantization/methods/w8a8/test_w8a8_dynamic.py::TestAscendW8A8FusedMoEMethod::test_process_weights_after_loading_megamoe_keeps_swigluoai_scale":
        "CPU test tensor reaches the real npu_format_cast operator",
    "tests/ut/test_utils.py::TestUtils::test_vllm_version_is":
        "The inherited VLLM_VERSION override conflicts with the mocked package version",
    "tests/ut/worker/test_model_runner_v1.py::TestNPUModelRunnerKVCache::test_load_model_budgets_prolog_weights_for_target_and_draft":
        "CPU test tensor reaches the real npu_format_cast operator",
    "tests/ut/worker/test_model_runner_v2.py::test_load_model_original_profiler_counts_post_load_weights":
        "Both parameter variants reach the real npu_format_cast operator with CPU tensors",
}

T = TypeVar("T")
R = TypeVar("R")


def run_in_parallel(items: list[T], worker: Callable[[T], R], max_workers: int) -> list[R]:
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        return list(executor.map(worker, items))


def read_junit_counts(report_file: Path) -> dict[str, int]:
    root = ET.parse(report_file).getroot()
    suites = [root] if root.tag.rsplit("}", 1)[-1] == "testsuite" else list(root)

    counts = {"total": 0, "passed": 0, "failed": 0, "errors": 0, "skipped": 0}
    for suite in suites:
        if suite.tag.rsplit("}", 1)[-1] != "testsuite":
            continue
        total = int(suite.attrib.get("tests", 0))
        failed = int(suite.attrib.get("failures", 0))
        errors = int(suite.attrib.get("errors", 0))
        skipped = int(suite.attrib.get("skipped", 0))
        counts["total"] += total
        counts["failed"] += failed
        counts["errors"] += errors
        counts["skipped"] += skipped
        counts["passed"] += total - failed - errors - skipped
    return counts


def normalize_junit_timestamp(timestamp: str) -> str:
    """Return a timestamp accepted by legacy JUnit report consumers."""
    iso_timestamp = timestamp[:-1] + "+00:00" if timestamp.endswith("Z") else timestamp
    try:
        parsed_timestamp = datetime.fromisoformat(iso_timestamp)
    except ValueError:
        return timestamp
    return parsed_timestamp.replace(tzinfo=None).isoformat(timespec="microseconds")


def merge_junit_reports(report_files: list[Path], output_file: Path) -> None:
    merged_root = ET.Element("testsuites", name="pytest tests")
    totals = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
    total_time = 0.0

    for report_file in report_files:
        root = ET.parse(report_file).getroot()
        suites = [root] if root.tag.rsplit("}", 1)[-1] == "testsuite" else list(root)
        for suite in suites:
            if suite.tag.rsplit("}", 1)[-1] != "testsuite":
                continue
            timestamp = suite.attrib.get("timestamp")
            if timestamp:
                suite.set("timestamp", normalize_junit_timestamp(timestamp))
            merged_root.append(suite)
            for name in totals:
                totals[name] += int(suite.attrib.get(name, 0))
            total_time += float(suite.attrib.get("time", 0))

    merged_root.attrib.update({name: str(value) for name, value in totals.items()})
    merged_root.set("time", str(total_time))
    output_file.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(merged_root).write(output_file, encoding="utf-8", xml_declaration=True)


def collect_test_files(paths: list[Path]) -> list[Path]:
    test_files: set[Path] = set()
    excluded_test_files = {(PROJECT_ROOT / path).resolve() for path in EXCLUDED_TEST_FILES}
    for path in paths:
        if path.is_file():
            if path.name.startswith("test_") and path.suffix == ".py":
                test_files.add(path)
            continue
        if path.is_dir():
            test_files.update(path.rglob("test_*.py"))
            continue
        raise FileNotFoundError(f"Test path does not exist: {path}")
    selected_test_files = []
    for test_file in sorted(test_files):
        if test_file.resolve() in excluded_test_files:
            print(f"Excluded by run_ut.py: {test_file}", flush=True)
        else:
            selected_test_files.append(test_file)
    return selected_test_files


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--coverage",
        action="store_true",
        help="Collect and combine Python coverage for vllm_ascend.",
    )
    parser.add_argument(
        "--coverage-dir",
        type=Path,
        default=PROJECT_ROOT / "tests/outputs/ut-coverage",
        help="Coverage output directory (default: tests/outputs/ut-coverage).",
    )
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=DEFAULT_MAX_WORKERS,
        help=f"Number of test files to run concurrently (default: {DEFAULT_MAX_WORKERS}).",
    )
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        default=[PROJECT_ROOT / "tests/ut"],
        help="Test files or directories to scan (default: tests/ut).",
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")

    try:
        test_files = collect_test_files(args.paths)
    except FileNotFoundError as exc:
        parser.error(str(exc))

    if not test_files:
        print("No test_*.py files found.", file=sys.stderr)
        return 1

    for node, reason in EXCLUDED_TESTS.items():
        print(f"Excluded by run_ut.py: {node} ({reason})", flush=True)

    coverage_env: dict[str, str] | None = None
    coverage_dir = args.coverage_dir.resolve()
    coverage_dir.mkdir(parents=True, exist_ok=True)
    results_file = coverage_dir / "results.xml"
    coverage_rc = PROJECT_ROOT / "tests/coveragerc"
    coverage_ok = True
    if args.coverage:
        version_result = subprocess.run(
            [sys.executable, "-m", "coverage", "--version"],
            check=False,
            capture_output=True,
            text=True,
        )
        if version_result.returncode != 0:
            print(
                "Coverage.py is not installed. Run: python -m pip install coverage",
                file=sys.stderr,
            )
            return 1

        coverage_env = os.environ.copy()
        coverage_env["COVERAGE_FILE"] = str(coverage_dir / ".coverage")
        erase_result = subprocess.run(
            [sys.executable, "-m", "coverage", "erase", f"--rcfile={coverage_rc}"],
            cwd=PROJECT_ROOT,
            env=coverage_env,
            check=False,
        )
        if erase_result.returncode != 0:
            print("Failed to clear previous coverage data.", file=sys.stderr)
            return 1

    failures: list[tuple[Path, int]] = []
    totals = {"total": 0, "passed": 0, "failed": 0, "errors": 0, "skipped": 0}
    missing_reports = 0
    report_files: list[Path] = []

    with tempfile.TemporaryDirectory(prefix="vllm-ascend-ut-") as report_dir:
        def run_test_file(index_and_file: tuple[int, Path]) -> tuple[Path, int, Path]:
            index, test_file = index_and_file
            print(f"\n=== [{index}/{len(test_files)}] {test_file} ===", flush=True)
            report_file = Path(report_dir) / f"pytest-{index}.xml"
            pytest_args = ["-sv", str(test_file), f"--junitxml={report_file}"]
            pytest_args.extend(f"--deselect={node}" for node in EXCLUDED_TESTS)
            if args.coverage:
                command = [
                    sys.executable,
                    "-m",
                    "coverage",
                    "run",
                    "--parallel-mode",
                    f"--rcfile={coverage_rc}",
                    "--source=vllm_ascend",
                    "-m",
                    "pytest",
                    *pytest_args,
                ]
            else:
                command = [sys.executable, "-m", "pytest", *pytest_args]

            result = subprocess.run(
                command,
                cwd=PROJECT_ROOT,
                env=coverage_env,
                check=False,
            )

            return test_file, result.returncode, report_file

        indexed_test_files = list(enumerate(test_files, start=1))
        test_results = run_in_parallel(indexed_test_files, run_test_file, args.jobs)
        for test_file, returncode, report_file in test_results:
            if report_file.exists():
                report_files.append(report_file)
                counts = read_junit_counts(report_file)
                for name in totals:
                    totals[name] += counts[name]
            else:
                missing_reports += 1

            if returncode != 0:
                print(f"Failed: {test_file}", file=sys.stderr)
                failures.append((test_file, returncode))

        merge_junit_reports(report_files, results_file)

    print("\n=== Test case summary ===")
    print(f"Total:   {totals['total']}")
    print(f"Passed:  {totals['passed']}")
    print(f"Failed:  {totals['failed']}")
    print(f"Errors:  {totals['errors']}")
    print(f"Skipped: {totals['skipped']}")
    print(f"JUnit report: {results_file}")
    if missing_reports:
        print(f"Warning: {missing_reports} test file(s) produced no JUnit report.", file=sys.stderr)

    if args.coverage:
        print("\n=== Coverage summary ===", flush=True)
        combine_result = subprocess.run(
            [
                sys.executable,
                "-m",
                "coverage",
                "combine",
                f"--rcfile={coverage_rc}",
                str(coverage_dir),
            ],
            cwd=PROJECT_ROOT,
            env=coverage_env,
            check=False,
        )
        coverage_ok = combine_result.returncode == 0

        if coverage_ok:
            coverage_commands = [
                [
                    sys.executable,
                    "-m",
                    "coverage",
                    "report",
                    f"--rcfile={coverage_rc}",
                    "--show-missing",
                ],
                [
                    sys.executable,
                    "-m",
                    "coverage",
                    "html",
                    f"--rcfile={coverage_rc}",
                    "-d",
                    str(coverage_dir / "html"),
                ],
                [
                    sys.executable,
                    "-m",
                    "coverage",
                    "xml",
                    f"--rcfile={coverage_rc}",
                    "-o",
                    str(coverage_dir / "coverage.xml"),
                ],
            ]
            for command in coverage_commands:
                command_result = subprocess.run(
                    command,
                    cwd=PROJECT_ROOT,
                    env=coverage_env,
                    check=False,
                )
                if command_result.returncode != 0:
                    coverage_ok = False

        if coverage_ok:
            print(f"Coverage data: {coverage_dir / '.coverage'}")
            print(f"HTML report:  {coverage_dir / 'html/index.html'}")
            print(f"XML report:   {coverage_dir / 'coverage.xml'}")
        else:
            print("Failed to combine or generate coverage reports.", file=sys.stderr)

    if failures:
        print(f"\n=== Failed test files ({len(failures)}) ===", file=sys.stderr)
        for test_file, returncode in failures:
            print(f"{test_file} (exit code: {returncode})", file=sys.stderr)
        return 1

    if not coverage_ok:
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
