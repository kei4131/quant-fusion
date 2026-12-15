"""Synthetic acceptance and read-only legacy probes. Pass --record only in a research checkout."""

import argparse
import sys
import unittest
import time
import platform
import json
import test_r01
import run as R


class Report(unittest.TextTestResult):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.passed = []

    def addSuccess(self, test):
        super().addSuccess(test)
        self.passed.append(test.id())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_r01)
    wall, cpu = time.perf_counter(), time.process_time()
    res = unittest.TextTestRunner(resultclass=Report, verbosity=2).run(suite)
    summary = dict(
        tests=res.testsRun,
        passed=len(res.passed),
        failed=len(res.failures),
        errors=len(res.errors),
        skipped=len(res.skipped),
        seconds=time.perf_counter() - wall,
        cpu_seconds=time.process_time() - cpu,
        platform=platform.system(),
        versions=R.versions(),
        freeze=R.locked(),
    )
    print(json.dumps(summary, indent=2))
    if args.record:
        summary.update(
            success=res.passed,
            exceptions=[
                (test.id(), info)
                for test, info in res.failures + res.errors + res.skipped
            ],
        )
        (R.HERE / "results/tests.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf8"
        )
    sys.exit(int(len(res.passed) != res.testsRun or not res.testsRun))
