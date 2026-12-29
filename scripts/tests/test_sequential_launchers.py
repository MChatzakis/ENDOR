"""Run the real build, run and index scripts with a stand-in for cmake, the torch environment's Python,
every runner and the index program, and check what they call and in which order."""

import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
# Each method's build folder and runner.
RUNNERS = {
    "Quake": ("Quake", "endor_quake_runner"),
    "ConANN": ("ConANN", "endor_conann_runner"),
    "Ada-Ef": ("Ada-Ef", "endor_ada_ef_runner"),
    "Ada-Ef-faiss": ("Ada-Ef-faiss", "endor_ada_ef_faiss_runner"),
    "ANNiE-simple": ("ANNiE", "endor_annie_simple_runner"),
    "ANNiE-quantile": ("ANNiE", "endor_annie_quantile_runner"),
    "ANNiE-simple-faiss": ("ANNiE-faiss", "endor_annie_simple_faiss_runner"),
    "ANNiE-quantile-faiss": ("ANNiE-faiss", "endor_annie_quantile_faiss_runner"),
    "REM-HNSW": ("REM", "endor_rem_hnsw_runner"),
    "REM-IVF": ("REM", "endor_rem_ivf_runner"),
    "PiP": ("PiP", "endor_pip_runner"),
    "PiP-faiss": ("PiP-faiss", "endor_pip_faiss_runner"),
    "LIRA": ("LIRA", "endor_lira_runner"),
    "LAET-IVF": ("LAET", "endor_laet_ivf_runner"),
    "LAET-HNSW": ("LAET", "endor_laet_hnsw_runner"),
    "Auncel": ("Auncel", "endor_auncel_runner"),
    "PCE-IVFPQ": ("PCE-IVFPQ", "endor_pce_ivfpq_runner"),
    "QBAT-IVF": ("QBAT", "endor_qbat_ivf_runner"),
    "DARTH+-HNSW": ("DARTH", "endor_darth_plus_hnsw_runner"),
    "DARTH+-IVF": ("DARTH", "endor_darth_plus_ivf_runner"),
    "DARTH+LB-HNSW": ("DARTH", "endor_darth_plus_lb_hnsw_runner"),
    "DARTH+LB-IVF": ("DARTH", "endor_darth_plus_lb_ivf_runner"),
    "PatienceEE-IVF": ("PatienceEE", "endor_patienceee_ivf_runner"),
    "SPANN-IVF": ("SPANN", "endor_spann_ivf_runner"),
}

# The stand-in logs its own name, except for the torch environment's Python, and fails when its
# name is ENDOR_TEST_FAIL. As Python it answers the build script's torch query.
STAND_IN = """#!/usr/bin/env bash
name=$(basename "$0")
if [[ "$name" == python ]]; then echo /unused-torch-prefix; exit 0; fi
echo "$name" >> "$ENDOR_TEST_LOG"
if [[ "$name" == endor_*_runner ]]; then echo "$ENDOR_PREPARATION_SCOPE" >> "$ENDOR_TEST_LOG.scopes"; fi
if [[ "$name" == "$ENDOR_TEST_FAIL" ]]; then exit 23; fi
"""

# numactl's stand-in (NUMA_POLICY): it drops its options, logs the program it starts in
# ENDOR_TEST_LOG.numactl, then starts it.
NUMACTL_STAND_IN = """#!/usr/bin/env bash
while [[ $# -gt 0 && "$1" == --* ]]; do shift; done
if [[ $# -eq 0 ]]; then exit 0; fi
basename "$1" >> "$ENDOR_TEST_LOG.numactl"
exec "$@"
"""


def builds(methods):
    """The cmake calls for building these methods: the shared Faiss's configure, build and install
    and the index builder's configure and build, first, then two per build folder."""
    folders = {RUNNERS[method][0] for method in methods}
    return ["cmake"] * (5 + 2 * len(folders))


def runs(methods):
    return [RUNNERS[method][1] for method in methods]


class SequentialLaunchers(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="endor-sequential-")
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.log = self.directory / "calls.log"
        stand_in = self.directory / "stand_in.sh"
        stand_in.write_text(STAND_IN)
        stand_in.chmod(0o755)
        commands = self.directory / "commands"
        commands.mkdir()
        (commands / "cmake").symlink_to(stand_in)
        (commands / "numactl").write_text(NUMACTL_STAND_IN)
        (commands / "numactl").chmod(0o755)
        build = self.directory / "build with spaces"
        for folder, runner in RUNNERS.values():
            (build / folder).mkdir(parents=True, exist_ok=True)
            (build / folder / runner).symlink_to(stand_in)
        (build / "index_builder").mkdir()
        (build / "index_builder/endor_create_all_indexes").symlink_to(stand_in)
        (build / "index_builder/endor_build_index").symlink_to(stand_in)
        self.build = build
        torch_environment = self.directory / "torch-env"
        (torch_environment / "bin").mkdir(parents=True)
        (torch_environment / "bin/python").symlink_to(stand_in)
        self.config = self.directory / "config with spaces.sh"
        self.config.write_text(
            f"source {shlex.quote(str(ROOT / 'experiments/endor.conf'))}\n"
            f"BUILD_DIR={shlex.quote(str(build))}\n"
            f"TORCH_ENV_DIRECTORY={shlex.quote(str(torch_environment))}\n"
            f"INDEX_DIR={shlex.quote(str(self.directory / 'index'))}\n"
            f"WORK_DIR={shlex.quote(str(self.directory / 'work with spaces'))}\n"
            # run_endor.sh writes its sweep record there.
            f"RESULTS_DIR={shlex.quote(str(self.directory / 'results'))}\n"
            # One dataset unless a test sets more; the default config has several.
            "DATASETS=GLOVE1M\n"
            "BUILD_JOBS=2\n"
        )
        self.path = str(commands) + os.pathsep + os.environ["PATH"]

    def configure(self, text):
        with self.config.open("a") as config:
            config.write(text)

    def launch(self, script, *methods, fail="", skip_build=False):
        """Run a script; return its exit code and the programs it called, in order."""
        environment = {**os.environ, "PATH": self.path, "ENDOR_TEST_LOG": str(self.log), "ENDOR_TEST_FAIL": fail,
                       "ENDOR_SKIP_BUILD": "1" if skip_build else ""}
        result = subprocess.run(["bash", str(ROOT / script), str(self.config), *methods], cwd=self.directory,
                                env=environment, capture_output=True, text=True, timeout=30)
        calls = self.log.read_text().split() if self.log.exists() else []
        return result.returncode, calls

    def test_builds_everything_then_runs_the_configured_order(self):
        # Deliberately differ from the default order, including both REM variants.
        methods = ["REM-IVF", "ANNiE-quantile", "ConANN", "Quake", "Ada-Ef", "REM-HNSW",
                   "ANNiE-simple", "LAET-HNSW", "PiP", "Auncel", "LAET-IVF", "LIRA", "PCE-IVFPQ", "QBAT-IVF"]
        self.configure(f"METHODS={shlex.quote(' '.join(methods))}\n")
        code, calls = self.launch("experiments/run_endor.sh")
        self.assertEqual(code, 0)
        self.assertEqual(calls, builds(methods) + runs(methods))

    def test_selected_methods_replace_configured_ones(self):
        methods = ["PiP", "REM-IVF", "REM-HNSW"]
        code, calls = self.launch("experiments/run_endor.sh", *methods)
        self.assertEqual(code, 0)
        self.assertEqual(calls, builds(methods) + runs(methods))

    def test_each_dataset_runs_in_turn(self):
        self.configure('METHODS="PiP Quake"\nDATASETS="GLOVE1M GIST1M"\n')
        code, calls = self.launch("experiments/run_endor.sh")
        self.assertEqual(code, 0)
        self.assertEqual(calls, builds(["PiP", "Quake"]) + runs(["PiP", "PiP", "Quake", "Quake"]))

    def test_preparation_scope_is_fresh_per_sweep(self):
        self.configure('METHODS="ANNiE-simple ANNiE-quantile"\n')
        self.assertEqual(self.launch("experiments/run_endor.sh")[0], 0)
        first = Path(str(self.log) + ".scopes").read_text().splitlines()
        self.assertEqual(len(set(first)), 1)
        self.assertTrue(Path(first[0]).is_dir())
        self.assertEqual(self.launch("experiments/run_endor.sh")[0], 0)
        all_scopes = Path(str(self.log) + ".scopes").read_text().splitlines()
        self.assertNotEqual(all_scopes[-1], first[0])
        self.assertEqual(all_scopes[-1], all_scopes[-2])

    def test_failure_stops_the_sweep(self):
        self.configure('METHODS="ConANN Quake"\n')
        code, calls = self.launch("experiments/run_endor.sh", fail="endor_conann_runner")
        self.assertEqual(code, 23)
        self.assertEqual(calls, builds(["ConANN", "Quake"]) + runs(["ConANN"]))

    def test_unknown_method_stops_before_running(self):
        code, calls = self.launch("experiments/run_endor.sh", "PiP", "NoSuchMethod")
        self.assertEqual(code, 2)
        self.assertEqual(calls, builds(["PiP"]))

    def test_build_all_builds_each_folder_once(self):
        code, calls = self.launch("experiments/build_endor.sh")
        self.assertEqual(code, 0)
        # The default METHODS: every method but the -faiss variants, which it does not run.
        self.assertEqual(calls, builds([method for method in RUNNERS if not method.endswith("-faiss")]))

    def test_create_all_indexes_runs_on_each_dataset(self):
        # The shared Faiss and the index programs: five cmake calls, then one run per dataset.
        self.configure('DATASETS="GLOVE1M GIST1M"\n')
        code, calls = self.launch("experiments/create_all_indexes.sh")
        self.assertEqual(code, 0)
        self.assertEqual(calls, ["cmake"] * 5 + ["endor_create_all_indexes"] * 2)

    def test_create_all_indexes_selected_datasets_replace_configured_ones(self):
        code, calls = self.launch("experiments/create_all_indexes.sh", "DEEP10M")
        self.assertEqual(code, 0)
        self.assertEqual(calls, ["cmake"] * 5 + ["endor_create_all_indexes"])

    def test_skip_build_runs_without_cmake(self):
        methods = ["PiP", "REM-IVF", "REM-HNSW", "DARTH+-IVF"]
        code, calls = self.launch("experiments/run_endor.sh", *methods, skip_build=True)
        self.assertEqual(code, 0)
        self.assertEqual(calls, runs(methods))

    def test_skip_build_stops_on_unknown_method_before_running(self):
        code, calls = self.launch("experiments/run_endor.sh", "PiP", "NoSuchMethod", skip_build=True)
        self.assertEqual(code, 2)
        self.assertEqual(calls, [])

    def test_skip_build_stops_on_missing_runner_before_running(self):
        (self.build / "REM/endor_rem_hnsw_runner").unlink()
        code, calls = self.launch("experiments/run_endor.sh", "PiP", "REM-IVF", skip_build=True)
        self.assertEqual(code, 2)
        self.assertEqual(calls, [])

    def test_create_all_indexes_skip_build_runs_without_cmake(self):
        code, calls = self.launch("experiments/create_all_indexes.sh", "DEEP10M", skip_build=True)
        self.assertEqual(code, 0)
        self.assertEqual(calls, ["endor_create_all_indexes"])

    def test_runners_and_index_programs_run_under_the_numa_policy(self):
        methods = ["PiP", "REM-IVF"]
        self.assertEqual(self.launch("experiments/run_endor.sh", *methods, skip_build=True)[0], 0)
        self.assertEqual(self.launch("experiments/create_all_indexes.sh", "DEEP10M", skip_build=True)[0], 0)
        started = Path(str(self.log) + ".numactl").read_text().split()
        # The check before the sweep, the sweep record's numactl --show, each runner, then the index program.
        self.assertEqual(started, ["true", "numactl"] + runs(methods) + ["endor_create_all_indexes"])

    def test_empty_numa_policy_runs_the_programs_directly(self):
        self.configure('NUMA_POLICY=""\n')
        code, calls = self.launch("experiments/run_endor.sh", "PiP", skip_build=True)
        self.assertEqual(code, 0)
        self.assertEqual(calls, runs(["PiP"]))
        self.assertFalse(Path(str(self.log) + ".numactl").exists())


if __name__ == "__main__":
    unittest.main()
