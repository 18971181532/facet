import contextlib
import io
import json
import os
import tempfile
import unittest

from facet import cli, library

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LP = os.path.join(HERE, "problems", "blend.lp")


def run(*argv):
    """Call the entry point and capture everything it said."""
    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(list(argv))
    return code, out.getvalue(), err.getvalue()


class ParserTests(unittest.TestCase):
    def test_no_command_is_a_usage_error(self):
        with self.assertRaises(SystemExit) as caught:
            run()
        self.assertEqual(caught.exception.code, 2)

    def test_version_prints_and_exits_zero(self):
        with self.assertRaises(SystemExit) as caught:
            run("--version")
        self.assertEqual(caught.exception.code, 0)

    def test_an_unknown_subcommand_is_refused(self):
        with self.assertRaises(SystemExit):
            run("optimise", "mix")

    def test_a_missing_model_is_a_usage_error(self):
        code, _, err = run("solve", "no-such-problem-anywhere")
        self.assertEqual(code, cli.EXIT_USAGE)
        self.assertIn("facet:", err)


class SolveTests(unittest.TestCase):
    def test_a_builtin_solves_and_audits_itself(self):
        code, out, _ = run("solve", "mix")
        self.assertEqual(code, cli.EXIT_OK)
        self.assertIn("optimal", out)
        self.assertIn("objective    21", out)
        self.assertIn("all passed", out)

    def test_the_audit_counts_its_checks(self):
        _, out, _ = run("solve", "mix")
        audit = [line for line in out.splitlines() if "audit" in line][0]
        self.assertIn("6 checks", audit)

    def test_no_check_skips_the_audit(self):
        code, out, _ = run("solve", "mix", "--no-check")
        self.assertEqual(code, cli.EXIT_OK)
        self.assertNotIn("audit", out)

    def test_json_prints_a_certificate(self):
        code, out, _ = run("solve", "mix", "--json")
        self.assertEqual(code, cli.EXIT_OK)
        document = json.loads(out)
        self.assertEqual(document["format"], "facet-certificate")
        self.assertEqual(document["kind"], "optimal")
        self.assertEqual(document["claim"]["objective"], "21")

    def test_json_for_an_infeasible_model_carries_no_point(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "impossible.lp")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("Minimize\n obj: x\nSubject To\n"
                             " c1: x >= 5\n c2: x <= 4\nEnd\n")
            code, out, _ = run("solve", path, "--json")
        self.assertEqual(code, cli.EXIT_OK)
        document = json.loads(out)
        self.assertEqual(document["kind"], "infeasible")
        self.assertNotIn("x", document["witness"])

    def test_an_integer_program_reports_its_nodes(self):
        code, out, _ = run("solve", "knapsack")
        self.assertEqual(code, cli.EXIT_OK)
        self.assertIn("integer-optimal", out)
        self.assertIn("nodes", out)

    def test_an_lp_file_is_read_from_disk(self):
        code, out, _ = run("solve", LP)
        self.assertEqual(code, cli.EXIT_OK)
        self.assertIn("220/3", out)


class CertificateFileTests(unittest.TestCase):
    def test_solve_writes_and_verify_reads(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "mix.json")
            code, out, _ = run("solve", "mix", "--cert", path)
            self.assertEqual(code, cli.EXIT_OK)
            self.assertIn("written", out)
            self.assertTrue(os.path.exists(path))

            code, out, _ = run("verify", path)
            self.assertEqual(code, cli.EXIT_OK)
            self.assertIn("all checks passed", out)
            self.assertEqual(out.count("[ok  ]"), 6)

    def test_verify_can_be_pinned_to_a_problem(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "mix.json")
            run("solve", "mix", "--cert", path)
            code, _, _ = run("verify", path, "--problem", "mix")
            self.assertEqual(code, cli.EXIT_OK)

    def test_verify_against_the_wrong_problem_fails(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "mix.json")
            run("solve", "mix", "--cert", path)
            code, _, _ = run("verify", path, "--problem", "blend")
            self.assertEqual(code, cli.EXIT_BAD)

    def test_a_raised_objective_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "mix.json")
            run("solve", "mix", "--cert", path)
            with open(path, "r", encoding="utf-8") as handle:
                document = json.load(handle)
            document["claim"]["objective"] = str(int(document["claim"]["objective"]) + 1)
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(document, handle)
            code, out, _ = run("verify", path)
            self.assertEqual(code, cli.EXIT_BAD)
            self.assertIn("1 check(s) failed", out)
            self.assertIn("claimed 22, computed 21", out)

    def test_garbage_is_not_a_certificate(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "junk.json")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write('{"format": "something-else"}\n')
            code, _, err = run("verify", path)
            self.assertEqual(code, cli.EXIT_USAGE)
            self.assertIn("not a facet certificate", err)

    def test_a_missing_certificate_file_is_a_usage_error(self):
        code, _, err = run("verify", "does-not-exist.json")
        self.assertEqual(code, cli.EXIT_USAGE)
        self.assertIn("facet:", err)


class ReportTests(unittest.TestCase):
    def test_sensitivity_prints_the_table(self):
        code, out, _ = run("sensitivity", "blend")
        self.assertEqual(code, cli.EXIT_OK)
        self.assertIn("shadow price", out)
        self.assertIn("164/25", out)

    def test_vertices_lists_corners_and_marks_the_best(self):
        code, out, _ = run("vertices", "mix")
        self.assertEqual(code, cli.EXIT_OK)
        self.assertIn("6 vertices", out)
        self.assertIn("<- best", out)

    def test_vertices_refuses_three_variables(self):
        code, _, err = run("vertices", "diet")
        self.assertEqual(code, cli.EXIT_USAGE)
        self.assertIn("two variables", err)

    def test_plot_writes_a_png(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "mix.png")
            code, out, _ = run("plot", "mix", "-o", path)
            self.assertEqual(code, cli.EXIT_OK)
            self.assertIn("wrote", out)
            with open(path, "rb") as handle:
                self.assertTrue(handle.read(8).startswith(b"\x89PNG"))

    def test_plot_refuses_three_variables(self):
        with tempfile.TemporaryDirectory() as folder:
            code, _, err = run("plot", "diet", "-o", os.path.join(folder, "x.png"))
        self.assertEqual(code, cli.EXIT_USAGE)
        self.assertIn("two variables", err)

    def test_list_names_every_problem(self):
        code, out, _ = run("list")
        self.assertEqual(code, cli.EXIT_OK)
        for name in library.names():
            self.assertIn(name, out)

    def test_demo_runs_one(self):
        code, out, _ = run("demo", "certify")
        self.assertEqual(code, cli.EXIT_OK)
        self.assertIn("claims:", out)
        self.assertIn("A certificate, and the audit", out)

    def test_demo_runs_all_of_them(self):
        code, out, _ = run("demo")
        self.assertEqual(code, cli.EXIT_OK)
        self.assertEqual(out.count("claims:"), 8)

    def test_an_unknown_demo_is_a_usage_error(self):
        code, _, err = run("demo", "nope")
        self.assertEqual(code, cli.EXIT_USAGE)
        self.assertIn("unknown demonstration", err)

    def test_bench_times_every_problem(self):
        code, out, _ = run("bench", "--repeat", "1")
        self.assertEqual(code, cli.EXIT_OK)
        self.assertIn("klee-minty", out)
        self.assertIn("integer-optimal", out)

    def test_fuzz_checks_every_certificate_it_makes(self):
        code, out, _ = run("fuzz", "--count", "40", "--seed", "5")
        self.assertEqual(code, cli.EXIT_OK)
        self.assertIn("40 linear programs", out)
        self.assertIn("all 40 certificates check out", out)

    def test_fuzz_can_hunt_integer_programs(self):
        code, out, _ = run("fuzz", "--count", "10", "--seed", "5", "--integers")
        self.assertEqual(code, cli.EXIT_OK)
        self.assertIn("integer programs", out)
        self.assertIn("certificates check out", out)


if __name__ == "__main__":
    unittest.main()
