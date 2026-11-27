import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, "examples")


def run_script(path, *args):
    finished = subprocess.run([sys.executable, path, *args], cwd=ROOT,
                              capture_output=True, text=True, encoding="utf-8")
    return finished.returncode, finished.stdout + finished.stderr


def run(script, *args):
    return run_script(os.path.join(EXAMPLES, script), *args)


def certificate(folder, name="mix"):
    path = os.path.join(folder, "certificate.json")
    code, output = run_script(os.path.join(ROOT, "run.py"), "solve", name, "--cert", path)
    assert code == 0, output
    return path


class WalkthroughTests(unittest.TestCase):
    def test_it_solves_and_audits(self):
        code, output = run("walkthrough.py")
        self.assertEqual(code, 0, output)
        self.assertIn("benches     7/2", output)
        self.assertIn("objective   223/2", output)
        self.assertIn("10*23/4 + 12*9/2 = 223/2", output)
        self.assertEqual(output.count("[ok  ]"), 6)

    def test_it_breaks_its_own_certificate(self):
        code, output = run("walkthrough.py")
        self.assertEqual(code, 0, output)
        self.assertIn("objective raised by one: 1 check(s) failed", output)


class PlantTests(unittest.TestCase):
    def test_it_shows_the_tree(self):
        code, output = run("plant.py")
        self.assertEqual(code, 0, output)
        self.assertIn("linear relaxation   91/4", output)
        self.assertIn("integer-optimal after 3 nodes", output)
        self.assertIn("closed: the relaxation is already whole", output)
        self.assertIn("closed: bound 22 cannot beat 22", output)


class ForeignCheckTests(unittest.TestCase):
    def test_it_accepts_a_real_certificate(self):
        with tempfile.TemporaryDirectory() as folder:
            path = certificate(folder)
            code, output = run("foreign_check.py", path)
        self.assertEqual(code, 0, output)
        self.assertIn("ACCEPTED: 21 is optimal", output)

    def test_it_rejects_a_raised_objective(self):
        with tempfile.TemporaryDirectory() as folder:
            path = certificate(folder)
            with open(path, "r", encoding="utf-8") as handle:
                document = json.load(handle)
            document["claim"]["objective"] = "22"
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(document, handle)
            code, output = run("foreign_check.py", path)
        self.assertEqual(code, 1, output)
        self.assertIn("claims 22 but the point evaluates to 21", output)

    def test_it_rejects_a_moved_point(self):
        with tempfile.TemporaryDirectory() as folder:
            path = certificate(folder)
            with open(path, "r", encoding="utf-8") as handle:
                document = json.load(handle)
            document["witness"]["x"]["tables"] = "4"
            document["claim"]["objective"] = "25"
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(document, handle)
            code, output = run("foreign_check.py", path)
        self.assertEqual(code, 1, output)
        self.assertIn("row finishing", output)

    def test_it_refuses_a_kind_it_does_not_know(self):
        with tempfile.TemporaryDirectory() as folder:
            path = certificate(folder, "knapsack")
            code, output = run("foreign_check.py", path)
        self.assertEqual(code, 2, output)
        self.assertIn("only knows 'optimal'", output)

    def test_it_refuses_a_file_that_is_not_a_certificate(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "other.json")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write('{"hello": 1}')
            code, output = run("foreign_check.py", path)
        self.assertEqual(code, 2, output)
        self.assertIn("not a facet certificate", output)


if __name__ == "__main__":
    unittest.main()
