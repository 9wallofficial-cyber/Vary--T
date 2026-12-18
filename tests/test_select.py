"""The run judge: a self-verified run is kept; a doubtful one gets a second try; the better log wins."""
import json
from smallagent.select import judge, best, features, FITTED


def run(calls_results, final, status="finished"):
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "fix it"}]
    for i, (name, args, result) in enumerate(calls_results):
        msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]})
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "name": name, "content": result})
    return msgs, final, status, len(calls_results)


GOOD = run([("read_file", {"path": "a.py"}, "x = 1\n"), ("write_file", {"path": "a.py", "content": "x = 2\n"}, "Wrote 6 bytes to a.py"),
            ("run_tests", {"path": "."}, "exit_code: 0\nstdout:\nok\nresult: PASS (1 run)"), ("finish", {"message": "Changed a.py; tests pass."}, '{"status": "finished"}')],
           "Changed a.py; tests pass.")
UNVERIFIED = run([("run_tests", {"path": "."}, "exit_code: 1\nresult: FAIL (exit 1)"), ("write_file", {"path": "a.py", "content": "x = 3\n"}, "Wrote 6 bytes to a.py"),
                  ("finish", {"message": "Fixed it, all tests pass."}, '{"status": "finished"}')], "Fixed it, all tests pass.")
FAILING = run([("write_file", {"path": "a.py", "content": "x = 3\n"}, "Wrote 6 bytes to a.py"), ("run_tests", {"path": "."}, "exit_code: 1\nresult: FAIL (exit 1)"),
               ("finish", {"message": "Done."}, '{"status": "finished"}')], "Done.")


def test_features():
    f = features(*GOOD, 14)
    assert f["tests_pass_after_edit"] == 1 and f["edit_after_test"] == 0
    f = features(*UNVERIFIED, 14)
    assert f["edit_after_test"] == 1 and f["tests_pass_after_edit"] == 0
    f = features(*FAILING, 14)
    assert f["tests_fail_after_edit"] == 1


def test_ranking():
    g, u, b = (judge(*x, 14) for x in (GOOD, UNVERIFIED, FAILING))
    assert g.score > u.score and g.score > b.score
    assert best([b, g, u]) == 1
    assert not judge(*run([], "", status="stuck"), 14).confident


def test_asking_on_an_ambiguous_request_beats_guessing():
    ask = run([("search_files", {"pattern": "port", "path": "."}, "a.ini:1: port=1\nb.ini:1: port=2"),
               ("finish", {"message": "Two configs set a port (a.ini, b.ini). Which one should I change?"}, '{"status": "finished"}')],
              "Two configs set a port (a.ini, b.ini). Which one should I change?")
    guess = run([("write_file", {"path": "a.ini", "content": "port=9\n"}, "Wrote 7 bytes to a.ini"),
                 ("finish", {"message": "Changed the port in a.ini."}, '{"status": "finished"}')], "Changed the port in a.ini.")
    assert judge(*ask, 14, "ASK").score > judge(*guess, 14, "ASK").score


def test_fitted_weights_loaded():
    assert FITTED and 0.5 <= FITTED["_threshold"] <= 0.95
