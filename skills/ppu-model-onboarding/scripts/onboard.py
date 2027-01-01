"""Keep a private, per-model experiment journal. Never launch jobs or publish."""

import argparse
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import time
from urllib.parse import urlencode

from evidence import OOM_TESTS, assess, check_record, memory_plan, parse_target, validate_pin
from compare_config import compare, read_config
from rank_results import GLOBAL_FIELDS, PEER_FIELDS, collect_ranks


SAIL = "flytiger-eco/Megatron-LM-for-sail"
SWIFT = "modelscope/ms-swift"
OFFICIAL = "NVIDIA/Megatron-LM"


def text(value):
    if not value.strip():
        raise argparse.ArgumentTypeError("expected a nonempty value")
    return value.strip()


def number(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="private local directory for one model and goal")
    commands = parser.add_subparsers(dest="action", required=True)
    init = commands.add_parser("init", help="start the clock and select the first source to inspect")
    init.add_argument("--goal", required=True, type=text)
    init.add_argument("--framework", choices=("megatron", "swift", "other"), required=True)
    source = commands.add_parser("source", help="show repository and search links, without network access")
    source.add_argument("--sail-gap", type=text, help="pinned revision and verified missing capability")
    source.add_argument("--query", type=text, help="public model alias, operator or config field")
    baseline = commands.add_parser("baseline", help="record what can be reused before writing new code")
    baseline.add_argument("--pin", type=text, required=True, help="actual imported version or revision")
    baseline.add_argument("--closest", type=text, required=True, help="implementation, PR or search evidence")
    baseline.add_argument("--test", type=text, required=True, help="existing test or smallest new check")
    baseline.add_argument("--gap", type=text, required=True, help="remaining difference and proposed action")
    start = commands.add_parser("start", help="save a test immediately before launching it yourself")
    start.add_argument("phase", choices=("cpu", "probe", "block", "load", "smoke", "parity", "train"))
    start.add_argument("--revision", type=text, required=True)
    start.add_argument("--command", type=text, required=True, help="reproduction command without secrets")
    start.add_argument("--job", type=text, help="job reference for polling")
    start.add_argument("--change", type=text, help="one difference from the previous attempt")
    start.add_argument("--target", type=Path, help="pin scope and limits at load, parity or train")
    bind = commands.add_parser("bind", help="attach the scheduler ID returned after launch")
    bind.add_argument("attempt", type=number)
    bind.add_argument("--job", type=text, required=True)
    end = commands.add_parser("finish", help="record one observation after checking worker exits")
    end.add_argument("attempt", type=number)
    end.add_argument("status", choices=("passed", "failed", "blocked"))
    end.add_argument("--evidence", type=text, required=True, help="local evidence reference and observation")
    end.add_argument("--next", type=text, required=True, help="next test or reason to stop")
    end.add_argument("--device", action="store_true", help="confirmed execution on assigned hardware")
    end.add_argument("--worker-exits", type=int, nargs="+",
                     help="exit codes collected by the launcher after workers stopped")
    end.add_argument("--oom", choices=tuple(OOM_TESTS), help="phase of a confirmed allocation failure")
    end.add_argument("--failed-step", type=number, help="first failing training update, one-based")
    resume = commands.add_parser("resume", help="read progress and check outstanding jobs before restarting")
    resume.add_argument("--history", action="store_true", help="include all private attempt records")
    issue = commands.add_parser("issue", help="save a local PPU finding or update its status")
    issue.add_argument("--component", type=text, required=True)
    issue.add_argument("--summary", type=text, required=True, help="sanitized symptom")
    issue.add_argument("--evidence", type=text, required=True, help="private local reference")
    issue.add_argument("--priority", choices=("high", "medium", "low"), required=True)
    issue.add_argument("--status", choices=("open", "workaround", "fixed", "suspected"), required=True)
    issue.add_argument("--repo", help="verified public owner/repository, omit when unknown")
    check = commands.add_parser("check-parity", help="check a pending comparison before training")
    check.add_argument("--result", type=Path, required=True, help="result JSON with parity section")
    report = commands.add_parser("report", help="summarize evidence and ask before any contribution")
    records = report.add_mutually_exclusive_group()
    records.add_argument("--result", type=Path, help="one combined training result")
    records.add_argument("--rank-dir", type=Path, help="one complete result set from write_rank_result")
    return parser.parse_args()


def sources(framework, gap, query=None):
    if gap and framework != "megatron":
        raise ValueError("--sail-gap applies only to Megatron")
    if framework == "other":
        return {"next": "Inspect the customer's pinned framework and its owning repository."}
    repo = SWIFT if framework == "swift" else OFFICIAL if gap else SAIL
    url = "https://github.com/" + repo
    base = "https://github.com/search?"
    term = f"repo:{repo} {query or ''}".strip()
    return dict(repository=url, sail_gap=gap,
                code=base + urlencode({"type": "code", "q": term}),
                pull_requests=base + urlencode({"type": "pullrequests", "q": term + " is:pr"}),
                next="Check the pinned implementation, registrations, tests and relevant PRs.")


def summary(state):
    attempts = state["attempts"]
    last = attempts[-1] if attempts else None
    first = next((a for a in attempts if a.get("device") and a["status"] != "blocked" and a["phase"] in
                  ("block", "smoke", "parity", "train")), None)
    if not last and not state.get("baseline"):
        action = "Inspect the selected source and record a baseline before implementing missing code."
    elif not last:
        action = "Test the first runnable model path within the approved allocation."
    elif last["status"] == "pending":
        action = "Check this job and its worker exits before deciding whether to relaunch."
        if last["phase"] in ("train", "parity") and not last.get("initial_check_attempt"):
            action += " Check the fixed batch with check-parity before updating any weights."
    else:
        action = last["next"]
    return dict(goal=state["goal"], source=sources(state["framework"], state.get("sail_gap")),
                baseline=state.get("baseline"),
                first_model_launch_seconds=first["started"] - state["started"] if first else None,
                first_failure=next((a["id"] for a in attempts if a["status"] == "failed"), None),
                replay_through_update=max((a.get("failed_step", 0) for a in attempts), default=0),
                last_attempt=last, previous_passes=[a["id"] for a in attempts if a["status"] == "passed"],
                next=action, issues=len(state["issues"]))


def report(state, args):
    attempts = state["attempts"]
    outcome = dict(gaps=["provide the result of a training attempt with a pinned target"])
    if (args.result or args.rank_dir) and state.get("target"):
        train = next((a for a in reversed(attempts) if a["phase"] == "train"), None)
        if not train or (train["status"] != "pending" and not train.get("device")):
            outcome = dict(gaps=["latest training attempt must be a passed device run"])
        else:
            step = max((a.get("failed_step", 0) for a in attempts), default=0)
            target = parse_target(state["target"])
            if args.rank_dir:
                actual, rank_checks, rank_gaps = collect_ranks(
                    args.rank_dir, train, target["config"]["workers"], state["framework"])
            else:
                actual = read_config(args.result)
                if "rank" in actual:
                    raise ValueError("use --rank-dir for individual rank records")
            outcome = assess(target, actual, train, step, state["framework"])
            outcome["training_status"] = train["status"]
            if train.get("initial_check_attempt"):
                initial = attempts[train["initial_check_attempt"] - 1]["checks"][-1]
                outcome["initial_metric_checks"] = initial["metrics"]
                if any(compare(initial.get("shape"), actual.get("shape"), [])):
                    outcome["gaps"].append("initial comparison shape differs from the training input")
                    outcome["independent_parity"] = False
            if args.rank_dir:
                outcome["rank_record_policy"] = dict(
                    required_on_nonzero_ranks=PEER_FIELDS, optional_on_nonzero_ranks=GLOBAL_FIELDS,
                    note="Rank zero holds the global checks. Omitted optional fields on peers are not gaps.")
                outcome.update(rank_checks=rank_checks, rank_gaps=rank_gaps)
                if any(row.get("native_step_observed") is False for row in rank_checks):
                    outcome["native_step_observed"] = False
                if rank_gaps:
                    outcome["gaps"].extend(rank_gaps)
                    outcome["independent_parity"] = False
            if train["status"] == "pending":
                outcome["gaps"].append("pending training attempt, verify shutdown and record the outcome with finish")
            elif train["status"] != "passed":
                outcome["gaps"].append("latest training attempt must be a passed device run")
            if any(a["phase"] != "parity" or a["status"] != "passed" or not a.get("device")
                   or not a.get("parity_checked") or a["revision"] != train["revision"]
                   for a in attempts[train["id"]:]):
                outcome["gaps"].append("review later attempts and repeat training after changed or failed tests")
    issues = sorted(state["issues"], key=lambda i: ("high", "medium", "low").index(i["priority"]))
    # Do not copy private commands, evidence paths or logs into the feedback list.
    outcome["ppu_issues"] = [{k: v for k, v in i.items() if k != "evidence"} for i in issues]
    outcome["failed_attempts_to_review"] = [a["id"] for a in attempts if a["status"] == "failed"]
    outcome["first_model_launch_seconds"] = summary(state)["first_model_launch_seconds"]
    outcome["assessment"] = "incomplete" if outcome["gaps"] else "reported_target_checks_passed"
    destinations = list(dict.fromkeys(i["repo"] for i in issues if i["repo"]))
    candidates = ", ".join(destinations) or "public repository owner still to be verified"
    outcome["ask_customer"] = (
        "Would you like to keep this local, report an issue, or contribute a tested fix or recipe "
        f"as a PR? Please confirm the destination ({candidates}) and reviewed content first.")
    return outcome


def update(state, args):
    action = args.action
    if action == "init":
        if state:
            raise ValueError("already initialized, use resume")
        state.update(goal=args.goal, framework=args.framework, started=int(time.time()),
                     attempts=[], issues=[])
    elif not state:
        raise ValueError("initialize the model directory first")
    attempts = state["attempts"]
    last = attempts[-1] if attempts else None
    pending = last and last["status"] == "pending"
    if action == "source":
        route = sources(state["framework"], args.sail_gap or state.get("sail_gap"), args.query)
        if args.sail_gap:
            state["sail_gap"] = args.sail_gap
        return route
    if action == "baseline":
        state["baseline"] = dict(pin=args.pin, closest=args.closest, test=args.test, gap=args.gap)
    elif action == "start":
        if pending:
            raise ValueError("unresolved attempt, use resume and check the original job")
        if args.phase in ("train", "parity") and not (state.get("target") or args.target):
            raise ValueError("provide --target before parity or training, use smoke for exploratory updates")
        if args.target:
            if args.phase not in ("load", "parity", "train"):
                raise ValueError("--target is for load, parity or train")
            if not state.get("target") and any(a["phase"] in ("parity", "train") for a in attempts):
                raise ValueError("cannot pin a target after parity or training, start a separate run")
            raw = args.target.read_text(encoding="utf-8")
            target = parse_target(raw)
            validate_pin(target)
            if state.get("target") and any(compare(target, parse_target(state["target"]), [])):
                raise ValueError("target changed, use a separate directory for the new goal")
            state.setdefault("target", raw)
        elif args.phase in ("parity", "train"):
            validate_pin(parse_target(state["target"]))
        attempts.append(dict(id=len(attempts) + 1, phase=args.phase, status="pending",
                             started=int(time.time()), revision=args.revision,
                             command=args.command, job=args.job, change=args.change))
        # A separate comparison is reusable only for the immediately following
        # run of the same revision and the journal's immutable target.
        if (args.phase == "train" and last and last["phase"] == "parity"
                and last["status"] == "passed" and last.get("device")
                and last["revision"] == args.revision and last.get("initial_check_attempt") == last["id"]):
            attempts[-1]["initial_check_attempt"] = last["id"]
    elif action == "bind":
        if not pending or last["id"] != args.attempt or last["job"]:
            raise ValueError("expected the pending attempt without a job reference")
        last["job"] = args.job
    elif action == "finish":
        if not pending or args.attempt != last["id"]:
            raise ValueError("attempt is not the pending job")
        if args.device and last["phase"] == "cpu":
            raise ValueError("CPU tests cannot establish device execution")
        if (args.oom or args.failed_step) and args.status != "failed":
            raise ValueError("failure details require a failed attempt")
        if args.failed_step and last["phase"] != "train":
            raise ValueError("--failed-step requires a training attempt")
        if args.status == "passed":
            if args.worker_exits and any(args.worker_exits):
                raise ValueError("a worker exited unsuccessfully, record a failed attempt")
            if args.device and last["phase"] == "parity" and not last.get("parity_checked"):
                raise ValueError("run check-parity and resolve any gaps before recording a pass")
            if args.device and last["phase"] == "train" and not last.get("initial_check_attempt"):
                raise ValueError("missing passing check-parity before the first update")
            if args.device and last["phase"] in ("parity", "train"):
                if not state.get("target"):
                    raise ValueError("missing pinned target")
                workers = parse_target(state["target"])["config"]["workers"]
                if len(args.worker_exits or []) != workers:
                    raise ValueError(f"collect {workers} launcher exit codes and supply --worker-exits")
        if args.worker_exits is not None:
            last["worker_exits"] = args.worker_exits
        last.update(status=args.status, ended=int(time.time()), evidence=args.evidence,
                    next=args.next, device=args.device)
        if args.failed_step:
            last["failed_step"] = args.failed_step
        if args.oom:
            last.update(oom=args.oom, memory_tests=memory_plan(args.oom))
    elif action == "issue":
        if args.repo is not None and not re.fullmatch(
                r"[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?/[A-Za-z0-9][A-Za-z0-9_.-]*", args.repo):
            raise ValueError("specify a verified public owner/repository or omit --repo")
        issues = state["issues"]
        issues[:] = [i for i in issues if (i["component"], i["summary"]) !=
                     (args.component, args.summary)]
        issues.append(dict(component=args.component, summary=args.summary, priority=args.priority,
                           status=args.status, repo=args.repo, evidence=args.evidence))
    elif action == "check-parity":
        if not pending or last["phase"] not in ("parity", "train") or not state.get("target"):
            raise ValueError("expected a pending parity or training attempt with a pinned target")
        result = read_config(args.result)
        if type(result.get("attempt")) is not int or result["attempt"] != last["id"]:
            raise ValueError("result does not identify the pending attempt")
        checked = check_record(parse_target(state["target"]), last["revision"], result,
                               initial_only=last["phase"] == "train")
        last["parity_checked"] = checked["independent_parity"]
        last.pop("initial_check_attempt", None)
        if checked["parity_after_updates"] == 0 and last["parity_checked"]:
            last["initial_check_attempt"] = last["id"]
        last.setdefault("checks", []).append(dict(
            passed=last["parity_checked"], metrics=checked["metric_checks"],
            shape=result["parity"]["shape"] if last["parity_checked"] else None,
            gaps=checked["gaps"]))
        return checked
    elif action == "report":
        return report(state, args)
    elif action == "resume":
        result = summary(state)
        # Display numbers as JSON numbers. Assessment always parses the original
        # validated text with exact decimals, independently of this preview.
        result["target"] = json.loads(state["target"]) if state.get("target") else None
        if args.history:
            result.update(history=attempts, findings=state["issues"])
        return result
    return summary(state)


def main():
    args = arguments()
    os.umask(0o077)
    path = args.directory / "progress.sqlite3"
    try:
        if args.action == "init":
            args.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        elif not path.is_file():
            raise ValueError("no journal here, check the path or use init")
        if (args.directory.is_symlink() or args.directory.stat().st_mode & 0o077
                or args.directory.stat().st_uid != os.geteuid()):
            raise ValueError("choose a private run directory you own (mode 0700)")
        if path.is_symlink() or (path.exists() and (
                not path.is_file() or path.stat().st_mode & 0o077 or path.stat().st_nlink != 1
                or path.stat().st_uid != os.geteuid())):
            raise ValueError("use a private regular journal file you own (mode 0600)")
        # Serialize changes so a second agent cannot start over a pending attempt.
        db = sqlite3.connect(path)
        try:
            with db:
                db.execute("BEGIN IMMEDIATE")
                db.execute("CREATE TABLE IF NOT EXISTS journal (id INTEGER PRIMARY KEY, state TEXT)")
                row = db.execute("SELECT state FROM journal WHERE id = 1").fetchone()
                state = json.loads(row[0]) if row else {}
                result = update(state, args)
                if args.action not in ("resume", "report"):
                    db.execute("INSERT OR REPLACE INTO journal VALUES (1, ?)", (json.dumps(state),))
        finally:
            db.close()
    except (ValueError, OSError, sqlite3.Error, RecursionError) as error:
        print(f"Cannot process {args.action}: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, default=str))
    return 1 if result.get("gaps") else 0


if __name__ == "__main__":
    sys.exit(main())
