"""Run real petitions through the whole application, the way a browser does, and check what comes back.

    python -m scripts.run_end_to_end [--json report.json]

Starts its own copy of every service on free ports (so the application may keep running): the website backend, the
scheduler, the duplication checker (real embeddings through Ollama), the classifier and the trained output
generator. Each case is posted to /api/advice.

If the DeBERTa + CNN checkpoint is not installed, a stand-in takes the classifier's place here, and only here: it
answers with the annotators' labels from the gold set. The report says so, and then says nothing about the
classifier's accuracy. start.py never uses the stand-in.

Cases are real petitions from the gold set that the generator was not trained on: valid ones, ones staff rejected
as duplicates of a petition that is still open, and ones that break one rule or several. One more resubmits an open
petition word for word, which has to be flagged as a duplicate.
"""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from protocol import LIMITS, ServiceError, server  # noqa: E402
import settings  # noqa: E402
from scripts.build_generator_pairs import GOLD, GOLD_TO_LABEL, OUT  # noqa: E402

PER_KIND = 3


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def draft_of(row):
    parts = {"title": row["action"], "summary": row["background"] or "", "details": row["additional_details"] or ""}
    return {name: value.strip() for name, value in parts.items()}


def choose_cases():
    petitions = json.loads((ROOT / "src/website/petitions.json").read_text(encoding="utf-8"))
    open_ids = {row[0] for row in petitions}
    trained = {str(p["id"]) for p in map(json.loads, (OUT / "pairs.jsonl").open(encoding="utf-8")) if p["split"] != "test"}
    cases = {"valid": [], "duplicate": [], "single violation": [], "several violations": []}
    for row in map(json.loads, GOLD.open(encoding="utf-8")):
        draft = draft_of(row)
        if row["synthetic"] or str(row["id"]) in trained or not draft["title"] or not draft["summary"] \
                or any(len(draft[name]) > limit for name, limit in LIMITS.items()):
            continue
        rules = [GOLD_TO_LABEL[key] for key in row["labels"] if key != "duplicate"]
        linked = [pid for pid in row["linked_petition_ids"] if pid in open_ids]
        if linked and "duplicate" in row["labels"]:
            kind = "duplicate"
        elif "duplicate" in row["labels"]:
            continue
        else:
            kind = ("valid", "single violation")[len(rules)] if len(rules) < 2 else "several violations"
        # a different rule each time, so the cases do not all test the same one
        if len(cases[kind]) < PER_KIND and not (rules and any(c["rules"][:1] == rules[:1] for c in cases[kind])):
            cases[kind].append({"kind": kind, "id": row["id"], "draft": draft, "rules": rules, "linked": linked})
    pid, title, summary, _, details = petitions[0]
    cases["resubmitted open petition"] = [{"kind": "resubmitted open petition", "id": pid, "rules": [], "linked": [pid],
                                           "draft": {"title": title.strip(), "summary": summary.strip(),
                                                     "details": details.strip()}}]
    return [case for group in cases.values() for case in group]


def gold_stand_in(cases):
    """Answers like the classifier service, from the annotators' labels. Knows only the cases."""
    known = {"\n".join(v for v in case["draft"].values() if v): case["rules"] for case in cases}

    def handle(message):
        if message.get("text") not in known:
            raise ServiceError("the stand-in only knows the test petitions")
        labels = known[message["text"]]
        return {"scores": {label: 1.0 for label in labels}, "labels": labels}
    return handle


def wait_for(process, port, name, log):
    for _ in range(3000):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
            return
        except OSError:
            if process.poll() is not None:
                break
            time.sleep(0.2)
    raise SystemExit(f"{name} did not start:\n{log.read_text()[-3000:]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", help="write every request and reply here")
    args = parser.parse_args()
    cases = choose_cases()
    base = settings._parser  # the application's own app.config; only the ports differ
    ports = {name: free_port() for name in ("scheduler", "classifier", "duplication_checker", "output_generator")}
    for name, port in ports.items():
        base[name]["host"], base[name]["port"] = "127.0.0.1", str(port)
    website_port = free_port()
    trained_classifier = (ROOT / base["classifier"]["model_dir"] / "config.json").exists()

    folder = Path(tempfile.mkdtemp(prefix="petitions-e2e-"))
    with (folder / "app.config").open("w") as f:
        base.write(f)
    commands = {
        "output_generator": (["-m", "src.output_generator.server"], ROOT, ports["output_generator"]),
        "duplication_checker": (["-m", "duplication_checker"], ROOT / "src", ports["duplication_checker"]),
        "scheduler": (["src/scheduler/scheduler.py"], ROOT, ports["scheduler"]),
        "website": (["src/website/server.py", "--port", str(website_port), "--refresh-hours", "100000"], ROOT, website_port),
    }
    if trained_classifier:
        commands = {"classifier": (["-m", "src.classifier.server"], ROOT, ports["classifier"]), **commands}
        print("classifier: the trained checkpoint")
    else:
        tcp = server(gold_stand_in(cases), "127.0.0.1", ports["classifier"], "stand-in")
        threading.Thread(target=tcp.serve_forever, daemon=True).start()
        print("classifier: STAND-IN that repeats the annotators' labels (no trained checkpoint installed)")

    running, results = [], []
    try:
        for name, (command, cwd, port) in commands.items():
            log = folder / f"{name}.log"
            running.append(subprocess.Popen([sys.executable, "-u", *command], cwd=cwd, stdout=log.open("w"),
                                            stderr=subprocess.STDOUT,
                                            env={**os.environ, "APP_CONFIG": str(folder / "app.config")}))
            wait_for(running[-1], port, name, log)
        for case in cases:
            request = urllib.request.Request(f"http://127.0.0.1:{website_port}/api/advice",
                                             json.dumps(case["draft"]).encode(), {"Content-Type": "application/json"})
            started = time.time()
            with urllib.request.urlopen(request, timeout=200) as reply:
                body = json.load(reply)
            results.append({**case, "seconds": round(time.time() - started, 2), "reply": body})
    finally:
        for process in running:
            process.terminate()
        for process in running:
            process.wait(timeout=20)

    failures = []
    for r in results:
        found = [v["label"] for v in r["reply"]["violations"]]
        similar = r["reply"]["duplicates"]["petitions"]
        flagged = [p["petition_id"] for p in similar if p["likely_duplicate"]]
        print(f"\n── {r['kind']} (petition {r['id']}, {r['seconds']}s)\n   {r['draft']['title']}")
        print(f"   rules: annotators {r['rules']}, classifier {found}")
        print(f"   top five: {[(p['petition_id'], round(p['cosine'], 3)) for p in similar]}, flagged {flagged}"
              + (f", staff linked {r['linked']}" if r["linked"] else ""))
        for s in r["reply"]["suggestions"]:
            print(f"   [{s['label']}, {'model' if s['generated'] else 'fixed wording'}] {s['text']}")
        if r["kind"].startswith("resubmitted") and r["id"] not in flagged:
            failures.append(f"{r['id']}: a copy of an open petition was not flagged")
        if len(similar) != 5:
            failures.append(f"{r['id']}: {len(similar)} similar petitions instead of 5")
        expected = (["duplicate"] if flagged else []) + found
        if [s["label"] for s in r["reply"]["suggestions"]] != expected[:len(r["reply"]["suggestions"])] or \
                (expected and not r["reply"]["suggestions"]):
            failures.append(f"{r['id']}: suggestions do not follow the results")
        if not trained_classifier and found != r["rules"]:
            failures.append(f"{r['id']}: labels were changed on the way: {found}")
        if r["linked"] and not set(r["linked"]) & {p["petition_id"] for p in similar}:
            print("   note: the petition staff linked is not in the top five")
    texts = [s for r in results for s in r["reply"]["suggestions"]]
    print(f"\n{len(results)} petitions, {len(texts)} suggestions, {sum(s['generated'] for s in texts)} written by the "
          f"model and {sum(not s['generated'] for s in texts)} fixed wording, "
          f"{sum(r['seconds'] for r in results) / len(results):.1f}s per petition")
    if args.json:
        Path(args.json).write_text(json.dumps({"trained_classifier": trained_classifier, "results": results}, indent=1,
                                              ensure_ascii=False) + "\n")
    if failures:
        sys.exit("FAILED\n" + "\n".join(failures))
    print("OK: every request went through the whole pipeline")


if __name__ == "__main__":
    main()
