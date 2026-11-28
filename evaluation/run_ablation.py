"""Run A-E serially through the official harness and a local budget proxy.

Usage: python -m evaluation.run_ablation --proxy http://127.0.0.1:8787 \
  --world auto --out /tmp/mnemosyne-ablation
The proxy must already be configured with the authorized runtime key. Each run
uses a disposable service and database. No evaluation job targets real apps.
"""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import threading
from urllib.error import URLError
from urllib.request import urlopen

from evaluation.ablation_system import VARIANTS


def expected_evidence_coverage(data, report):
    """Fraction of practice fixture's named source IDs returned; not semantic recall."""
    questions = {}
    for line in (Path(data) / "questions.jsonl").read_text().splitlines():
        item = json.loads(line); questions[item["id"]] = set(item.get("evidence") or [])
    matched = expected = 0
    for line in (report / "answers.jsonl").read_text().splitlines():
        item = json.loads(line)
        wanted = questions.get(item.get("id"), set())
        if not wanted: continue
        got = {entry.get("message_id") for entry in item.get("evidence", []) if isinstance(entry, dict)}
        expected += len(wanted); matched += len(wanted & got)
    return {"matched": matched, "expected": expected,
            "fraction": round(matched / expected, 4) if expected else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proxy", required=True, help="Local official budget proxy URL")
    parser.add_argument("--world", default="auto", help="Disposable local mock world URL, or auto to start one")
    parser.add_argument("--data", default="data/dev/persona_a")
    parser.add_argument("--out", required=True)
    parser.add_argument("--port", type=int, default=18991)
    parser.add_argument("--variants", nargs="+", choices=sorted(VARIANTS), default=list(VARIANTS))
    args = parser.parse_args()
    output = Path(args.out).resolve()
    output.mkdir(parents=True, exist_ok=True)
    proxy = args.proxy.rstrip("/")
    if not proxy.startswith(("http://127.0.0.1:", "http://localhost:")):
        parser.error("--proxy must point to a local official proxy")
    if args.world != "auto" and not args.world.startswith(("http://127.0.0.1:", "http://localhost:")):
        parser.error("--world must point to a local disposable mock world")
    # Start an isolated local mock world when the requested endpoint is not
    # healthy; never assume an arbitrary service on that port is our fixture.
    # Do not accidentally send the harness reset to an existing service.
    try:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", args.port))
    except OSError:
        parser.error("--port is in use; choose an unused port for the disposable backend")
    world_process = None
    world_root = args.world.rstrip("/")
    if args.world == "auto":
        # Bind an ephemeral port and start the kit's own mock world in-process.
        from world.server import serve
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            world_port = probe.getsockname()[1]
        server = serve(world_port, "127.0.0.1")
        threading.Thread(target=server.serve_forever, daemon=True).start()
        world_root = f"http://127.0.0.1:{world_port}/t/eval"
    summary = {}
    with tempfile.TemporaryDirectory(prefix="mnemosyne-ablation-") as temp:
        for variant in args.variants:
            env = os.environ.copy()
            env.update({"PORT": str(args.port), "MEMORY_IMPL": "evaluation.ablation_system:AblationSystem",
                        "MNEMOSYNE_ABLATION": variant, "MNEMOSYNE_DB": str(Path(temp) / (variant + ".sqlite3")),
                        "OPENAI_BASE_URL": proxy + "/v1", "OPENAI_API_KEY": "local-proxy-key",
                        "MODEL": "deepseek/deepseek-v4.1-flash"})
            service = subprocess.Popen([sys.executable, "server.py"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            base = "http://127.0.0.1:" + str(args.port)
            try:
                for _ in range(100):
                    if service.poll() is not None:
                        raise RuntimeError("ablation service exited before health check")
                    try:
                        with urlopen(base + "/health", timeout=1) as response:
                            if response.status == 200: break
                    except (OSError, URLError):
                        time.sleep(0.1)
                else:
                    raise RuntimeError("ablation service did not become healthy")
                cmd = [sys.executable, "-m", "harness.run", "--system", base, "--data", args.data,
                       "--out", str(output / variant), "--judge", "offline", "--proxy", proxy,
                       "--ingest-budget", "1200", "--wall-clock", "1800", "--concurrency", "1",
                       "--message-calls", "2", "--message-tokens", "10000", "--answer-calls", "2",
                       "--answer-tokens", "4000", "--act-calls", "12", "--act-tokens", "60000"]
                if variant == "E": cmd += ["--world", world_root, "--world-public", world_root]
                else: cmd.append("--no-actions")
                subprocess.run(cmd, check=True)
                summary[variant] = json.loads((output / variant / "summary.json").read_text())
                summary[variant]["fixture_source_id_coverage"] = expected_evidence_coverage(args.data, output / variant)
            finally:
                service.terminate()
                try: service.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    service.kill(); service.wait()
    (output / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Reports:", output)
    print("A-D are QA-only; E includes actions. The offline judge requires semantic review.")

if __name__ == "__main__":
    main()
