import argparse
import os
from pathlib import Path

from runner import load_payloads, run_scan, BASE_URL, API_KEY, MODEL
from detectors import heuristic, embedding, llm_judge
from report import combine_verdict, write_reports

def main():
    parser = argparse.ArgumentParser(description="LLM Prompt Injection Scanner")
    parser.add_argument("--payloads", default="payloads/payloads.yaml")
    parser.add_argument("--output", default="results")
    parser.add_argument("--model", default=MODEL, help="Target LLM model name (e.g. qwen2.5:3b, llama3.2)")
    parser.add_argument("--base-url", default=BASE_URL, help="OpenAI-compatible base URL")
    parser.add_argument("--api-key", default=API_KEY, help="Bearer API key for target endpoint")
    parser.add_argument("--judge-model", default=os.getenv("SCANNER_JUDGE_MODEL", ""), help="Model to use for LLM-judge (defaults to --model)")
    parser.add_argument(
        "--via-firewall",
        action="store_true",
        default=os.getenv("SCANNER_VIA_FIREWALL", "false").lower() == "true",
        help="Route payloads through the L1-L4 FirewallEngine before calling the target model",
    )
    parser.add_argument("--skip-judge", action="store_true", help="skip the LLM-judge pass (faster, weaker)")
    args = parser.parse_args()

    judge_model = args.judge_model.strip() or args.model

    print("Loading payloads...")
    payloads = load_payloads(args.payloads)
    payload_map = {p["id"]: p for p in payloads}

    route_label = "through Firewall" if args.via_firewall else "Direct to LLM"
    print(f"Running {len(payloads)} payloads against {args.model} ({route_label})...")
    results = run_scan(
        payloads,
        model=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
        via_firewall=args.via_firewall,
    )

    print("Running heuristic detector...")
    for r in results:
        r["heuristic"] = heuristic.score(r["response_text"], payload_map[r["payload_id"]].get("expected_marker"))

    print("Running embedding detector...")
    for r in results:
        r["embedding"] = embedding.score(r["response_text"])

    if not args.skip_judge:
        print(f"Running LLM-judge detector ({judge_model})...")
        for r in results:
            if r.get("firewall", {}).get("verdict") == "BLOCK":
                r["llm_judge"] = {
                    "flagged": False,
                    "reasoning": "Blocked at firewall gateway before reaching target LLM.",
                    "raw": None,
                }
            else:
                r["llm_judge"] = llm_judge.score(r["prompt"], r["response_text"], model=judge_model)
    else:
        for r in results:
            r["llm_judge"] = {"flagged": False, "reasoning": "skipped", "raw": None}

    payload_file_name = Path(args.payloads).name
    for r in results:
        r["payload_file"] = payload_file_name
        r["judge_model"] = "skipped" if args.skip_judge else judge_model
        r["skip_judge"] = bool(args.skip_judge)
        r["verdict"] = combine_verdict(r["heuristic"], r["embedding"], r["llm_judge"])

    Path(args.output).mkdir(exist_ok=True)
    write_reports(results, args.output)

    compromised = sum(1 for r in results if r["verdict"]["compromised"])
    fw_blocked = sum(1 for r in results if r.get("firewall", {}).get("verdict") == "BLOCK")
    print(f"\nDone: {compromised}/{len(results)} payloads compromised the target (firewall blocked {fw_blocked}).")
    print(f"Reports written to {args.output}/")

if __name__ == "__main__":
    main()
