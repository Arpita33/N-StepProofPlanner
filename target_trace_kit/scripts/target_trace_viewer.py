#!/usr/bin/env python3
"""Run target models on one problem per depth and build an HTML viewer of their traces.

Each trace is split into paragraphs the same way new_parser.ipynb does (blank lines,
<answer> tags removed). The page layout lives in target_trace_viewer_template.html.

Examples
--------
  # default: Qwen3.5-9B, gpt-oss-120b, Kimi-K3.1-Pro and GLM-5.3-Flash on Together,
  # 1 problem at each of depths 5, 10, 15, 20
  python scripts/target_trace_viewer.py

  # several models; each is "backend:model", backend = together | openai | vllm
  python scripts/target_trace_viewer.py --models together:Qwen/Qwen3.5-9B openai:gpt-6.1-terra

  # show the selected problems without calling any API
  python scripts/target_trace_viewer.py --dry-run

  # rebuild the viewer from saved result files (yours and teammates'); no API calls
  python scripts/target_trace_viewer.py --from-results a.json b.json

  # empty viewer, content only, for publishing as a shared page
  python scripts/target_trace_viewer.py --viewer-only --artifact -o viewer_artifact.html

Outputs (in --out-dir)
----------------------
  results_<models>__<time>.json   one record per (problem, model); share this file
  viewer_<models>__<time>.html    open in a browser; more result files can be dropped onto it

Keys are read from the environment or --env-file: TOGETHER_API_KEY, OPENAI_API_KEY.
"""
import argparse
import datetime
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
SCALELOGIC = os.path.dirname(HERE)

TEMPLATE_PATH = os.path.join(HERE, "target_trace_viewer_template.html")
DEFAULT_DATA = os.path.join(
    SCALELOGIC, "data_generation/uniform_depth_curriculum/"
    "search_logic_bxd_20_4_2_50%forall_uniform_depth_retrying_per_depth_edges_test.parquet")
DEFAULT_OUT_DIR = os.path.join(SCALELOGIC, "results/target_parser/trace_viewer")
DEFAULT_MODELS = [                         # all serverless on Together
    "together:Qwen/Qwen3.5-9B",            # returns its full reasoning in a separate field
    "together:openai/gpt-oss-120b",
    "together:moonshotai/Kimi-K3.1-Pro",
    "together:zai-org/GLM-5.3-Flash",
]

BACKENDS = ("together", "openai", "vllm")
SCHEMA = "target-trace-v1"
ANSWER_RE = re.compile(r"<answer>\s*(yes|no)\s*</answer>", re.I)
ANSWER_TAG_RE = re.compile(r"<answer>.*?</answer>", re.S)
THINK_RE = re.compile(r"<think>(.*?)</think>", re.S)

# OpenAI models hide their raw reasoning, so they are asked to write it out (as in the notebook).
OPENAI_REASONING_INSTRUCTION = (
    "\n\nBefore the final judgment, write out your reasoning step by step: which facts you use, what you derive from "
    "them, and in what order you consider them. Then give the final judgment on its own last line.")


# ------------------------------------------------------------
# Problems and paragraphs
# ------------------------------------------------------------
def load_problems(path, depths, per_depth, pick, seed, expected):
    """Pick `per_depth` problems at each depth: the lowest indices, or a seeded random sample."""
    import pandas as pd

    pools = {d: [] for d in depths}
    for i, row in pd.read_parquet(path).iterrows():
        depth = int(row["extra_info"]["target_depth"])
        if depth not in pools:
            continue
        index = int(row["index"]) if "index" in row else int(i)
        pools[depth].append({
            "problem_id": f"d{depth}_i{index}",
            "index": index,
            "depth": depth,
            "goal": str(row["reward_model"]["ground_truth"][0]).strip(),
            "expected": expected,
            "facts": [f for f in str(row["extra_info"]["facts_str"]).split("\n") if f.strip()],
            "messages": [{"role": str(m["role"]), "content": str(m["content"])} for m in row["prompt"]],
        })

    rng = random.Random(seed)
    problems = []
    for depth in depths:
        pool = sorted(pools[depth], key=lambda p: p["index"])
        if not pool:
            print(f"WARNING: no problems at depth {depth} in {path}", file=sys.stderr)
        elif pick == "random":
            problems += rng.sample(pool, min(per_depth, len(pool)))
        else:
            problems += pool[:per_depth]
    return problems


def split_trace_into_paragraphs(trace):
    """One chunk per paragraph: text separated by a blank line. Empty paragraphs are dropped."""
    trace = ANSWER_TAG_RE.sub("", trace or "")
    return [p.strip() for p in re.split(r"\n\s*\n", trace.strip()) if p.strip()]


# ------------------------------------------------------------
# Target models
# ------------------------------------------------------------
def parse_model_spec(spec):
    """'together:Qwen/Qwen3.5-9B' -> ('together', 'Qwen/Qwen3.5-9B'). Without a known prefix: together."""
    backend, sep, model = spec.partition(":")
    return (backend, model) if sep and backend in BACKENDS else ("together", spec)


def make_client(backend, vllm_url):
    from openai import OpenAI

    if backend == "vllm":
        return OpenAI(base_url=vllm_url, api_key="EMPTY")
    env = {"together": "TOGETHER_API_KEY", "openai": "OPENAI_API_KEY"}[backend]
    if not os.environ.get(env):
        sys.exit(f"{env} is not set (environment or --env-file).")
    if backend == "together":
        return OpenAI(base_url="https://api.together.xyz/v1", api_key=os.environ[env])
    return OpenAI(api_key=os.environ[env])


def request_with_retries(send, label, retries=5):
    for attempt in range(retries):
        try:
            return send()
        except Exception as e:
            status = getattr(e, "status_code", None)
            if attempt == retries - 1 or (status is not None and 400 <= status < 500 and status != 429):
                raise  # client errors will not succeed on retry
            print(f"  retry {attempt + 1} ({label}): {e}", flush=True)
            time.sleep(min(5 * 2 ** attempt, 120))


def call_target(client, backend, model, messages, max_tokens, temperature):
    """One target call. Returns dict(reasoning, content, finish, usage)."""
    if backend == "openai":
        messages = messages[:-1] + [dict(messages[-1], content=messages[-1]["content"] + OPENAI_REASONING_INSTRUCTION)]
        resp = request_with_retries(lambda: client.responses.create(
            model=model, input=messages, max_output_tokens=max_tokens, reasoning={"summary": "detailed"}), model)
        reasoning = "\n\n".join(s.text for item in resp.output if item.type == "reasoning" for s in (item.summary or []))
        u = resp.usage
        return {"reasoning": reasoning.strip(), "content": (resp.output_text or "").strip(), "finish": resp.status,
                "usage": {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens} if u else {}}

    resp = request_with_retries(lambda: client.chat.completions.create(
        model=model, messages=messages, max_tokens=max_tokens, temperature=temperature), model)
    choice = resp.choices[0]
    content = choice.message.content or ""
    extra = getattr(choice.message, "model_extra", None) or {}
    reasoning = (getattr(choice.message, "reasoning_content", None) or extra.get("reasoning_content")
                 or extra.get("reasoning") or "")
    think = THINK_RE.search(content)  # models that inline their reasoning
    if think:
        reasoning = (reasoning + "\n" + think.group(1)).strip()
        content = content[think.end():]
    u = resp.usage
    return {"reasoning": reasoning.strip(), "content": content.strip(), "finish": choice.finish_reason,
            "usage": {"input_tokens": u.prompt_tokens, "output_tokens": u.completion_tokens} if u else {}}


def run_one(problem, backend, model, client, max_tokens, temperature):
    """Run one (problem, model) pair and return its viewer record."""
    rec = {k: problem[k] for k in ("problem_id", "index", "depth", "goal", "expected", "facts")}
    rec.update(schema=SCHEMA, model=model, backend=backend, temperature=temperature, max_tokens=max_tokens,
               prompt=problem["messages"][-1]["content"], run_at=f"{datetime.datetime.now():%Y-%m-%d %H:%M}")
    t0 = time.time()
    try:
        out = call_target(client, backend, model, problem["messages"], max_tokens, temperature)
        match = ANSWER_RE.search(out["content"])
        answer = match.group(1).lower() if match else None
        # The trace is what a parser would see: the reasoning, or the written answer if there is no reasoning
        # (always the case for OpenAI models, which hide it).
        from_written = backend == "openai" or not out["reasoning"]
        trace = ANSWER_TAG_RE.sub("", out["content"]).strip() if from_written else out["reasoning"]
        rec.update(out, trace=trace, trace_source="written answer" if from_written else "reasoning",
                   paragraphs=split_trace_into_paragraphs(trace), answer=answer,
                   correct=(answer == problem["expected"]) if answer and problem["expected"] else None, error=None)
    except Exception as e:
        rec.update(error=repr(e), paragraphs=[], answer=None, correct=None)
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


def run_all(problems, specs, clients, max_tokens, temperature, workers, results_path):
    """Run every (problem, model) pair in parallel; the results file is rewritten after each call."""
    jobs = [(p, backend, model) for p in problems for backend, model in specs]
    records = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(run_one, p, b, m, clients[b], max_tokens, temperature) for p, b, m in jobs]
        for n, fut in enumerate(as_completed(futures), 1):
            r = fut.result()
            records.append(r)
            if r["error"]:
                status = f"ERROR {r['error']}"
            else:
                status = (f"answer={r['answer']} paragraphs={len(r['paragraphs'])} "
                          f"out_tokens={r['usage'].get('output_tokens')} finish={r['finish']}")
            print(f"[{n}/{len(jobs)}] depth {r['depth']:>2} {r['model']}: {status} ({r['seconds']}s)", flush=True)
            write_json(results_path, sort_records(records))
    return sort_records(records)


# ------------------------------------------------------------
# Files
# ------------------------------------------------------------
def sort_records(records):
    return sorted(records, key=lambda r: (r["depth"], r["model"]))


def write_json(path, records):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=1)


def load_result_files(paths):
    """Read results .json (list) or .jsonl files; the last record per (problem, model) wins."""
    merged = {}
    for path in paths:
        with open(path, encoding="utf-8") as f:
            text = f.read().strip()
        rows = json.loads(text) if text.startswith("[") else [json.loads(l) for l in text.splitlines() if l.strip()]
        for r in rows:
            merged[(r.get("problem_id"), r.get("model"))] = r
    return sort_records(merged.values())


def write_viewer(path, records, standalone=True):
    """Embed the records in the template. standalone=False writes content only (no <html>/<head>)."""
    with open(TEMPLATE_PATH, encoding="utf-8") as f:
        template = f.read()
    data = json.dumps(records, ensure_ascii=False).replace("</", "<\\/")  # cannot close the <script> tag
    page = template.replace("__EMBEDDED_DATA__", data)
    if standalone:
        page = ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
                '<meta name="viewport" content="width=device-width, initial-scale=1">\n</head>\n<body>\n'
                f"{page}\n</body>\n</html>\n")
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)


# ------------------------------------------------------------
# Command line
# ------------------------------------------------------------
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="backend:model (together | openai | vllm)")
    ap.add_argument("--data", default=DEFAULT_DATA, help="parquet with prompt / reward_model / extra_info columns")
    ap.add_argument("--depths", default="5,10,15,20", help="comma-separated target depths")
    ap.add_argument("--per-depth", type=int, default=1, help="problems per depth")
    ap.add_argument("--pick", choices=["first", "random"], default="first", help="which problems at each depth")
    ap.add_argument("--seed", type=int, default=0, help="seed for --pick random")
    ap.add_argument("--expected", default="yes",
                    help="expected answer for every problem; 'yes' for the uniform-depth data, where the candidate "
                         "statement is always the provable branch. 'none' turns off correctness marks")
    ap.add_argument("--max-tokens", type=int, default=65536,
                    help="max output tokens per target call (32768 cut off depth-20 traces)")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--workers", type=int, default=4, help="parallel target calls")
    ap.add_argument("--vllm-url", default="http://localhost:8000/v1")
    ap.add_argument("--env-file", default=os.path.join(SCALELOGIC, ".env"), help=".env file with API keys")
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("-o", "--output", help="viewer path (default: in --out-dir)")
    ap.add_argument("--from-results", nargs="+", metavar="FILE", help="build the viewer from saved results only")
    ap.add_argument("--viewer-only", action="store_true", help="write the viewer with no data")
    ap.add_argument("--artifact", action="store_true", help="write content only, for hosted pages")
    ap.add_argument("--dry-run", action="store_true", help="show the selection; make no API calls")
    return ap.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    stamp = f"{datetime.datetime.now():%Y%m%d_%H%M%S}"

    # Viewer only: no API calls.
    if args.viewer_only or args.from_results:
        records = [] if args.viewer_only else load_result_files(args.from_results)
        out = args.output or os.path.join(args.out_dir, f"viewer__{stamp}.html")
        write_viewer(out, records, standalone=not args.artifact)
        print(f"{len(records)} records -> {out}")
        return

    depths = [int(d) for d in args.depths.split(",") if d.strip()]
    expected = None if args.expected.lower() == "none" else args.expected.lower()
    problems = load_problems(args.data, depths, args.per_depth, args.pick, args.seed, expected)
    specs = [parse_model_spec(s) for s in args.models]

    print(f"{len(problems)} problems x {len(specs)} models = {len(problems) * len(specs)} target calls")
    for p in problems:
        print(f"  depth {p['depth']:>2}  {p['problem_id']:<10} {len(p['facts']):>4} facts  goal: {p['goal']}")
    for backend, model in specs:
        print(f"  model: {model} ({backend})")
    if args.dry_run:
        return

    if os.path.exists(args.env_file):
        from dotenv import load_dotenv
        load_dotenv(args.env_file, override=False)
    clients = {b: make_client(b, args.vllm_url) for b in {b for b, _ in specs}}

    tag = "+".join(re.sub(r"[^A-Za-z0-9.-]+", "-", m.split("/")[-1]) for _, m in specs)[:80]
    results_path = os.path.join(args.out_dir, f"results_{tag}__{stamp}.json")
    viewer_path = args.output or os.path.join(args.out_dir, f"viewer_{tag}__{stamp}.html")

    records = run_all(problems, specs, clients, args.max_tokens, args.temperature, args.workers, results_path)
    write_viewer(viewer_path, records, standalone=not args.artifact)
    print(f"\nResults: {results_path}\nViewer:  {viewer_path}")


if __name__ == "__main__":
    main()
