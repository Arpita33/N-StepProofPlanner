"""Verbalise a logic graph (the output of :pyfile:`generator.py`) into a
natural-language multiple-choice question.

The graph is shipped as facts ("Alice is xxxxx", "If A then B", "For any X,
…").  We then list `branches` candidate root statements — exactly one of
which is provable from the facts — and ask the model to copy that statement
into an ``<answer> … </answer>`` block.

The fixed random property names (5-letter strings) and the fixed person
pool are seeded per call so the output is reproducible from the (graphs,
extra_info, seed) triple alone.
"""

import json
import random
import re
import string
from typing import List, Dict, Any, Optional, Tuple

import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dotenv import load_dotenv
from openai import OpenAI, APIStatusError, APIConnectionError
from tqdm import tqdm

load_dotenv()  # expects TOGETHER_API_KEY in your .env
TOGETHER_API_KEY = os.environ.get("TOGETHER_API_KEY")
client = OpenAI(
    base_url="https://api.together.xyz/v1",
    api_key=TOGETHER_API_KEY or "unset",   # placeholder so importing works without a key; only call_llm needs one
)
#"meta-llama/Llama-3.3-70B-Instruct-Turbo

def call_llm(prompt: str, model: str, max_tokens: int = 4096, stream: bool = False, max_retries: int = 5) -> str:
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}],
            )
            #print(f"Model response: {response.choices[0].message.content}")
            #return response.choices[0].message.content
            return response
        except (APIStatusError, APIConnectionError) as e:
            is_retryable = (
                isinstance(e, APIConnectionError)
                or e.status_code >= 500
                or e.status_code == 429  # rate limited -- more likely once calls run concurrently
            )
            if is_retryable and attempt < max_retries - 1:
                time.sleep(2 ** attempt)
                continue
            raise



# Fixed pool of human-readable person names; one name per person id within
# a single graph.  The pool is shuffled per graph so identifiers don't leak
# information across rows.
_BASE_NAMES: Tuple[str, ...] = (
    "Alice", "Bob", "Carol", "David", "Emma",
    "Frank", "Grace", "Henry", "Irene", "Jack",
    "Kate", "Leo", "Mona", "Nick", "Olivia", "Paul",
    "Quincy", "Rachel", "Sam", "Tina", "Ulysses",
    "Victoria", "Wendy", "Xavier", "Yvonne", "Zach",
)

def create_prompt_for_parser1(facts_str: str, statement_lines: List[str]) -> str:
    statement_str = ("Suppose we have the following facts: "
            + facts_str
            + "\n"
            + "\n".join(statement_lines)
            + "\n")
    instruction_prompt = """Given the facts and the candidate statement, determine if the statement can be proven to be true."""

    input_to_target = statement_str + instruction_prompt
    target_output = call_llm(input_to_target, model="openai/gpt-oss-120b", max_tokens=8096)
    #reasoning_trace_of_target_model = target_output
    string = target_output.model_dump_json(indent=2)
    d = json.loads(string)
    #print(d)
    reasoning_trace_of_target_model = d['choices'][0]['message']['reasoning']
    prompt_for_parser = (
    "The following is a question along with the step-by-step reasoning of an attempted solution to the question.\n\n"
    +input_to_target+
    "\n\n"
    + reasoning_trace_of_target_model +
    "\n\n" 
    "Your task is to convert the reasoning trace into a sequence of inference steps in the format below. "
    "Output one block for each step of reasoning in the input, following the same order of steps in the input. "
    "Do not skip any step, and do not only output the final/last step. "
    "Definition of 'Premises' for each step:\n"
    "- The premises list includes BOTH of the following, wherever applicable:\n"
    "  (a) the specific factual statements \n"
    "  (b) the general rule, conditional, or logical principle (e.g. a stated 'If X then Y' rule, or "
    "an inference rule like modus ponens or conjunction introduction) that was applied at this step.\n"
    "- For a step that simply restates an original given fact/axiom with no further inference, the fact is restated as the conclusion."
    "\n"    
    "- For a step derived by applying a rule to prior facts, the premises list must include both the "
    "prior fact(s) AND the rule that was applied to them — list the rule as one of the "
    "premise entries, not separately.\n"
    "- Each factual premise must be an atomic statement about a specific individual (e.g. 'Nick is "
    "not aqnyt'). Rules should be stated verbatim as they appear in the original problem.\n"
    "- List premises in the order they were used (facts first, then the applied rule).\n\n"
    "The premise list at each inference step must include all the premises required by that step and no others."
    "Format for each step:\n"
    "<Premises><Premise>premise 1</Premise><Premise>premise 2</Premise></Premises> <Conclusion>conclusion reached</Conclusion>\n\n"
    "Example with multiple steps:\n"
    "<Premises><Premise>Alice is abcde.</Premise></Premises> <Conclusion>Alice is abcde.</Conclusion>\n"
    "<Premises><Premise>Alice is abcde.</Premise><Premise>All abcde are dghf.</Premise></Premises> <Conclusion>Alice is dghf.</Conclusion>\n"
    "<Premises><Premise>Alice is dghf.</Premise><Premise>All dghf are jklm.</Premise></Premises> <Conclusion>Alice is jklm.</Conclusion>\n\n"
    "Output your reasoning trace within <think> </think> tags using exactly this format such that there is one object per step in order, for as many steps as they appear in the trace: "
    "\n"
    + "<think>\n"
    + "<Premises><Premise>premise 1</Premise><Premise>premise 2</Premise><Premise>premise 3</Premise></Premises> <Conclusion>conclusion</Conclusion>\n"
    + "\n</think>"
    + "\nAfter the closing </think> tag, output your final judgement -- and nothing else -- inside <answer></answer> tags: write exactly 'yes' if the candidate statement can be proven true from the given facts, or exactly 'no' if it cannot."
    + "\nExample: <answer> yes </answer>."
    )

    return prompt_for_parser


# ---- chunked parsing of a target model's reasoning trace --------------------
# Like create_prompt_for_parser1, but the target's reasoning trace is split into
# chunks and the parser transcribes one chunk per call, with the earlier chunks
# as context only. Joining the chunks' steps in order keeps the step order of
# the trace by construction, and long traces no longer get summarised or cut
# down to the final steps by the parser.

PROOF_BLOCK_RE = re.compile(r"<proof>(.*?)</proof>", re.S | re.I)
STEP_BLOCK_RE = re.compile(r"<Premises>(?:\s*<Premise>[^<]+</Premise>)+\s*</Premises>\s*<Conclusion>[^<]+</Conclusion>", re.I)


def get_target_reasoning_trace(facts_str: str, statement_lines: List[str],
                               model: str = "Qwen/Qwen3.5-9B", max_tokens: int = 16384):
    """Asks the target model the question with no format instructions.
    Returns (input_to_target, reasoning_trace, answer), where answer is 'yes', 'no' or None.
    Reasoning models return their thinking in a separate field (reasoning / reasoning_content)
    or inline as <think>...</think> in the content."""
    statement_str = ("Suppose we have the following facts: "
            + facts_str
            + "\n"
            + "\n".join(statement_lines)
            + "\n")
    instruction_prompt = """Given the facts and the candidate statement, determine if the statement can be proven to be true."""
    input_to_target = statement_str + instruction_prompt

    target_output = call_llm(input_to_target, model=model, max_tokens=max_tokens)
    d = json.loads(target_output.model_dump_json())
    message = d['choices'][0]['message']
    content = message.get('content') or ""
    reasoning = message.get('reasoning') or message.get('reasoning_content') or ""
    m = re.search(r"<think>(.*?)</think>", content, re.S)
    if m:
        reasoning = (reasoning + "\n" + m.group(1)).strip()
        content = content[m.end():]
    if not reasoning.strip():
        reasoning = content  # non-reasoning model: the written answer is the trace
    # no format was asked for, so take an <answer> tag if there is one, else the first yes/no in the reply
    answer = (re.search(r"<answer>\s*(yes|no)\s*</answer>", content, re.I)
              or re.search(r"\b(yes|no)\b", content, re.I))
    return input_to_target, reasoning.strip(), (answer.group(1).lower() if answer else None)


def split_trace_into_chunks(trace: str, max_chars: int = 1500) -> List[str]:
    """Splits a reasoning trace into chunks of whole paragraphs of at most ~max_chars.
    A paragraph longer than max_chars is split at sentence ends."""
    pieces = []
    for paragraph in re.split(r"\n\s*\n", trace.strip()):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if len(paragraph) <= max_chars:
            pieces.append(paragraph)
            continue
        sentence = ""
        for s in re.split(r"(?<=[.!?])\s+", paragraph):
            if sentence and len(sentence) + len(s) + 1 > max_chars:
                pieces.append(sentence)
                sentence = s
            else:
                sentence = (sentence + " " + s).strip()
        if sentence:
            pieces.append(sentence)

    chunks, current = [], ""
    for piece in pieces:
        if current and len(current) + len(piece) + 2 > max_chars:
            chunks.append(current)
            current = piece
        else:
            current = (current + "\n\n" + piece).strip()
    if current:
        chunks.append(current)
    return chunks




def simple_qa_prompt(facts_str: str, statement_lines: List[str]) -> str:
    statement_str = ("Suppose we have the following facts: "
                    + facts_str
                    + "\n"
                    + "\n".join(statement_lines)
                    + ".\n")
    instruction_prompt = """Given the facts and the candidate statement, determine if the statement can be proven to be true."""
    
    input_to_target = statement_str + instruction_prompt
    prompt_for_target_model = (
        input_to_target+
        "\n\n"
        #"Output only the final judgment:\n"
        "<answer>yes</answer> if the candidate statement is provable, or <answer>no</answer> if it is not.")
    return prompt_for_target_model
    

def graphs_to_qa_with_fading_instructions(
    graphs: List[Dict[str, Any]],
    extra_info: List[Dict[str, Any]],
    full_prompt_fraction: float,
    seed: int = 0,
) -> Tuple[List[str], List[str], List[int]]:
    """Same graph-verbalisation pass as graphs_to_qa (person names, property
    strings, fact sentences, candidate statement -- kept in sync with that
    function's pass-1 loop by hand, since neither prompt builder used here
    calls an LLM, there's no thread pool / checkpoint machinery to share).

    For each row, independently draws (seeded, so reproducible given `seed`)
    whether it gets the full instructional prompt
    (create_prompt_for_parser_think_answer_format_changes_for_target_specified,
    with probability `full_prompt_fraction`) or the short, format-free one
    (create_prompt_short_instruction_only, otherwise). Building the curriculum
    stages -- 100%, 80%, 60%, ... down to 0% -- is the caller's job: call this
    once per stage with the same `graphs`/`extra_info` (or freshly regenerated
    ones) and the stage's `full_prompt_fraction`.

    Returns
    -------
    inputs : list[str]
        Natural-language prompts ready to be tokenised.
    outputs : list[str]
        The gold answer string (a verbalised literal), one per input.
    kept_indices : list[int]
        Indices into the original `graphs` / `extra_info` that survived
        (rows with no edges are skipped) -- callers must filter their own
        `extra_info` by this list to stay aligned with `inputs`/`outputs`.
    """
    if seed is not None:
        random.seed(seed)

    inputs:       List[str] = []
    outputs:      List[str] = []
    kept_indices: List[int] = []

    for orig_i, (g, info) in enumerate(zip(graphs, extra_info)):
        edges = g["edges"]
        if not edges:
            continue

        # ---- person ids → human names (random per graph) ----
        names = list(_BASE_NAMES)
        random.shuffle(names)

        def person_to_name(pid: int) -> str:
            if pid == 0:
                return "anyone"
            return names[(pid - 1) % len(names)]

        # ---- node ids → 5-letter property strings ----
        node_ids: set = set()
        for e in edges:
            for lit in e.get("premises", []):
                node_ids.add(lit["node"])
            for lit in e.get("conclusions", []):
                node_ids.add(lit["node"])

        def random_prop() -> str:
            return "".join(random.choice(string.ascii_lowercase) for _ in range(5))

        # sort node ids so the property assignment is deterministic given the seed
        node2prop: Dict[str, str] = {nid: random_prop() for nid in sorted(node_ids)}

        def literal_to_text(lit: Dict[str, Any]) -> str:
            name = person_to_name(lit["person"])
            prop = node2prop[lit["node"]]
            return (f"{name} is not {prop}" if lit["neg"] else f"{name} is {prop}").strip()

        # ---- build fact sentences in shuffled edge order ----
        shuffled_edges = edges[:]
        random.shuffle(shuffled_edges)

        sentences: List[str] = []
        for e in shuffled_edges:
            et          = e["type"]
            premises    = e.get("premises", [])
            conclusions = e.get("conclusions", [])
            if not conclusions:
                continue

            if et == "assign":
                sentences.append(literal_to_text(conclusions[0]).capitalize() + ".")
                continue

            if et != "implication":
                continue

            if premises:
                prem_str = " and ".join(literal_to_text(p) for p in premises)
                conc_str = " or ".join(literal_to_text(c) for c in conclusions)
                sent = f"If {prem_str}, then {conc_str}."
                if "anyone" in sent:
                    prem_str = prem_str.replace("anyone", "X")
                    conc_str = conc_str.replace("anyone", "X")
                    if random.random() < 0.5:
                        sent = f"For any X, if {prem_str}, then {conc_str}."
                    else:
                        sent = f"For any person X, if {prem_str}, then {conc_str}."
                sentences.append(sent)
            else:
                for c in conclusions:
                    sentences.append(literal_to_text(c) + ".")

        facts_str = "\n".join(sentences)
        info["facts_str"] = facts_str
        root_node_ids    = info.get("root_node_ids",    [])
        root_node_values = info.get("root_node_values", [])

        # TODO: only the branch-0 statement is provable (see aug_generator's
        # sabotage step); other branches are omitted for the time being.
        statement_lines = ["", "Here is a candidate statement:"]
        rid  = root_node_ids[0]
        rval = root_node_values[0]
        lit  = {"person": 1, "node": f"node{rid}", "neg": not rval}
        statement_lines.append(literal_to_text(lit))
        answer = literal_to_text(lit)

        # ---- the fading-instructions decision for this row ----
        gets_full_prompt = random.random() < full_prompt_fraction
        if gets_full_prompt:
            prompt = create_prompt_for_parser_think_answer_format_changes_for_target_specified(
                facts_str, statement_lines)
        else:
            prompt = create_prompt_short_instruction_only(facts_str, statement_lines)

        inputs.append(prompt)
        outputs.append(answer)
        kept_indices.append(orig_i)

    print(f"graphs_to_qa_with_fading_instructions: {len(kept_indices)} rows "
          f"(full_prompt_fraction={full_prompt_fraction})")
    return inputs, outputs, kept_indices


def graphs_to_qa(
    graphs: List[Dict[str, Any]],
    extra_info: List[Dict[str, Any]],
    seed: int = 0,
    max_workers: int = 16,
    checkpoint_path: Optional[str] = None,
    checkpoint_every: int = 25,
) -> Tuple[List[str], List[str], List[int]]:
    """Convert a list of bundled logic graphs into prompts and gold answers.

    Each input `graphs[i]` is the augmented graph produced by
    :func:`aug_generator.generate_uniform_depth_samples`; `extra_info[i]`
    must contain ``root_node_ids`` and ``root_node_values`` for that bundle
    (the candidate-statement roots and their gold truth values).

    The per-graph work has two halves: a `random`-seeded verbalisation step
    (must run sequentially so the seeded draws stay reproducible) and an
    LLM call (`create_prompt_for_parser`) that dominates wall-clock time.
    We do the first pass sequentially, then fan the LLM calls for the
    resulting `(facts_str, statement_lines)` pairs out across a thread pool
    -- this is I/O-bound so threads (not processes) are the right tool.

    A row whose LLM call still fails after `call_llm`'s internal retries is
    logged and dropped rather than raising -- one bad row (e.g. a Together
    500) shouldn't discard every other row's already-paid-for API call. If
    `checkpoint_path` is given, completed/failed row results are persisted
    there every `checkpoint_every` completions and reloaded on the next call
    with the same path, so a crash (OOM, node preemption, ...) only costs
    the in-flight batch instead of the whole run.

    Returns
    -------
    inputs : list[str]
        Natural-language prompts ready to be tokenised.
    outputs : list[str]
        The gold answer string (a verbalised literal), one per input.
    kept_indices : list[int]
        Indices into the original `graphs` / `extra_info` that survived
        (skipped empty-edge rows and rows whose LLM call failed are
        excluded) -- callers must filter their own `extra_info` by this
        list to stay aligned with `inputs`/`outputs`.
    """
    if seed is not None:
        random.seed(seed)

    # ---- pass 1 (sequential, deterministic): verbalise each graph ----
    llm_args:      List[Tuple[str, List[str]]] = []   # (facts_str, statement_lines)
    answers:       List[str] = []
    orig_indices:  List[int] = []   # index into the original graphs/extra_info

    for orig_i, (g, info) in enumerate(zip(graphs, extra_info)):
        edges = g["edges"]
        if not edges:
            continue

        # ---- person ids → human names (random per graph) ----
        names = list(_BASE_NAMES)
        random.shuffle(names)

        def person_to_name(pid: int) -> str:
            if pid == 0:
                return "anyone"
            return names[(pid - 1) % len(names)]

        # ---- node ids → 5-letter property strings ----
        node_ids: set = set()
        for e in edges:
            for lit in e.get("premises", []):
                node_ids.add(lit["node"])
            for lit in e.get("conclusions", []):
                node_ids.add(lit["node"])

        def random_prop() -> str:
            return "".join(random.choice(string.ascii_lowercase) for _ in range(5))

        # sort node ids so the property assignment is deterministic given the seed
        node2prop: Dict[str, str] = {nid: random_prop() for nid in sorted(node_ids)}

        def literal_to_text(lit: Dict[str, Any]) -> str:
            name = person_to_name(lit["person"])
            prop = node2prop[lit["node"]]
            return (f"{name} is not {prop}" if lit["neg"] else f"{name} is {prop}").strip()

        # ---- build fact sentences in shuffled edge order ----
        shuffled_edges = edges[:]
        random.shuffle(shuffled_edges)

        sentences: List[str] = []
        for e in shuffled_edges:
            et          = e["type"]
            premises    = e.get("premises", [])
            conclusions = e.get("conclusions", [])
            if not conclusions:
                continue

            if et == "assign":
                # a fact: "Alice is xxxxx."
                sentences.append(literal_to_text(conclusions[0]).capitalize() + ".")
                continue

            if et != "implication":
                continue  # unknown edge types are silently dropped

            if premises:
                prem_str = " and ".join(literal_to_text(p) for p in premises)
                conc_str = " or ".join(literal_to_text(c) for c in conclusions)
                sent = f"If {prem_str}, then {conc_str}."
                # if any "anyone" appears, re-realise as ∀-quantified text
                if "anyone" in sent:
                    prem_str = prem_str.replace("anyone", "X")
                    conc_str = conc_str.replace("anyone", "X")
                    if random.random() < 0.5:
                        sent = f"For any X, if {prem_str}, then {conc_str}."
                    else:
                        sent = f"For any person X, if {prem_str}, then {conc_str}."
                sentences.append(sent)
            else:
                # implication without premises: treat each conclusion as a bare fact
                for c in conclusions:
                    sentences.append(literal_to_text(c) + ".")

        # ---- emit candidate statements + the prompt ----
        facts_str = "\n".join(sentences)
        # Stashed so downstream reward functions (e.g. reward_score_v2_constraints_added.py)
        # can check that each premise a model cites is either a given axiom or an
        # earlier step's own conclusion, without having to re-parse the full prompt.
        info["facts_str"] = facts_str
        root_node_ids    = info.get("root_node_ids",    [])
        root_node_values = info.get("root_node_values", [])

        # randomise candidate order so the correct one isn't always first
        perm = random.sample(range(len(root_node_ids)), len(root_node_ids))
        # statement_lines = ["", "Here are some candidate statements:"]
        # answer = ""
        # for i in perm:
        #     rid  = root_node_ids[i]
        #     rval = root_node_values[i]
        #     lit  = {"person": 1, "node": f"node{rid}", "neg": not rval}
        #     statement_lines.append(literal_to_text(lit))
        #     if i == 0:
        #         answer = literal_to_text(lit)

        # TODO: only the branch-0 statement is provable (see aug_generator's
        # sabotage step); other branches are omitted for the time being.
        statement_lines = ["", "Here is a candidate statement:"]
        rid  = root_node_ids[0]
        rval = root_node_values[0]
        lit  = {"person": 1, "node": f"node{rid}", "neg": not rval}
        statement_lines.append(literal_to_text(lit))
        answer = literal_to_text(lit)

        llm_args.append((facts_str, statement_lines))
        answers.append(answer)
        orig_indices.append(orig_i)

    n = len(llm_args)

    # ---- resume from a prior checkpoint, if one exists ----
    # Rows that failed on a previous run are retried here rather than
    # permanently skipped -- a checkpoint reload may happen well after a
    # transient Together outage has cleared.
    completed: Dict[int, str] = {}   # local index (into llm_args) -> full_input
    failed:    set             = set()   # rows that failed *this* run, for reporting
    if checkpoint_path and os.path.exists(checkpoint_path):
        with open(checkpoint_path) as f:
            saved = json.load(f)
        completed = {int(k): v for k, v in saved.get("completed", {}).items()}
        n_prev_failed = len(saved.get("failed", []))
        print(f"graphs_to_qa: resumed checkpoint {checkpoint_path} "
              f"({len(completed)} done, {n_prev_failed} previously failed (will retry), {n} total)")

    def _save_checkpoint() -> None:
        if not checkpoint_path:
            return
        tmp = checkpoint_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"completed": completed, "failed": sorted(failed)}, f)
        os.replace(tmp, checkpoint_path)   # atomic, so a crash mid-write can't corrupt it

    def _run_one(i: int):
        try:
            facts_str, statement_lines = llm_args[i]
            return i, simple_qa_prompt(facts_str, statement_lines), None
        except Exception as e:
            return i, None, e

    # ---- pass 2 (parallel, I/O-bound): call the LLM for each pending row ----
    pending = [i for i in range(n) if i not in completed]
    if pending:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(_run_one, i) for i in pending]
            with tqdm(total=len(pending), desc="graphs_to_qa: LLM calls") as bar:
                for count, fut in enumerate(as_completed(futures), start=1):
                    i, full_input, err = fut.result()
                    if err is None:
                        completed[i] = full_input
                    else:
                        failed.add(i)
                        print(f"graphs_to_qa: row {i} failed after retries, dropping it: {err!r}")
                    bar.update(1)
                    if checkpoint_path and count % checkpoint_every == 0:
                        _save_checkpoint()
        _save_checkpoint()

    if failed:
        print(f"graphs_to_qa: dropped {len(failed)}/{n} rows that failed after retries")

    kept        = [i for i in range(n) if i in completed]
    inputs      = [completed[i]     for i in kept]
    outputs     = [answers[i]       for i in kept]
    kept_indices = [orig_indices[i] for i in kept]

    return inputs, outputs, kept_indices
