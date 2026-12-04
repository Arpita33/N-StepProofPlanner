#!/usr/bin/env python3
"""
Generates a train/test parquet pair where each depth bucket has EXACTLY
n_train // d_curr rows, by retrying LLM calls until the target is met.

Usage:
    python uniform_depth_generator_v2.py --d_curr 6 --branches 4 \
        --n_train 10000 --n_test 1000

    # only some depths: n_train // len(depths) and n_test // len(depths) rows each
    python uniform_depth_generator_v2.py --depths 25,30,35,40 --branches 4 --per_depth_edges \
        --n_train 0 --n_test 4
"""

import argparse
import os
import random
import json
from typing import Dict, List

from aug_generator import generate_uniform_depth_samples
from graph_to_qa import graphs_to_qa


def depth_hist(infos: List[Dict]) -> Dict[int, int]:
    out: Dict[int, int] = {}
    for x in infos:
        out[x["target_depth"]] = out.get(x["target_depth"], 0) + 1
    return dict(sorted(out.items()))


def generate_until_full(
    target_per_depth: int,
    d_curr: int,
    branches: int,
    total_edges: int,
    num_persons: int,
    max_arity: int,
    p_small_arity: float,
    p_forall: float,
    no_reuse: bool,
    no_disjunction: bool,
    no_negation: bool,
    no_conjunction: bool,
    max_workers: int,
    checkpoint_path: str,
    seed: int,
    split_name: str,
    per_depth_edges: bool = False,
    depths: List[int] = None,
):
    """
    Keep generating and calling the LLM until every depth bucket
    has exactly target_per_depth rows.
    """
    # bucket[d] = list of (input, output) tuples
    buckets: Dict[int, List] = {d: [] for d in (depths or range(1, d_curr + 1))}

    # load checkpoint if it exists
    if os.path.exists(checkpoint_path):
        print(f"[{split_name}] Loading checkpoint from {checkpoint_path}")
        with open(checkpoint_path) as f:
            saved = json.load(f)
        for d_str, rows in saved.items():
            d = int(d_str)
            if d in buckets:
                buckets[d] = rows
        print(f"[{split_name}] Checkpoint depths: { {d: len(v) for d, v in buckets.items()} }")

    attempt = 0
    rng_seed = seed

    while True:
        # check which buckets still need more rows
        needs = {d: target_per_depth - len(v) for d, v in buckets.items() if len(v) < target_per_depth}
        if not needs:
            print(f"[{split_name}] All buckets full!")
            break

        total_needed = sum(needs.values())
        attempt += 1
        # oversample by 30% to account for expected LLM failures
        n_generate = int(total_needed * 1.3)

        print(f"[{split_name}] Attempt {attempt}: need {needs}, generating {n_generate} samples (seed={rng_seed})")

        # generate graphs — these are cheap (no LLM)
        graphs, extra_info, _, _ = generate_uniform_depth_samples(
            n_train=n_generate,
            n_test=0,
            num_persons=num_persons,
            total_edges=total_edges,
            branches=branches,
            max_depth=d_curr,
            max_arity=max_arity,
            no_reuse=no_reuse,
            no_disjunction=no_disjunction,
            no_negation=no_negation,
            no_conjunction=no_conjunction,
            p_small_arity=p_small_arity,
            p_forall=p_forall,
            p_negate_node=0.5,
            p_sibling_neg=0.5,
            seed=rng_seed,
            per_depth_edges=per_depth_edges,
            depths=sorted(needs) if depths else None,   # only the depths still short
        )

        # call LLM to verbalize — some rows may be dropped on failure
        inputs, outputs, kept_indices = graphs_to_qa(
            graphs, extra_info,
            seed=rng_seed,
            max_workers=max_workers,
            checkpoint_path=None,   # no sub-checkpoint; we checkpoint at bucket level
        )
        kept_extras = [extra_info[i] for i in kept_indices]

        # fill buckets, stopping each at target_per_depth
        for inp, out, ex in zip(inputs, outputs, kept_extras):
            d = ex["target_depth"]
            if d in buckets and len(buckets[d]) < target_per_depth:
                buckets[d].append((inp, out, ex))

        current = {d: len(v) for d, v in buckets.items()}
        print(f"[{split_name}] After attempt {attempt}: {current}")

        # save checkpoint after every attempt
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
        with open(checkpoint_path, "w") as f:
            json.dump({str(d): v for d, v in buckets.items()}, f)
        print(f"[{split_name}] Checkpoint saved.")

        rng_seed += 1000   # different seed each retry so we get fresh graphs

    # flatten buckets into parallel lists, shuffle so depth doesn't leak into row order
    all_rows = [(inp, out, ex) for rows in buckets.values() for inp, out, ex in rows]
    random.Random(seed).shuffle(all_rows)

    inputs  = [r[0] for r in all_rows]
    outputs = [r[1] for r in all_rows]
    extras  = [r[2] for r in all_rows]
    return inputs, outputs, extras


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate train/test parquet with EXACTLY n_train//d_curr rows per depth bucket."
    )
    parser.add_argument("--d_curr",        type=int,   default=None,
                        help="make every depth 1..d_curr (required unless --depths is given)")
    parser.add_argument("--depths",        type=str,   default=None,
                        help="comma-separated depths to make instead, e.g. 25,30,35,40 (d_curr = the largest)")
    parser.add_argument("--n_train",       type=int,   default=10000)
    parser.add_argument("--n_test",        type=int,   default=1000)
    parser.add_argument("--branches",      type=int,   default=4)
    parser.add_argument("--total_edges",   type=int,   default=None)
    parser.add_argument("--num_persons",   type=int,   default=2)
    parser.add_argument("--max_arity",     type=int,   default=2)
    parser.add_argument("--p_small_arity", type=float, default=1.0)
    parser.add_argument("--p_forall",      type=float, default=0.5)
    parser.add_argument("--no_reuse",       action="store_true")
    parser.add_argument("--no_disjunction", action="store_true")
    parser.add_argument("--no_negation",    action="store_true")
    parser.add_argument("--no_conjunction", action="store_true")
    parser.add_argument("--seed",          type=int,   default=0)
    parser.add_argument("--suffix",        type=str,   default="")
    parser.add_argument("--max_workers",   type=int,   default=16)
    parser.add_argument("--per_depth_edges", action="store_true",
                        help="edge budget of each problem = branches * its own depth "
                             "(default: one budget, --total_edges or branches * d_curr, for all problems)")
    parser.add_argument("--out_dir",       type=str,
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "uniform_depth_curriculum"))
    args = parser.parse_args()

    depths = sorted({int(d) for d in args.depths.split(",") if d.strip()}) if args.depths else None
    if depths:
        args.d_curr = max(depths)
    elif args.d_curr is None:
        parser.error("give --d_curr or --depths")
    depth_list = depths or list(range(1, args.d_curr + 1))

    total_edges = args.total_edges or args.branches * args.d_curr

    # exact target per bucket
    target_per_depth_train = args.n_train // len(depth_list)
    target_per_depth_test  = args.n_test  // len(depth_list)

    print(f"Target: {target_per_depth_train} train rows per depth, {target_per_depth_test} test rows per depth")
    print(f"Total train: {target_per_depth_train * len(depth_list)}, total test: {target_per_depth_test * len(depth_list)}")

    suffix = f"{args.p_forall*100:.0f}%forall"
    suffix += "_no_reuse"       if args.no_reuse       else ""
    suffix += "_no_disjunction" if args.no_disjunction else ""
    suffix += "_no_negation"    if args.no_negation     else ""
    suffix += "_no_conjunction" if args.no_conjunction  else ""
    suffix += "_uniform_depth_retrying"
    suffix += "_per_depth_edges" if args.per_depth_edges else ""
    suffix += f"_depths{'-'.join(map(str, depths))}" if depths else ""
    suffix += f"_{args.suffix}" if args.suffix          else ""

    os.makedirs(args.out_dir, exist_ok=True)
    checkpoint_dir = os.path.join(args.out_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    fname_base = os.path.join(
        args.out_dir,
        f"search_logic_{'bxd' if args.per_depth_edges else total_edges}_{args.d_curr}_{args.branches}_{args.num_persons}_{suffix}",
    )

    train_checkpoint = os.path.join(checkpoint_dir, os.path.basename(fname_base) + "_train.json")
    test_checkpoint  = os.path.join(checkpoint_dir, os.path.basename(fname_base) + "_test.json")

    # ---- generate train ----
    print("\n=== Generating TRAIN set ===")
    train_inputs, train_outputs, train_extras = generate_until_full(
        target_per_depth=target_per_depth_train,
        d_curr=args.d_curr,
        branches=args.branches,
        total_edges=total_edges,
        num_persons=args.num_persons,
        max_arity=args.max_arity,
        p_small_arity=args.p_small_arity,
        p_forall=args.p_forall,
        no_reuse=args.no_reuse,
        no_disjunction=args.no_disjunction,
        no_negation=args.no_negation,
        no_conjunction=args.no_conjunction,
        max_workers=args.max_workers,
        checkpoint_path=train_checkpoint,
        seed=args.seed,
        split_name="TRAIN",
        per_depth_edges=args.per_depth_edges,
        depths=depths,
    )

    # ---- generate test ----
    print("\n=== Generating TEST set ===")
    test_inputs, test_outputs, test_extras = generate_until_full(
        target_per_depth=target_per_depth_test,
        d_curr=args.d_curr,
        branches=args.branches,
        total_edges=total_edges,
        num_persons=args.num_persons,
        max_arity=args.max_arity,
        p_small_arity=args.p_small_arity,
        p_forall=args.p_forall,
        no_reuse=args.no_reuse,
        no_disjunction=args.no_disjunction,
        no_negation=args.no_negation,
        no_conjunction=args.no_conjunction,
        max_workers=args.max_workers,
        checkpoint_path=test_checkpoint,
        seed=args.seed + 99999,   # different seed from train
        split_name="TEST",
        per_depth_edges=args.per_depth_edges,
        depths=depths,
    )

    # ---- save parquets ----
    import datasets

    def _to_dataset(inputs, outputs, extras):
        return datasets.Dataset.from_dict({
            "index":        list(range(len(inputs))),
            "data_source":  ["premise_based"] * len(inputs),
            "prompt":       [[{"content": x, "role": "user"}] for x in inputs],
            "reward_model": [{"style": "rule", "ground_truth": [x]} for x in outputs],
            "extra_info":   extras,
        })

    _to_dataset(train_inputs, train_outputs, train_extras).to_parquet(f"{fname_base}_train.parquet")
    _to_dataset(test_inputs,  test_outputs,  test_extras).to_parquet(f"{fname_base}_test.parquet")

    print("\nWrote:")
    print(f"  {fname_base}_train.parquet")
    print(f"  {fname_base}_test.parquet")
    print(f"\nFinal train depth distribution: {depth_hist(train_extras)}")
    print(f"Final test  depth distribution: {depth_hist(test_extras)}")
    print("\n=== Final Bucket Sizes ===")
    for d in depth_list:
        print(f"  Depth {d}: {sum(1 for ex in train_extras if ex['target_depth'] == d)} train, "
              f"{sum(1 for ex in test_extras if ex['target_depth'] == d)} test")