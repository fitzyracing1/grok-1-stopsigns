# Copyright 2026 fitzyracing1. Licensed under the Apache License, Version 2.0.
"""Walk vs drive on a tiny random Grok-1 (CPU): checker passes saved per stop-sign policy.

    python bench_stop_signs.py [--json out.json] [--max-new 32]
"""

import argparse
import json
import os
import platform

import jax
import sentencepiece

from stop_signs import (GrokGreedyLM, cpu_mesh, drive, parse_policy, random_params,
                        tiny_grok1_config, truncate_params, walk)

POLICIES = ["every:2", "every:4", "every:8", "sentence", "conf:0.5", "conf:0.9"]
PROMPT = "The answer to life the universe and everything is of course"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--checker-layers", type=int, default=4)
    ap.add_argument("--driver-layers", type=int, default=1)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    sp = sentencepiece.SentencePieceProcessor(model_file=os.path.join(here, "tokenizer.model"))
    mesh = cpu_mesh()
    pad_len = 16 + a.max_new + 32
    ck_cfg = tiny_grok1_config(num_layers=a.checker_layers)
    params = random_params(ck_cfg, mesh, seed=0)
    checker = GrokGreedyLM(ck_cfg, params, mesh, pad_len, decode=sp.id_to_piece)
    dr_cfg = tiny_grok1_config(num_layers=a.driver_layers)
    drivers = {
        f"truncated ({a.driver_layers} of {a.checker_layers} layers)":
            GrokGreedyLM(dr_cfg, truncate_params(params, a.driver_layers), mesh, pad_len,
                         decode=sp.id_to_piece),
        "independent random":
            GrokGreedyLM(dr_cfg, random_params(dr_cfg, mesh, seed=123), mesh, pad_len,
                         decode=sp.id_to_piece),
    }
    ids = sp.encode(PROMPT)
    walk(checker, ids, max_new_tokens=2)  # compile
    for d in drivers.values():
        d.greedy_token(ids)
    w = walk(checker, ids, max_new_tokens=a.max_new)
    rows = []
    print(f"jax {jax.__version__} on {jax.devices()[0].platform}, {platform.python_version()}")
    print(f"walk: {w.checker_forwards} checker passes, {w.elapsed_s:.2f}s")
    print(f"{'driver':34} {'policy':10} {'lossless':8} {'checker':>7} {'saved':>6} "
          f"{'driver':>6} {'acc':>4} {'rej':>4} {'bonus':>5} {'time':>6}")
    for name, drv in drivers.items():
        for pol in POLICIES:
            r = drive(drv, checker, ids, max_new_tokens=a.max_new, policy=parse_policy(pol))
            row = dict(driver=name, policy=pol, lossless=r.new_token_ids == w.new_token_ids,
                       walk_checker_passes=w.checker_forwards,
                       checker_passes=r.checker_forwards,
                       passes_saved=w.checker_forwards - r.checker_forwards,
                       pass_ratio=round(w.checker_forwards / r.checker_forwards, 2),
                       driver_passes=r.driver_forwards, accepted=r.accepted_draft,
                       rejected=r.rejected_draft, bonus=r.bonus_tokens,
                       walk_s=round(w.elapsed_s, 3), drive_s=round(r.elapsed_s, 3))
            rows.append(row)
            print(f"{name:34} {pol:10} {str(row['lossless']):8} {r.checker_forwards:7d} "
                  f"{row['passes_saved']:6d} {r.driver_forwards:6d} {r.accepted_draft:4d} "
                  f"{r.rejected_draft:4d} {r.bonus_tokens:5d} {r.elapsed_s:6.2f}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(dict(max_new_tokens=a.max_new, rows=rows), f, indent=2)
    if not all(r["lossless"] for r in rows):
        raise SystemExit("NOT LOSSLESS")


if __name__ == "__main__":
    main()
