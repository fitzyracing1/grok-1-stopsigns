# Copyright 2026 fitzyracing1. Licensed under the Apache License, Version 2.0.
"""Full-size Grok-1 with stop signs (UNTESTED: needs the 314B checkpoint and ~8 large GPUs).

Same setup as run.py, then decodes greedily twice: walking (one Grok-1 pass per token)
and driving (a truncated Grok-1 drafts, full Grok-1 checks at stop signs).
"""

import logging
import sys

from run import CKPT_PATH
from runners import InferenceRunner, ModelRunner, make_stop_sign_models
from stop_signs import GROK1_EOS_TOKEN, drive, grok1_config, parse_policy, walk


def main(policy: str = "every:4", driver_layers: int = 8, max_new_tokens: int = 100):
    inference_runner = InferenceRunner(
        pad_sizes=(1024,),
        runner=ModelRunner(model=grok1_config(), bs_per_device=0.125, checkpoint_path=CKPT_PATH),
        name="local",
        load=CKPT_PATH,
        tokenizer_path="./tokenizer.model",
        local_mesh_config=(1, 8),
        between_hosts_config=(1, 1),
    )
    inference_runner.initialize()
    driver, checker = make_stop_sign_models(inference_runner, driver_layers=driver_layers)
    tok = inference_runner.tokenizer
    ids = tok.encode("The answer to life the universe and everything is of course")
    w = walk(checker, ids, max_new_tokens=max_new_tokens, eos_id=GROK1_EOS_TOKEN)
    d = drive(driver, checker, ids, max_new_tokens=max_new_tokens,
              policy=parse_policy(policy), eos_id=GROK1_EOS_TOKEN)
    print("walk :", tok.decode(w.new_token_ids), f"({w.checker_forwards} Grok-1 passes)")
    print("drive:", tok.decode(d.new_token_ids), f"({d.checker_forwards} Grok-1 passes)")
    print("lossless:", w.new_token_ids == d.new_token_ids)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main(*sys.argv[1:2])
