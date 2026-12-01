"""Stop-sign decoding on a tiny, randomly initialised Grok-1 (CPU)."""

import os

import pytest
import sentencepiece

from stop_signs import (
    EveryN, GrokGreedyLM, LowConfidence, SentenceBoundary, AnyOf, cpu_mesh, drive,
    parse_policy, random_params, tiny_grok1_config, truncate_params, walk,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POLICIES = ["every:1", "every:4", "every:8", "sentence", "conf:0.5", "sentence,conf:0.5,every:6"]
PROMPTS = [
    "The answer to life the universe and everything is of course",
    "Stop signs let the driver go fast",
]
MAX_NEW = 20


@pytest.fixture(scope="module")
def setup():
    mesh = cpu_mesh()
    sp = sentencepiece.SentencePieceProcessor(model_file=os.path.join(ROOT, "tokenizer.model"))
    ck_cfg = tiny_grok1_config(num_layers=4)
    params = random_params(ck_cfg, mesh, seed=0)
    checker = GrokGreedyLM(ck_cfg, params, mesh, pad_len=64, decode=sp.id_to_piece)
    # Driver 1: the checker's first layer (self-speculative, shares weights + tokenizer).
    trunc = GrokGreedyLM(tiny_grok1_config(num_layers=1), truncate_params(params, 1), mesh,
                         pad_len=64, decode=sp.id_to_piece)
    # Driver 2: an unrelated random tiny Grok-1 (worst case: it rarely agrees).
    other_cfg = tiny_grok1_config(num_layers=1)
    other = GrokGreedyLM(other_cfg, random_params(other_cfg, mesh, seed=123), mesh, pad_len=64,
                         decode=sp.id_to_piece)
    walks = {p: walk(checker, sp.encode(p), max_new_tokens=MAX_NEW) for p in PROMPTS}
    return dict(sp=sp, checker=checker, drivers={"truncated": trunc, "independent": other},
                walks=walks)


def test_tokenizer_matches_vocab(setup):
    assert setup["sp"].get_piece_size() == setup["checker"].config.vocab_size


@pytest.mark.parametrize("driver_name", ["truncated", "independent"])
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("prompt", PROMPTS)
def test_drive_is_lossless(setup, driver_name, policy, prompt):
    sp, checker = setup["sp"], setup["checker"]
    w = setup["walks"][prompt]
    d = drive(setup["drivers"][driver_name], checker, sp.encode(prompt),
              max_new_tokens=MAX_NEW, policy=parse_policy(policy))
    assert d.new_token_ids == w.new_token_ids
    assert d.accepted_draft + d.rejected_draft + d.bonus_tokens == MAX_NEW
    assert d.checker_forwards == d.stop_signs


def test_truncated_driver_saves_checker_passes(setup):
    sp, checker = setup["sp"], setup["checker"]
    prompt = PROMPTS[0]
    d = drive(setup["drivers"]["truncated"], checker, sp.encode(prompt),
              max_new_tokens=MAX_NEW, policy=parse_policy("every:4"))
    assert d.checker_forwards < setup["walks"][prompt].checker_forwards


def test_verify_matches_stepwise(setup):
    sp, checker = setup["sp"], setup["checker"]
    ids = sp.encode(PROMPTS[0])
    draft = [5, 77, 1234]
    proposed = checker.greedy_verify(ids, draft)
    stepwise = [checker.greedy_token(ids + draft[:i]).token_id for i in range(len(draft) + 1)]
    assert proposed == stepwise


def test_eos_stops(setup):
    """With eos set to the first greedy token, both walk and drive stop after one token."""
    sp, checker = setup["sp"], setup["checker"]
    ids = sp.encode(PROMPTS[0])
    eos = setup["walks"][PROMPTS[0]].new_token_ids[0]
    w = walk(checker, ids, max_new_tokens=MAX_NEW, eos_id=eos)
    d = drive(setup["drivers"]["truncated"], checker, ids, max_new_tokens=MAX_NEW,
              policy=EveryN(4), eos_id=eos)
    assert w.new_token_ids == d.new_token_ids == [eos]


def test_parse_policy():
    assert parse_policy("every:3") == EveryN(3)
    assert parse_policy("sentence") == SentenceBoundary()
    assert parse_policy("sentence:7") == SentenceBoundary(max_draft=7)
    assert parse_policy("conf:0.4") == LowConfidence(0.4)
    assert isinstance(parse_policy("sentence,conf:0.5"), AnyOf)
    for bad in ["", "warp:9", "every:0", "conf:2"]:
        with pytest.raises(ValueError):
            parse_policy(bad)
