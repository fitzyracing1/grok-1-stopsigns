# Grok-1

This repository contains JAX example code for loading and running the Grok-1 open-weights model.

Make sure to download the checkpoint and place the `ckpt-0` directory in `checkpoints` - see [Downloading the weights](#downloading-the-weights)

Then, run

```shell
pip install -r requirements.txt
python run.py
```

to test the code.

The script loads the checkpoint and samples from the model on a test input.

Due to the large size of the model (314B parameters), a machine with enough GPU memory is required to test the model with the example code.
The implementation of the MoE layer in this repository is not efficient. The implementation was chosen to avoid the need for custom kernels to validate the correctness of the model.

# Stop signs (speculative decoding)

> This fork adds stop-sign speculative decoding to Grok-1. It is not an official xAI
> project. The idea and policy names come from
> [fitzyracing1/stopsigns](https://github.com/fitzyracing1/stopsigns).

Plain greedy decoding **walks**: Grok-1 runs one full forward pass for every new token.
Stop signs let it **drive**: a small *driver* model with the same architecture and the same
`tokenizer.model` drafts tokens until a **stop sign** fires. Then Grok-1 (the *checker*)
checks the whole draft in **one** forward pass. Every drafted token that matches Grok-1's own
greedy choice is kept. At the first mismatch, Grok-1's token is used instead, and if the whole
draft is accepted, Grok-1 adds one bonus token. Every token kept is Grok-1's own greedy
argmax, so the output is **identical to walking, token for token (lossless)**. The only thing
that changes is how many Grok-1 passes it takes.

Stop-sign policies:

| policy | the driver stops... |
| --- | --- |
| `every:N` | after N drafted tokens |
| `sentence[:M]` | at a token containing `. ? ! ; :` (or after M tokens, default 16) |
| `conf:T` | when its top-token probability drops below T (max 16 tokens) |
| `a,b,c` | when any of the listed policies fires |

What was added:

- `stop_signs.py`: the policies, `walk` / `drive`, and `GrokGreedyLM`, which wraps any Grok-1
  `LanguageModelConfig` and its params as a greedy oracle (one call = one forward pass). It
  also has `tiny_grok1_config()` (Grok-1's architecture shrunk: 8-expert top-2 MoE, GQA,
  RoPE, the same 131,072-token vocab), `random_params()` (random weights in the checkpoint
  layout, with experts stored as int8 plus scales), and `truncate_params()`, which builds a
  driver from the checker's first N layers (a self-speculative draft model that needs no
  training).
- `runners.py`: `make_stop_sign_models(inference_runner, driver_layers=8)` returns
  `(driver, checker)` from a loaded `InferenceRunner`.
- `run_stop_signs.py`: the full-size run, the same setup as `run.py`, followed by walk vs drive.
- `tests/test_stop_signs.py`, `bench_stop_signs.py`, and the CPU CI in
  `.github/workflows/stop-signs-cpu.yml`.

## Run the tiny test (CPU, no checkpoint)

```shell
pip install -r requirements-cpu.txt     # Python 3.10-3.12
python -m pytest -v tests               # lossless check for every policy
python bench_stop_signs.py              # checker passes saved
```

The tests use randomly initialised tiny Grok-1 models: a 4-layer checker, plus a driver that
is either the checker's first layer or an unrelated random 1-layer model. They assert that
`drive` returns exactly what `walk` returns, for every policy and both drivers. The tiny
models run in float32, because XLA:CPU in jax 0.4.25 can't run Grok-1's bfloat16 attention
einsums.

Benchmark result on CPU (32 new tokens; walking takes 32 checker passes):

| driver | policy | lossless | checker passes | saved |
| --- | --- | --- | --- | --- |
| first 1 of 4 layers | every:2 | yes | 13 | 19 |
| first 1 of 4 layers | every:4 | yes | 9 | 23 |
| first 1 of 4 layers | every:8 | yes | 6 | 26 |
| first 1 of 4 layers | sentence | yes | 5 | 27 |
| first 1 of 4 layers | conf:0.5 | yes | 5 | 27 |
| independent random | every:4 | yes | 27 | 5 |
| independent random | sentence | yes | 26 | 6 |

These are random weights, so the text is gibberish. The numbers only show the bookkeeping:
lossless output, and how many checker passes a well-matched driver saves compared with a
poorly matched one. Wall-clock time is **not** better on CPU. The tiny driver costs about as
much as the tiny checker, and `GrokGreedyLM` recomputes the full context on every pass
instead of using the KV cache. The speedup needs a checker much bigger than its driver.

## Full size (untested)

```shell
python run_stop_signs.py every:4
```

This needs the 314B checkpoint (see below) and the same hardware as `run.py`, which is
roughly **8 large datacenter GPUs** (an 8-way model-parallel mesh). It has **not been run**.
The driver is Grok-1's own first 8 layers, so it shares the tokenizer and needs no extra
weights.

# Model Specifications

Grok-1 is currently designed with the following specifications:

- **Parameters:** 314B
- **Architecture:** Mixture of 8 Experts (MoE)
- **Experts Utilization:** 2 experts used per token
- **Layers:** 64
- **Attention Heads:** 48 for queries, 8 for keys/values
- **Embedding Size:** 6,144
- **Tokenization:** SentencePiece tokenizer with 131,072 tokens
- **Additional Features:**
  - Rotary embeddings (RoPE)
  - Supports activation sharding and 8-bit quantization
- **Maximum Sequence Length (context):** 8,192 tokens

# Downloading the weights

You can download the weights using a torrent client and this magnet link:

```
magnet:?xt=urn:btih:5f96d43576e3d386c9ba65b883210a393b68210e&tr=https%3A%2F%2Facademictorrents.com%2Fannounce.php&tr=udp%3A%2F%2Ftracker.coppersurfer.tk%3A6969&tr=udp%3A%2F%2Ftracker.opentrackr.org%3A1337%2Fannounce
```

or directly using [HuggingFace 🤗 Hub](https://huggingface.co/xai-org/grok-1):
```
git clone https://github.com/xai-org/grok-1.git && cd grok-1
pip install huggingface_hub[hf_transfer]
huggingface-cli download xai-org/grok-1 --repo-type model --include ckpt-0/* --local-dir checkpoints --local-dir-use-symlinks False
```

# License

The code and associated Grok-1 weights in this release are licensed under the
Apache 2.0 license. The license only applies to the source files in this
repository and the model weights of Grok-1.

The stop-sign additions are also Apache 2.0; see `NOTICE` for attribution (including the
MIT-licensed [fitzyracing1/stopsigns](https://github.com/fitzyracing1/stopsigns)).
