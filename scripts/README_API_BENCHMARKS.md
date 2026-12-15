# GPT/Gemini API inference on the fixed 500-sample datasets

Run from DS319. The new runner uses `openai.OpenAI` and
`client.chat.completions.create` for both providers.

| Dataset | Provider | Shots | Questions per run |
| --- | --- | --- | --- |
| EmbSpatial-Bench | GPT-5.4 nano | 0, 1 | 500 |
| EmbSpatial-Bench | Gemini 3.1 | 0, 1 | 500 |
| SpatialMQA | GPT-5.4 nano | 0, 1 | 500 |

All six runs total 3,000 successful requests, plus any API retries. SpatialMQA
with Gemini is excluded from the job matrix even if both providers are selected.
The old inference files and main dispatcher are unchanged.

## Setup

```bash
python3 -m pip install -r src/requirements/requirement_api_benchmarks.txt
```

Set these values in DS319/.env or pass another file with `--env-file`:

```dotenv
GPT_API_KEY=your_gpt_key
GEMINI_API_KEY=your_gemini_key
GPT_MODEL=gpt-5.4-nano
GPT_BASE_URL=https://api.openai.com/v1
GEMINI_MODEL=gemini-3.1-flash-lite
GEMINI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
```

The Gemini model default matches the old Gemini scripts. Change
`GEMINI_MODEL` to the exact Gemini 3.1 model ID provided by your API service.
The default Gemini endpoint calls Google directly using its
[OpenAI compatibility endpoint](https://ai.google.dev/gemini-api/docs/openai).
For the old TokenLab gateway, set `GEMINI_BASE_URL=https://api.tokenlab.sh/v1`
and use the gateway's key. For a GPT gateway, set `GPT_BASE_URL` explicitly. A key's
name alone cannot identify its API endpoint. Environment variables override
values loaded from the env file; CLI model/endpoint flags override both.

## Data

`data/embspatial/test_500.jsonl` uses the same 500 IDs, order, questions, options
and answers as `../ASTRA/dataset/embspatial_500/test.jsonl`. Its image filenames
point to DS319's existing `data/embspatial/images/`. The source subset was
seed-42 sampled with balanced relation quotas and proportional data-source
quotas. No new random test subset is selected during inference.

SpatialMQA uses `src/datasets/data/test_500.jsonl` unchanged. Supply the directory
containing its COCO JPEGs with `--spatialmqa-images`. On this machine it is:

```text
/home/hainas-1/mh-lam/hf_cache/hub/datasets--liuziyan--SpatialMQA/snapshots/2c297135743209b91fe0729c033b49bb1d72f788/images
```

To recreate both inputs from the existing ASTRA subset and uploaded
`ASTRA/dataset/test_images.zip`, run:

```bash
python3 scripts/prepare_api_benchmarks.py
```

This verifies the subset against DS319's full EmbSpatial test split, preserves
its order and labels, extracts the archive into `data/images/COCO2017/`, and
saves source checksums in `data/embspatial/api_500_preparation.json`. After this
step, no `--spatialmqa-images` flag is needed on this machine.

Each input JSONL must have exactly 500 unique IDs. The runner checks answers,
options, image availability and image decoding before making API requests.
Data files and images are ignored by git, so copy them separately on another
machine. Overrides: `--embspatial-data`, `--embspatial-images`,
`--spatialmqa-data`, `--spatialmqa-images`.

## Run

Replace `/path/to/coco/images` below with the directory above or your own:

```bash
# Validate both datasets, all images and the six-job plan without calling APIs.
bash scripts/api_benchmarks.sh --dry-run --spatialmqa-images /path/to/coco/images

# Optional two-question smoke run, isolated from the full outputs.
bash scripts/api_benchmarks.sh --limit 2 --output-dir outputs/api_benchmarks_smoke \
  --env-file ../ASTRA/.env --spatialmqa-images /path/to/coco/images

# Full six-job run. Repeat the same command to resume.
bash scripts/api_benchmarks.sh --env-file ../ASTRA/.env \
  --spatialmqa-images /path/to/coco/images

# Only EmbSpatial, or only GPT on SpatialMQA:
bash scripts/api_benchmarks.sh --datasets embspatial --env-file ../ASTRA/.env
bash scripts/api_benchmarks.sh --datasets spatialmqa --models gpt \
  --env-file ../ASTRA/.env --spatialmqa-images /path/to/coco/images
```

Further options include `--shots 0`/`--shots 1`, `--gpt-model`, `--gemini-model`,
`--gpt-base-url`, `--gemini-base-url`, `--delay`, `--timeout`, `--max-retries`,
`--max-tokens` and `--reasoning-effort`. See `--help`.
Use `--workers 4` to allow four requests in flight; the default is sequential.
Only a bounded window is submitted, and predictions are saved in dataset order.
After interruption, up to `workers - 1` in-flight responses may need to be
requested again. Worker count and delay can be adjusted when resuming.

For the confirmed Gemini project quota of 4,000 RPM, this shortcut runs both
EmbSpatial Gemini settings with 32 concurrent requests and no added delay:

```bash
bash scripts/gemini_infer_500_fast.sh
```

It loads `../ASTRA/.env` by default; pass `--env-file` to override it. Completed
predictions are reused. The flag controls concurrency, rather than forcing
4,000 requests each minute; actual throughput depends on API latency.

## Prompts, examples and scoring

Both providers use the exact instruction text, question/options template and
image ordering from `inference_gemini_0_shot.py` and
`inference_gemini_1_shot.py`. Images are RGB JPEG quality 95, as in those files.
The query's gold answer is never included in the request.

One fixed seed-42 example is shared across providers for each dataset.
SpatialMQA prefers the old `ALL_EXAMPLES` when a non-test image is available,
otherwise uses an actual MCQ from `src/datasets/data/train.jsonl`. EmbSpatial
uses SFT train depth QA with its actual object names as options; the SFT train
release has no MCQ distractors. Neither uses an example image in the full
500-question evaluation set. Training paths can be overridden with
`--embspatial-train`/`--spatialmqa-train`. The selected example is saved in config.

GPT uses `max_completion_tokens=256` and `reasoning_effort=none` by default.
This uses the supported completion token parameter and gives room for the full
sentence options in EmbSpatial. Gemini uses `max_tokens=256`. No temperature is
forced. Request schema reference: [OpenAI Chat Completions](https://developers.openai.com/api/reference/python/resources/chat/subresources/completions/methods/create).

EmbSpatial uses the existing `choice_semantic_v2` parser and metrics. SpatialMQA
accepts an exact option, a single answer letter, or common relation aliases,
then uses existing SpatialMQA metrics. Ambiguous answers count as invalid and
incorrect. Parsing never uses the gold answer to infer a prediction.

Outputs are under `outputs/api_benchmarks_500/{dataset}/{provider}_{shot}shot/`:

- `config.json`: model, endpoint, seed, example, prompt, source and code digests.
- `samples.json`: ordered evaluation records.
- `predictions.jsonl`: raw answer, parsed choice, correctness, token usage,
  latency, requested/returned model and response ID; flushed after every answer.
- `metrics.json`: completion status, sample count and dataset-specific metrics.

`summary.json` contains the completed jobs in the selected invocation. Metrics
are fractions, not percentages. On API failures or empty/truncated responses,
the runner stops and retains earlier answers. API errors are not stored as
model predictions. Rerunning resumes at the next unfinished question. It refuses
to mix outputs if the model, endpoint, input, example, generation settings or
runner code changed; choose a new `--output-dir` for another configuration.

Run the isolated, mocked tests without spending API credits:

```bash
python3 -m unittest discover -s tests -p test_api_benchmarks.py -v
```
