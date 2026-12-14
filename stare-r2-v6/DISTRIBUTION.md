# What is distributed, what is not, and why

The records in `records/` are a subset of the run archive of the definitive stare-r2-v6 batch. Each distributed
file is byte-identical to the archived file, with one exception: the encrypted reasoning payloads were removed from
20 `calls.jsonl` files (see below). `SHA256SUMS` lists every distributed record and the copied analysis and launch
scripts. The analysis scripts are byte-identical to the ones used, whose hashes are stamped in the definitive tables;
the launch scripts hold the commands as run, with their comments removed. The archive was reviewed before release,
and the result of that review is below. Sizes are in decimal megabytes (MB).

## Included

| Records | Files | Size |
|---|---|---|
| Portfolio values (`values.csv`) of every DRL evaluation, LLM run and baseline | 440 | 7 MB |
| Run metadata (`meta.json`, `train_meta.json`, `manifest.json`) | 480 | < 1 MB |
| DRL training logs (`train_log.jsonl`) | 40 | < 1 MB |
| LLM calls (`calls.jsonl`: messages, responses, usage) and daily decisions (`decisions.jsonl`) | 80 | 152 MB |
| Definitive analysis tables (`records/analysis/`) | 23 | < 1 MB |
| DRL environment (`pip_freeze.txt`, `device.txt`) and market-data manifest | 3 | < 1 MB |

The 40 trained DRL models (`model_final.zip`, 167 MB) are not in the git history. They are attached to the GitHub
release `stare-r2-v6` as `stare-r2-v6-drl-models.tar`. Each evaluation's `meta.json` records the SHA-256 of the
model it used, and `replay_drl_values.py` checks every model file against it before loading it. The models are
released under the repository's MIT license.

## Encrypted reasoning payloads (removed)

GPT-5.4 and Gemini 3 Flash returned, with each response, reasoning items of type `reasoning.encrypted`. These are
opaque strings that only the provider can decrypt, and they are not needed to verify any reported result. The
providers' terms also protect this content. OpenAI's Usage Policies forbid attempts to extract protected
reasoning. Google's Gemini API terms forbid attempts to extract or replicate any component of the service. These
strings were therefore not distributed:

- In the 20 `calls.jsonl` files of these two models, each such item's `data` field is `null`, followed by
  `data_removed_sha256` (the SHA-256 of the removed string) and `data_removed_chars` (its length). This covers
  10,102 payloads and 72.7 MB.
- The edit was made on the raw text, so every other byte of these files is unchanged.
- [`encrypted_reasoning_removed.csv`](encrypted_reasoning_removed.csv) gives the archive and published SHA-256 of
  each edited file.
- The readable reasoning text returned by the providers is kept: GPT-5.4 `reasoning.summary` items and Gemini 3
  Flash `reasoning.text` items.

## Market data

The price files are not distributed. The records still carry information derived from them:

- **Prompts.** The LLM prompts contain technical features computed from adjusted prices (`norm_price`,
  `macd_rel`, `rsi`, `stoch_k`, `fr20`), rounded to four or five decimals.
- **Labels and dates.** The prompts use pseudonymous asset labels and no dates. However, each run's
  `manifest.json` maps labels to tickers, and `decisions.jsonl` maps steps to dates.
- **Daily returns.** `norm_price` is the close divided by the highest close of the previous 252 days. The ratio of
  two consecutive values therefore gives the close-to-close return on most days.
- **Consequence.** The records carry the 2019–2020 daily returns of the adjusted series to about 1e-4, but not
  their price levels.

## Not included

| Archive content | Reason |
|---|---|
| Price files `ohlcv_adjusted.csv` and `ohlcv_unadjusted_with_actions.csv` | Yahoo Finance data, whose terms restrict redistribution. Their manifest (download date, yfinance version, SHA-256) is in `records/market_data/`, and `stare_r2.data.download` fetches the same series. |
| `records.jsonl` of DRL evaluations and baselines (400 files, about 656 MB) | Each line stores the adjusted open prices used for the fills, so these files contain price levels. Table 1 does not use them. |
| Spending ledgers, pilot files and the standard-output logs of the batch | Operational files of the compute server. Per-call token usage and cost are already in `calls.jsonl`. |
| Runs made under earlier protocol versions | Not part of the reported results. |
| Internal working documents of the study | Some code comments, manifest notes and analysis-table notes cite them. The manifest summarizes their content where the protocol depends on it, for example `inference.calibration_result`. |

## Credentials

No credential is distributed.

**How the key was handled.** The OpenRouter key was read from the `OPENROUTER_API_KEY` environment variable, which
the launch script exported from a key file outside the repository. The client builds the authorization header in
code (`stare_r2/llm.py`) and records only HTTP status codes, never request headers.

**Scan.** The protocol code (`stare_r2/`, `configs/stare_r2/`, `tests/stare_r2/`), the scripts in this folder and
every distributed record were scanned for API-key, token, private-key, authorization-header and signed-URL
patterns. The only match is the header-building code in `stare_r2/llm.py`. The code of the original submission
also builds authorization headers from a key it reads at run time (`agents/llms/`). In the encrypted payloads,
the scan also matched key-like patterns that were coincidental substrings of the base64 ciphertext, not
credentials; the payloads are not distributed.

**Identifiers.** `calls.jsonl` also holds the provider's generation identifiers (`response_id`) and reasoning-item
identifiers. They can be used only with the account's key.

## Paths and names in hash-pinned files

Some files are distributed exactly as written, so that their hashes stay valid: the DRL evaluation metadata
(`meta.json`, field `model`), the analysis scripts, the protocol manifests and the code in `stare_r2/`. The metadata
and the default paths of the analysis and launch scripts contain absolute paths on the compute server or on a
workstation, the name of the private development repository and the name of a local conda environment. Some comments
in `stare_r2/`, manifest notes and analysis-table notes name internal working documents and the short host name of
the compute server (`frank1`, also in the folder name `round3_frank`). One revision note of the protocol (in
`stare_r2/protocol.py` and the manifest) and one output line of `analysis_scripts/llm_report.py` name an author by
first name. Environment variables or command-line flags override every default path. None of these files contains
an email address, a host credential or a key.

## Terms

The repository's MIT license covers the code written by the authors. The run records are provided so that the
reported results can be verified and studied, under the following terms.

- **Model outputs.** The records include outputs of four models: GPT-5.4 (served by OpenAI), Claude Sonnet 4.6
  (Anthropic), Gemini 3 Flash (Google AI Studio) and Gemma 3 27B (DeepInfra).
  - **Access.** They were called through OpenRouter, whose terms (sections 5.1 and 6.1) leave ownership of outputs
    and their use conditions to each model's terms.
  - **Ownership.** The OpenAI Services Agreement (section 4.1) and the Anthropic Commercial Terms (section B)
    assign the provider's rights in outputs to the customer. Google's Gemini API terms claim no ownership of
    generated content. The Gemma Terms of Use (section 3.3) claim no rights in outputs.
  - **Training.** OpenAI's Usage Policies restrict using outputs to supply training material for alternatives to
    OpenAI models. Anthropic's Usage Policy forbids using outputs to train AI models without its authorization.
- **No training use.** The model outputs in these records must not be used to train, fine-tune or distill AI
  models.
- **Labelling.** Every call record names the model and the provider that produced it. The outputs are
  machine-generated.
- **Market data.** The records include features derived from Yahoo Finance data. No rights beyond the authors' own
  are granted for this content.
