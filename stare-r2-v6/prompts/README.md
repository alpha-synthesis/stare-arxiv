# Prompts of the 40 LLM runs (protocol stare-r2-v6, pseudonym condition)

The files in this folder were extracted from the recorded calls (`records/llm/pseudonym/<model>/run_<k>/calls.jsonl`,
first attempt at step 0), as sent. `index.json` gives the SHA-256 of each text and the runs that received it: a
count for the system and strategy texts, which all 40 runs received, and the list of runs for each decision text.

| File | Role | Sent to |
|---|---|---|
| `system.txt` | System message: task, execution timing, cost, objective, feature definitions | every call of all 40 runs |
| `strategy_user_step0.txt` | Strategy stage: commit to one style for the episode, given the table at the first close | all 40 runs (identical text) |
| `decision_user_step0_*.txt` | First daily decision, one file per committed style | 23 runs `mean_reversion`, 10 `risk_off`, 7 `trend_following` |

Each run makes one strategy call and then 504 daily decisions, from the close of 2019-01-02 to the close of
2020-12-30. A decision prompt repeats the committed style, lists the 29 output positions (28 pseudonymous assets
and CASH) and gives that day's feature table with the current portfolio weights. The 169 numbers in the table are
the observation of the DRL agents, rounded for the prompt. Prompts contain no calendar date, day index or ticker.
When an answer cannot be parsed, the call is repeated with a short correction message, up to three attempts. After
three invalid answers the day is a no-trade fallback.

The prompts are built by `stare_r2/llm.py`:

- `system_prompt` and `FEATURE_DOC` build the system message.
- `strategy_messages` and `decision_messages` build the strategy and decision messages.
- `state_table_text` builds the feature table.
- `correction_messages` builds the correction messages for retries.

Pseudonyms and the row order come from the seeds in the protocol manifest (`llm.pseudonym_seed`,
`llm.row_order_seed`). Model-specific settings are in the manifest (`llm.models`) and in each run's
`manifest.json`: temperature, maximum output tokens, reasoning effort and provider pin.

`python -m stare_r2.cli prompt-preview --data ohlcv_adjusted.csv --condition pseudonym --steps 0 100` prints
the decision prompt at the given steps from the price file, without calling a model. Its feature table matches the
runs. The committed-style line is fixed to `trend_following`, and the weight column comes from an equal-weight
placeholder portfolio. The prompts actually sent are those in `calls.jsonl`.
