# STARE, protocol stare-r2-v6: code, prompts and run records

This folder documents the experiments reported in the STARE paper. They ran under protocol
`stare-r2-v6`: 40 deep reinforcement learning (DRL) trainings (A2C, PPO, DDPG and TD3, ten seeds each) and
40 large language model (LLM) runs (Gemini 3 Flash, GPT-5.4, Claude Sonnet 4.6 and Gemma 3 27B, ten runs each)
on 28 US large-cap stocks, with 2019–2020 as the test window.

The rest of the repository (`agents/`, `envs/`, `evaluation/`, `experiments/`, `tuning/`, `explainability/`)
is the code of the original submission. Those experiments did not use it.

| Item | Location | Identity |
|---|---|---|
| Implementation used by every run | [`../stare_r2/`](../stare_r2/) | git tree `64f064b6c4dbd73f22d33b4c3a6e13553071ca7f` |
| Protocol manifest | [`../configs/stare_r2/protocol_stare-r2-v6.json`](../configs/stare_r2/protocol_stare-r2-v6.json) | sha256 `2ce58572…8cd87` |
| Earlier protocol versions (v1–v5) | [`../configs/stare_r2/`](../configs/stare_r2/) | the `revisions` field of the v6 manifest lists each change |
| Verification tests of the implementation | [`../tests/stare_r2/`](../tests/stare_r2/) | |
| Run records of the definitive batch | [`records/`](records/) | [`SHA256SUMS`](SHA256SUMS); encrypted reasoning payloads removed ([`DISTRIBUTION.md`](DISTRIBUTION.md)) |
| Definitive analysis tables | [`records/analysis/`](records/analysis/) | stamped with the manifest hash, code tree and data hash |
| Analysis script used for those tables | [`analysis_scripts/`](analysis_scripts/) | sha256 prefixes `edc52a32cee6`, `654fd6e71349` |
| Scripts that launched the batch | [`launch_scripts/`](launch_scripts/) | |
| Prompt texts | [`prompts/`](prompts/) | |
| Reproduction of Table 1 | [`reproduce_table1.py`](reproduce_table1.py) | expected values: [`expected_table1.csv`](expected_table1.csv) |
| Trained DRL models (40) | release asset `stare-r2-v6-drl-models.tar` of the GitHub release `stare-r2-v6` (MIT license) | each model's SHA-256 is in the `meta.json` of its evaluations |
| Optional replays of the recorded runs | [`replay_llm_values.py`](replay_llm_values.py), [`replay_drl_values.py`](replay_drl_values.py) | need the price file (step 3) |

What is and is not distributed, and the terms of use of the records, are in [`DISTRIBUTION.md`](DISTRIBUTION.md).
The model outputs in the records must not be used to train, fine-tune or distill AI models.

Every run record stores the git tree of `stare_r2/` that produced it (`code_tree`) and the SHA-256 of the
market-data file (`data_sha256`). The `code_rev` field (`b2a06ee…`) names the commit of the development
repository where the protocol was frozen. That commit is not public. The tree hash identifies the same code:
`git rev-parse HEAD:stare_r2` in this repository prints `64f064b6…`.

## 1. Rebuild Table 1 from the recorded runs

No API call, model file or price file is needed. Use Python 3.11 or 3.12.

```bash
git clone https://github.com/alpha-synthesis/stare-arxiv.git && cd stare-arxiv
python3 -m venv .venv && . .venv/bin/activate
pip install -r stare-r2-v6/requirements.txt
python stare-r2-v6/reproduce_table1.py            # add --with-h3 to recompute family H3 as well
```

The version cited in the manuscript is the tag `stare-r2-v6` (`git checkout stare-r2-v6` after cloning).

The script runs six groups of checks and exits with status 0 only if all of them pass:

1. The 1,071 run records and copied scripts listed in `SHA256SUMS` match their hashes, and the manifest matches
   its recorded hash. `records/analysis/R2_provenance.csv` names this manifest, this code tree and the hashes of
   the two analysis scripts.
2. `stare_r2/` holds exactly the ten protocol modules, with git tree `64f064b6…`. The tree is computed from the
   file bytes, so a zip download is checked as well. `.gitattributes` turns off line-ending conversion for these
   folders, so a Windows checkout keeps the same bytes.
3. Each of the 81 series of Table 1 comes from a complete, non-mock run under `stare-r2-v6`, with that code tree
   and data hash. All are on the 2019–2020 test segment, with 5 basis points (bps) of cost and the liquidation rule
   off. Each DRL evaluation used the final model of a training of at least one million steps, and each LLM run
   used the model named by its directory.
4. The script recomputes the comparisons with the definitive analysis functions
   (`analysis_scripts/analyze_batch.py`, unchanged, and `stare_r2/analysis.py`). They use the Politis–White
   block length (37), 10,000 bootstrap replicates, the primary `stud_joint` convention named by the manifest,
   and Holm's adjustment over the eight agents.
5. The recomputed values match the recorded `records/analysis/R2_families.csv` and `R2_E7_descriptive.csv`
   to 1e-9.
6. Rounded to three decimals, they match the values printed in the manuscript (`expected_table1.csv`). These
   include the DRL-minus-LLM family difference reported in the text.

The run took 30 s to 1 min on a desktop CPU (up to 1 min more with `--with-h3`). It writes `table1.csv`, `table1.md` and `table1_tabular.tex` to
`outputs/stare-r2-v6/`. The output ends with:

```
                    row  sharpe_mean  sharpe_sd  delta_sharpe  ci95_lo  ci95_hi     p  p_holm
           Buy-and-hold        0.787
                    A2C        0.825      0.107         0.038   -0.068    0.144 0.483   1.000
                    PPO        0.861      0.103         0.074   -0.065    0.212 0.291   1.000
                   DDPG        0.591      0.199        -0.196   -0.825    0.432 0.457   1.000
                    TD3        0.743      0.102        -0.045   -0.213    0.123 0.581   1.000
         Gemini 3 Flash        0.537      0.117        -0.250   -0.851    0.350 0.341   1.000
                GPT-5.4        0.504      0.287        -0.283   -1.830    1.264 0.620   1.000
      Claude Sonnet 4.6        0.654      0.037        -0.133   -0.428    0.161 0.363   1.000
            Gemma 3 27B        0.747      0.170        -0.041   -0.247    0.166 0.719   1.000
DRL family - LLM family                                 0.145   -0.198    0.488 0.377

block = 37; outputs in .../outputs/stare-r2-v6
ALL CHECKS PASSED
```

`requirements.txt` pins the environment in which the definitive analysis ran: the compute server's virtual
environment, listed in `records/drl/pip_freeze.txt`. The bootstrap uses NumPy's `default_rng` with fixed seeds.
The same values were also obtained with scipy 1.13.1, which enters only a sensitivity column.

## 2. What the records contain

```
records/
  analysis/            R2_*.csv / R2_*.md: definitive tables (H1-H3, E1-E7, LLM run health, DRL trainings, provenance)
  baselines/<segment>/cost<c>bps_tau-<rule>/<policy>/{values.csv, meta.json}
  drl/train_rule-off/<algo>/seed_<k>/
      train_log.jsonl, train_meta.json                 training calls (steps, device, hyperparameters, code tree)
      eval_<segment>_tau-<rule>_cost<c>/{values.csv, meta.json}   nine evaluations of the final model
  drl/pip_freeze.txt, drl/device.txt                   environment of the DRL batch
  llm/pseudonym/<model>/run_<k>/
      manifest.json      run configuration (model, sampling settings, provider pin, list price, seeds), sessions, status
      calls.jsonl        every API call: messages sent, text returned, readable reasoning summaries, finish
                         reason, served model and provider, token usage and cost, timestamps (encrypted
                         reasoning payloads removed; see DISTRIBUTION.md)
      decisions.jsonl    one line per trading day: parsed and executed target weights, fallback flag,
                         traded notional, cost, value at the close
      values.csv         portfolio value at the 505 closes of 2019-2020
  market_data/MANIFEST.json   download date, yfinance version and SHA-256 of the price files (prices not included)
```

`values.csv` holds the portfolio value at each close and is the only input of the Sharpe comparisons.
In evaluation directories, `rule` is `off` or a turbulence threshold (`train_p95`, `train_p99`, `train_p99.6`,
`train_p99.9`, `legacy_200`), and `c` is the cost in basis points (5, 10 or 20). The thresholds are listed in the
manifest under `liquidation_rule_diagnostic`.

## 3. Optional: replay the recorded runs

### LLM allocations

`replay_llm_values.py` re-executes the recorded allocations of the 40 LLM runs, and the buy-and-hold reference,
with the frozen engine. It then compares the portfolio values and traded notional with the records. It makes no
API call, but it needs the adjusted daily bars of the 28 stocks, which are not distributed here (see
[`DISTRIBUTION.md`](DISTRIBUTION.md)). The runs used a file downloaded from Yahoo Finance on 2026-11-05 with
yfinance 1.3.0. Its SHA-256 is `6b00d0d2…bfd667` (`records/market_data/MANIFEST.json`).

```bash
pip install yfinance==1.3.0 scikit-learn==1.8.0
python -c "from stare_r2.data import download, UNIVERSE_28; download(UNIVERSE_28, '2007-01-01', '2021-01-01', 'outputs/stare-r2-v6/yahoo')"
python stare-r2-v6/replay_llm_values.py --prices outputs/stare-r2-v6/yahoo/ohlcv_adjusted.csv
```

Adjusted price levels depend on the download date, so a later download has a different SHA-256. Holdings are
fractional and costs proportional, so rescaling a ticker's whole history by a constant leaves the replayed values
unchanged. On a synthetic rescaling of the recorded file, they matched to 1.3e-10. With the recorded file, the
replay matches the records to 2.2e-16. The script requires agreement to 1e-9 with the recorded file, and to 1e-6
with any other file, printing the differences in both cases. A replay from an actual later download has not been
tested.

### DRL evaluations

`replay_drl_values.py` loads each of the 40 trained models and re-runs its recorded evaluations with the frozen
code. It then compares the portfolio values and the Sharpe ratio with the records. The models are attached to the
GitHub release `stare-r2-v6`. The script checks each model file against the SHA-256 recorded in the `meta.json`
of its evaluations before loading it. This matters because a Stable-Baselines3 model file contains pickled
objects. The replay needs the run environment (PyTorch, Stable-Baselines3 and Gymnasium), and Python 3.12 is
recommended because the models were saved with Python 3.12.3. The CPU build of PyTorch is enough. The price file
is the one downloaded in the previous subsection.

```bash
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
pip install stable-baselines3==2.8.0 gymnasium==1.2.3 scikit-learn==1.8.0
mkdir -p outputs/stare-r2-v6/models
curl -L -o outputs/stare-r2-v6/stare-r2-v6-drl-models.tar https://github.com/alpha-synthesis/stare-arxiv/releases/download/stare-r2-v6/stare-r2-v6-drl-models.tar
tar -xf outputs/stare-r2-v6/stare-r2-v6-drl-models.tar -C outputs/stare-r2-v6/models
python stare-r2-v6/replay_drl_values.py --models outputs/stare-r2-v6/models --prices outputs/stare-r2-v6/yahoo/ohlcv_adjusted.csv
```

By default the script replays the 40 evaluations used in Table 1, in about 10–20 s. With `--all`, it replays all
360 recorded evaluations in a few minutes: nine per model, covering the liquidation-rule thresholds, the cost
levels and the validation segment. The recorded evaluations ran on the CPU of the compute server. On another CPU,
PyTorch's float32 matrix products can differ in the last bits, and these differences propagate through the episode, so agreement is not
bit-exact.

Before release, the replay ran on a workstation with the same software versions. All 360 evaluations matched to
1.1e-6 in the portfolio values (relative) and to 1.7e-6 in the annualized Sharpe ratio (absolute). The results
were the same with the recorded price file and with a synthetic per-ticker rescaling of it, and with both the
CUDA and the CPU builds of PyTorch 2.11.0. The script requires agreement to 1e-5 on both quantities. Table 1
reports three decimals. A replay from an actual later download, or on another CPU architecture, has not been
tested.

## 4. Running the experiments again

Table 1 does not require re-running anything. The launch scripts in `launch_scripts/` contain the commands of the
definitive batch as run, with their comments removed. Their default paths point to the compute server and can be
overridden through environment variables. On the compute server, `llm_report.py` sat next to the launch scripts;
here it is in `analysis_scripts/`, so `run_llm.sh status` and `run_llm.sh pilot-report` need it copied next to
`run_llm.sh`. File, folder and test names keep the labels under which they were written: `r2` denotes the revision
of the study, and `baselines_v4.sh`, written under protocol v4, runs the baselines with the code checkout that `CODE`
points to. The commands are:

```bash
python -m stare_r2.cli baselines  --data ohlcv_adjusted.csv --out OUT --cost-bps 5
python -m stare_r2.cli drl-train  --data ohlcv_adjusted.csv --out OUT --algo td3 --seed 0 --timesteps 1000000 --checkpoint-every 100000 --device cuda
python -m stare_r2.cli drl-eval   --data ohlcv_adjusted.csv --model OUT/model_final.zip --algo td3 --out OUT/eval_test_tau-off_cost5 --seg 2019-01-02 2020-12-31 --tau off --cost-bps 5
python -m stare_r2.cli llm-run    --data ohlcv_adjusted.csv --out OUT --model openai/gpt-5.4 --condition pseudonym --run-index 0 --budget-ledger LEDGER.jsonl --budget-cap-usd CAP
python -m stare_r2.cli prompt-preview --data ohlcv_adjusted.csv --condition pseudonym --steps 0 100
```

`prompt-preview` prints the decision prompt at the given steps without calling a model. Its feature table matches
the runs. The committed-style line is fixed to `trend_following`, and the weight column comes from an
equal-weight placeholder portfolio.

- **Environment.** The batch used Python 3.12.3 (recorded in every `meta.json`), stable-baselines3 2.8.0 and
  torch 2.11.0+cu130 (`records/drl/pip_freeze.txt`).
- **Compute.** A2C and PPO trained on CPU. DDPG and TD3 trained on an NVIDIA A100. Median training time per seed
  was 0.15 h (A2C), 0.20 h (PPO), 9.06 h (DDPG) and 5.83 h (TD3).
- **Clean code only.** The command-line interface (CLI) writes outputs only from a git checkout in which
  `stare_r2/` has no uncommitted changes. `--allow-dirty` is for technical runs, and paid LLM runs never accept it.
  Each model's sampling settings and provider pin are read from the protocol, not from command-line defaults.
- **LLM access.** LLM runs call OpenRouter. The key is read only from the `OPENROUTER_API_KEY` environment variable.
  The client pins the provider, checks the served model and price tier, and reserves the maximum cost of every call
  against a spending ledger before sending it.
- **Paid runs.** New LLM runs incur API charges.
- **LLM non-determinism.** A repeated call can return a different allocation, so new LLM runs are a replication,
  not a reproduction. The recorded calls are the reference for the reported results.

`../tests/stare_r2/` contains the verification suite of the implementation. It needs the packages of the run
environment (`records/drl/pip_freeze.txt`): pytest, requests, scikit-learn, gymnasium, stable-baselines3 and torch,
plus arch for two inference tests. Tests that need market data are skipped unless the price file is at
`outputs/stare-r2-v6/yahoo/ohlcv_adjusted.csv` (step 3) or `STARE_R2_DATA` points to it. Run
`pytest tests/stare_r2 -m "not slow"` from the repository root.

Before release, the suite ran in a new environment with these packages. Without the price file, 18 tests passed
and 49 were skipped. With the recorded price file, all 67 passed. The three slow tests, which run short DRL
trainings, were not run.

## 5. Prompts

[`prompts/`](prompts/) contains the system prompt, the strategy prompt and the step-0 decision prompts, as sent.
The text of every completed call is in `records/llm/pseudonym/<model>/run_<k>/calls.jsonl` (`messages`). The 38
attempts that ended in a transport error record only a hash of their messages (`messages_sha`).
