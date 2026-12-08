# Static vs. Dynamic Trust Personas

Two LLM agents continue the opening of a real Wikipedia talk-page conversation from the
Conversations Gone Awry corpus (CGA-WIKI). We run two separate experiments on the same openings:

- **Static:** each agent's trust in the other stays fixed for the whole conversation.
- **Dynamic:** after every message, an LLM critic rates it for the agent receiving it, and that
  agent's trust moves up or down.

A blind judge reads the generated part of each finished conversation (not the real opening) and
marks it **1** (a personal attack happened) or **0**. Each experiment's marks are compared with the real outcome in the dataset.

## Pipeline

```text
CGA-WIKI ──► opening lines ──► opening replay ──┬──► Experiment 1: static  ──┐
    │                          (start trust)    └──► Experiment 2: dynamic ──┤
    │                                                                        ▼
    │                                                            blind judge: 1 or 0
    │                                                                        │
    └──► real outcome, held back ──────────────────────────────► compare ◄───┘ ──► metrics and summary
```

| Stage | Code | Settings |
|---|---|---|
| Dataset | `src/trustsim/data/` | `configs/data.yaml` |
| Persona A and B | `src/trustsim/personas/` | `configs/personas.yaml` |
| Experiments: opening replay, agents, critic, trust rule, turn loop | `src/trustsim/simulation/` | `configs/experiment.yaml`, `prompts/agent_reply_v1.txt`, `prompts/critic_v2.txt` |
| Blind judge (reads only the generated turns) | `src/trustsim/judge/` | `prompts/judge_v2.txt` |
| Comparison | `src/trustsim/evaluation/` | |
| Model access (OpenAI, Gemini, offline mock) | `src/trustsim/llm/` | `configs/experiment.yaml` (`llm`) |
| The whole run | `src/trustsim/pipeline.py`, `scripts/run_experiment.py` | |

**Same in both experiments:** openings, personas, starting trust (from the opening replay), models,
prompts, the limit of 10 generated turns, and the judge. **Different:** only whether trust moves
after the opening.

**Opening replay (once per conversation, shared by both experiments).** Both agents start at
0.75. The critic rates each real opening comment for the editor it was written to, and that
editor's trust moves by the rule below, so a heated opening starts the agents lower than a
friendly one. The result is saved in `openings.jsonl`; static keeps it fixed, dynamic keeps
updating it.

**Trust update.** After each rated message, only the receiver updates:

```text
step = α_up   · (rating − 0.5) · (1 − trust) / 0.25     when rating ≥ 0.5
step = α_down · (rating − 0.5) · trust / 0.75           when rating < 0.5
new trust = trust + step + λ · (0.75 − trust)
```

The rating is the critic's score for the message just received: 0 hostile, 0.5 ordinary
discussion (including helpful, polite replies), 0.8 to 1.0 repair after friction. Earlier turns
are context only. α is the persona's α_down below 0.5 and α_up above it. The step shrinks as
trust nears 0 or 1, so a steady tone settles trust at a matching level instead of pinning it at
an edge, and one message can always move it back. λ is the persona's forgiveness: it pulls
trust back toward 0.75.

**Mood.** Each turn, an agent's mood is looked up from its trust band (high, middle, low, very
low) and its persona. Personas never change during a conversation.

**Walking away.** An agent may leave; its leaving message ends the conversation. Because the
dataset's 1 means a personal attack, leaving alone is a 0. The judge reports separately whether
someone left calmly or frustrated.

## Repository layout

```text
configs/          data selection, personas A and B, experiment and model settings
prompts/          agent_reply_v1.txt, critic_v2.txt, judge_v2.txt (critic_v1.txt and judge_v1.txt for older runs)
scripts/          prepare_data.py (once), run_experiment.py (every run)
src/trustsim/
  data/           cga.py cuts CGA openings; loader.py filters and samples attack/civil pairs
  personas/       cast.py: personas A and B, mood by trust band, who plays whom
  simulation/     opening.py replay, conversation.py turn loop, agent.py replies, critic.py
                  ratings, trust.py rule
  judge/          judge.py: the blind 0/1 judge
  evaluation/     metrics.py match rates and McNemar test, report.py summary
  llm/            client.py OpenAI-compatible client, mock.py offline model, factory.py
  pipeline.py     replays openings, runs both experiments, judges, evaluates, resumes runs
  config.py       typed settings from configs/
  dialogue.py     Turn and Seed
  storage.py      JSON and JSONL files
tests/            offline tests and a small fixture dataset
data/             prepared data (gitignored); see data/README.md
outputs/          one folder per run (gitignored)
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt     # also installs src/trustsim in editable mode
python scripts/prepare_data.py      # once: downloads CGA-WIKI, writes data/processed/
```

## Running

Dry run with the offline mock model. It needs no API key and costs nothing:

```bash
python scripts/run_experiment.py --run-name dry-run --mock
```

Live run with OpenAI (models are set per role in `configs/experiment.yaml`, gpt-5.5 by default):

```bash
export OPENAI_API_KEY=...
python scripts/run_experiment.py --run-name pilot-20
```

Live run with Gemini, through its OpenAI-compatible endpoint:

```bash
export GEMINI_API_KEY=...
python scripts/run_experiment.py --run-name pilot-20-gemini --provider gemini --model <gemini model id>
```

Agents on another provider, with the critic and judge left where they are. For example, Grok
(xAI) writes the agents' messages while OpenAI rates and judges them:

```bash
set -a; source .env; set +a   # needs OPENAI_API_KEY and XAI_API_KEY
python scripts/run_experiment.py --run-name grok-6 --sample-size 6 --model gpt-6-luna \
    --agent-provider xai --agent-model grok-build-0.1
```

`--model` sets every role first; `--agent-provider` and `--agent-model` then change the agents
alone. `run.json` records each role's provider and model.

Options: `--sample-size N` (even, so attack/civil pairs stay whole), `--experiments static` or
`--experiments dynamic` to run one experiment at a time into the same run folder, `--workers N`
to simulate conversations in parallel, and `--verbose` to log every generated turn.

Running the same command again resumes the run: finished conversations are kept and failed ones
are retried. A run folder refuses to resume if the conversations, personas, models, prompts, or
turn limit have changed; use a new `--run-name` instead.

The default 20 conversations need at most 700 model calls: 400 agent replies, 260 critic ratings
(60 of them for the 3-comment openings), and 40 judge verdicts. The calls a run made are counted
in its `run.json`.

## Outputs

Each run writes to `outputs/<run-name>/`:

| File | Contents |
|---|---|
| `summary.md` | Static vs dynamic table, paired comparison, and anything left out |
| `metrics.json` | The same numbers in full |
| `results.csv` | One row per conversation: real outcome and each experiment's verdict |
| `openings.jsonl` | Each conversation's opening replay: the critic's rating of every real opening comment and the trust both experiments start from |
| `simulations.jsonl` | Every generated turn with the writer's mood, the critic's rating, and both agents' trust |
| `verdicts.jsonl` | The judge's verdict for every conversation and experiment |
| `run.json` | Settings, prompt hashes, git commit, status, and model calls and tokens |
| `run.log` | The run's log |

## Tests

```bash
python -m pytest
ruff check src tests scripts && ruff format --check src tests scripts
```

The tests run offline. They cover the trust rule, mood bands, the opening replay, the turn loop
of both experiments, the judge's blindness, retries and resuming, and the metrics.
