# Multi-Agent Trajectory Generation

Convert single-agent SWE-bench trajectories into multi-agent (orchestrator + sub-agent) format using DeepSeek V3.1 via OpenRouter.

## Setup

```bash
pip install -r requirements.txt
echo "OPENROUTER_API_KEY=sk-or-v1-..." > .env
```

## Usage

**Single machine:**
```bash
python run.py --start 0 --end 2000 -o results.json
```

**Multiple machines (split the work):**
```bash
# Machine A
python run.py --start 0 --end 500 -o results_a.json

# Machine B
python run.py --start 500 --end 1000 -o results_b.json

# Machine C
python run.py --start 1000 --end 1500 -o results_c.json

# Machine D
python run.py --start 1500 --end 2000 -o results_d.json
```

**Merge results:**
```bash
python run.py --merge results_a.json results_b.json results_c.json results_d.json -o merged.json
```

## Options

| Flag | Default | Description |
|------|---------|-------------|
| `--start` | 0 | Start index in the resolved dataset |
| `--end` | 500 | End index in the resolved dataset |
| `-o`, `--output` | results.json | Output file path |
| `-c`, `--concurrency` | 20 | Number of concurrent API requests |

## Features

- **Checkpoint/resume**: Safe to interrupt — rerun the same command and it skips completed samples
- **Input filtering**: Automatically skips trajectories too long for DeepSeek's context window
- **Validation**: Checks output structure (system/user messages, sub-agent trajectories, etc.)
- **Retry with feedback**: On failure, tells the model what went wrong before retrying

## Notes

- Success rate is ~50% due to DeepSeek's 64k output token limit — long trajectories get truncated
- The dataset has ~5500 unique resolved trajectories, so there's plenty to work with
- Same OpenRouter API key can be used on multiple machines simultaneously
