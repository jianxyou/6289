"""
Multi-agent trajectory generation using DeepSeek V3.1 via OpenRouter.

Usage:
    # Machine A: process samples 0-500
    python run.py --start 0 --end 500 --output results_a.json

    # Machine B: process samples 500-1000
    python run.py --start 500 --end 1000 --output results_b.json

    # Merge results afterwards
    python run.py --merge results_a.json results_b.json -o merged.json

Features:
    - Checkpoint/resume: interrupted runs auto-skip completed samples
    - Input length filtering: skips trajectories too long for DeepSeek context
    - Structured validation: ensures output has system/user messages, sub-agent trajectories, etc.
    - Retry with feedback: tells the model what went wrong on retry

Requirements:
    pip install openai datasets python-dotenv

Environment:
    OPENROUTER_API_KEY=sk-or-v1-...   (in .env or exported)
"""

import argparse
import asyncio
import json
import os
import re
import sys
import time

from datasets import load_dataset
from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()

# ── Config ───────────────────────────────────────────────────────────────────

MODEL = "deepseek/deepseek-chat-v3.1"
MAX_OUTPUT_TOKENS = 64000
MAX_RETRIES = 2
SLEEP_ON_RETRY = 10
SLEEP_ON_ERROR = 30
MAX_INPUT_CHARS = 300000  # ~75k tokens — skip longer trajectories


# ── System Prompt ────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """
You are converting a single-agent trajectory into a multi-agent trajectory.

The goal is to produce training data for SFT. Both the main agent (orchestrator) AND the sub-agents (workers) need detailed, step-by-step trajectories so a model can learn how each role behaves.

## CRITICAL RULES (HARD CONSTRAINTS — violations cause immediate rejection)

1. **PRESERVE ORIGINAL MESSAGES**: The FIRST message MUST be the original system prompt (role: "system"). The SECOND message MUST be the original user task (role: "user"). Copy them VERBATIM from the input. DO NOT SKIP THEM. This is the #1 most common failure — your output WILL be rejected if it starts with an assistant message.
2. The converted trajectory must solve the SAME problem and produce the SAME final fix/patch.
3. You must COPY tool calls and tool outputs VERBATIM from the original trajectory. NEVER fabricate, summarize, or rephrase any command, command output, file content, or error message.
4. You can only spawn ONE sub-agent at a time. Each assistant message contains AT MOST one spawn tool_call.
5. Steps that depend on previous results MUST remain sequential.
6. Output ONLY a valid JSON array. No markdown, no explanation, no code blocks. Start with [ and end with ].
7. **MAIN AGENT REASONING**: Each main-agent assistant message MUST contain 2+ sentences of substantive reasoning — what was learned, what the plan is, and why. One-liner messages like "Let me fix the bug" are NOT acceptable.

## OUTPUT FORMAT

The output is a JSON array of messages. There are two levels:

### Message 1 — System prompt (MANDATORY, copy verbatim)

{
  "role": "system",
  "content": "<<EXACT system prompt from the original trajectory>>",
  "agent": "main",
  "message_type": "system_prompt"
}

### Message 2 — User task (MANDATORY, copy verbatim)

{
  "role": "user",
  "content": <<EXACT user content from the original trajectory — preserve type (string or array)>>,
  "agent": "main",
  "message_type": "observation"
}

### Main agent messages (orchestrator) — Messages 3, 5, 7, ...

The main agent decides WHAT to do and delegates to sub-agents. Each message must include:
- Substantive reasoning (what was found, what the plan is, why this approach)
- A single spawn tool_call

{
  "role": "assistant",
  "content": "I'll analyze the issue. The error suggests that `retry_state` is referenced before assignment in the tornadoweb module. This likely means the variable initialization is placed after the loop that uses it. Let me start by exploring the codebase to locate the exact file and understand the code structure.",
  "agent": "main",
  "tool_calls": [{
    "function": {
      "name": "spawn",
      "arguments": {
        "instruction": "Explore the repository structure, find the TornadoRetrying class, and read the relevant source files to understand the bug.",
        "context_bundle": "{\\"issue_text\\": \\"...\\", \\"file_paths\\": [...], \\"code_snippets\\": [...]}",
        "can_spawn": false
      }
    }
  }]
}

### Sub-agent result (MUST include full trajectory) — Messages 4, 6, 8, ...

The sub-agent result MUST contain "sub_agent_trajectory" — the complete list of step-by-step actions the sub-agent took, copied verbatim from the original trajectory.

{
  "role": "tool",
  "content": {
    "sub_agent_trajectory": [
      {
        "role": "assistant",
        "content": "Let me find the relevant Python files in the repository.",
        "thought": "I need to explore the repo structure first.",
        "action": "find /testbed -type f -name \\"*.py\\" | grep -v __pycache__ | sort",
        "agent": "sub-agent",
        "tool_calls": [{
          "function": {
            "name": "bash",
            "arguments": {"command": "find /testbed -type f -name \\"*.py\\" | grep -v __pycache__ | sort"}
          }
        }],
        "message_type": "action"
      },
      {
        "role": "tool",
        "content": "/testbed/tenacity/__init__.py\\n/testbed/tenacity/tornadoweb.py\\n...",
        "agent": "sub-agent",
        "message_type": "observation"
      }
    ],
    "summary": "Found that the bug is in tornadoweb.py line 49: retry_state is referenced before assignment."
  },
  "message_type": "observation"
}

### IMPORTANT details about sub_agent_trajectory:

- Each assistant/tool message pair in sub_agent_trajectory corresponds to actual steps from the original trajectory
- The tool_calls, action fields, and tool content MUST be copied verbatim from the original
- The sub-agent's "thought" and "content" fields should reflect natural reasoning for that subtask
- Add "agent": "sub-agent" to each message in the sub_agent_trajectory
- The "summary" field is a brief conclusion of what the sub-agent accomplished (2-4 sentences, be specific about findings)

## CONVERSION STRATEGY

Group logically related original steps into a single sub-agent. Each sub-agent handles one complete phase:

Phase 1 - Exploration: find files, read source code, understand the codebase
Phase 2 - Reproduction: create and run a script to reproduce the bug
Phase 3 - Fix: apply the code change
Phase 4 - Verification: re-run reproduction script and tests

The original trajectory's tool calls for each phase go into that sub-agent's sub_agent_trajectory.

## COMPLETE EXAMPLE

Here is a correct conversion showing the expected structure (tool outputs truncated for brevity):

```json
[
  {
    "role": "system",
    "content": "You are a helpful assistant that can interact with a computer to solve tasks.",
    "agent": "main",
    "message_type": "system_prompt"
  },
  {
    "role": "user",
    "content": [{"type": "text", "text": "<uploaded_files>\\n/testbed\\n</uploaded_files>\\nI've uploaded a python code repository...\\n\\n<pr_description>\\nOctetString.fromBinaryString() method broken...\\n</pr_description>"}],
    "agent": "main",
    "message_type": "observation"
  },
  {
    "role": "assistant",
    "content": "I'll analyze this issue with the `OctetString.fromBinaryString()` method. The error description suggests variables are being used before they're defined, which points to a code ordering problem in the method. Let me start by exploring the codebase to understand the bug.",
    "agent": "main",
    "tool_calls": [{
      "function": {
        "name": "spawn",
        "arguments": {
          "instruction": "Explore the repository structure, find the OctetString class and its fromBinaryString method, and read the relevant source code to understand the bug.",
          "context_bundle": "{\\"issue_text\\": \\"OctetString.fromBinaryString() method is broken. When creating an OctetString from a binary string like '1010111', it raises UnboundLocalError because variables (r, byte, bitNo) are referenced before assignment. The code in the fromBinaryString method appears to have its statements in the wrong order.\\", \\"file_paths\\": [\\"/testbed/pyasn1/type/univ.py\\", \\"/testbed/pyasn1/type/base.py\\"], \\"code_snippets\\": [\\"from pyasn1.type import univ\\\\ntry:\\\\n    o = univ.OctetString(binValue='1010111')\\\\nexcept UnboundLocalError as e:\\\\n    print(e)  # local variable 'bitNo' referenced before assignment\\"]}",
          "can_spawn": false
        }
      }
    }]
  },
  {
    "role": "tool",
    "content": {
      "sub_agent_trajectory": [
        {
          "role": "assistant",
          "content": "Let me find the relevant Python files in the repository.",
          "thought": "I need to explore the repo structure first.",
          "action": "find /testbed -type f -name \\"*.py\\" | grep -v __pycache__ | sort",
          "agent": "sub-agent",
          "tool_calls": [{"function": {"name": "bash", "arguments": {"command": "find /testbed -type f -name \\"*.py\\" | grep -v __pycache__ | sort"}}}],
          "message_type": "action"
        },
        {
          "role": "tool",
          "content": "OBSERVATION:\\n/testbed/pyasn1/__init__.py\\n/testbed/pyasn1/type/univ.py\\n...",
          "agent": "sub-agent",
          "message_type": "observation"
        },
        {
          "role": "assistant",
          "content": "Now let me find the OctetString class in univ.py.",
          "thought": "The OctetString class and fromBinaryString method should be in univ.py.",
          "action": "grep -n \\"class OctetString\\" /testbed/pyasn1/type/univ.py",
          "agent": "sub-agent",
          "tool_calls": [{"function": {"name": "bash", "arguments": {"command": "grep -n \\"class OctetString\\" /testbed/pyasn1/type/univ.py"}}}],
          "message_type": "action"
        },
        {
          "role": "tool",
          "content": "OBSERVATION:\\n693:class OctetString(base.SimpleAsn1Type):",
          "agent": "sub-agent",
          "message_type": "observation"
        }
      ],
      "summary": "Found the bug in /testbed/pyasn1/type/univ.py lines 880-908. The OctetString.fromBinaryString() method has its code scrambled - variable initializations (r=[], byte=0, bitNo=8) are placed after the loop that uses them, causing UnboundLocalError."
    },
    "message_type": "observation"
  },
  {
    "role": "assistant",
    "content": "I can clearly see the bug. The `fromBinaryString` method has its code completely scrambled - variable initializations (`r=[]`, `byte=0`, `bitNo=8`), the docstring, and the return statement are all placed after the for loop that uses them. This is a code ordering issue. Let me reproduce the error first to confirm, then fix it.",
    "agent": "main",
    "tool_calls": [{
      "function": {
        "name": "spawn",
        "arguments": {
          "instruction": "Create a reproduction script at /testbed/reproduce_error.py that tests OctetString.fromBinaryString(), then run it to confirm the error.",
          "context_bundle": "{\\"issue_text\\": \\"fromBinaryString has scrambled code ordering - variable initializations placed after the loop\\", \\"file_paths\\": [\\"/testbed/pyasn1/type/univ.py\\"], \\"code_snippets\\": [\\"def fromBinaryString(self, value):\\\\n    for b in value:  # ERROR: r, byte, bitNo used here but defined below\\\\n        ...\\\\n    r = []  # should be before the loop\\\\n    byte = 0\\\\n    bitNo = 8\\"], \\"state_summary\\": \\"Bug located in univ.py:880-908 fromBinaryString method. The docstring, variable inits (r=[], byte=0, bitNo=8), and return statement are placed after the for loop that uses them.\\"}",
          "can_spawn": false
        }
      }
    }]
  },
  {
    "role": "tool",
    "content": {
      "sub_agent_trajectory": [
        {
          "role": "assistant",
          "content": "I'll create a reproduction script to confirm the error.",
          "thought": "Need to write a script that calls fromBinaryString and triggers the UnboundLocalError.",
          "action": "create /testbed/reproduce_error.py",
          "agent": "sub-agent",
          "tool_calls": [{"function": {"name": "str_replace_editor", "arguments": {"command": "create", "path": "/testbed/reproduce_error.py", "file_text": "from pyasn1.type import univ\\ntry:\\n    o = univ.OctetString(binValue='1010111')\\n    print('SUCCESS:', o)\\nexcept Exception as e:\\n    print('ERROR:', type(e).__name__, e)\\n"}}}],
          "message_type": "action"
        },
        {
          "role": "tool",
          "content": "File created successfully at: /testbed/reproduce_error.py",
          "agent": "sub-agent",
          "message_type": "observation"
        },
        {
          "role": "assistant",
          "content": "Now let me run the script.",
          "thought": "Running the script should trigger the UnboundLocalError.",
          "action": "cd /testbed && python reproduce_error.py",
          "agent": "sub-agent",
          "tool_calls": [{"function": {"name": "bash", "arguments": {"command": "cd /testbed && python reproduce_error.py"}}}],
          "message_type": "action"
        },
        {
          "role": "tool",
          "content": "ERROR: UnboundLocalError local variable 'bitNo' referenced before assignment",
          "agent": "sub-agent",
          "message_type": "observation"
        }
      ],
      "summary": "Successfully reproduced the error. The script confirms the UnboundLocalError at line 882 of univ.py where bitNo is referenced before assignment in the fromBinaryString method."
    },
    "message_type": "observation"
  }
]
```

Note: The example above shows Phase 1 (Exploration) and Phase 2 (Reproduction). Phase 3 (Fix) and Phase 4 (Verification) follow the exact same assistant→tool pattern with spawn calls and sub_agent_trajectories containing verbatim tool_calls from the original.

## SELF-CHECK BEFORE OUTPUT

Before outputting, verify:
- [ ] First message is role: "system" with original system prompt
- [ ] Second message is role: "user" with original user task
- [ ] Every main-agent assistant message has 2+ sentences of reasoning
- [ ] Every sub-agent result has sub_agent_trajectory with actual tool_calls
- [ ] All commands and outputs are copied verbatim from the original
- [ ] Output is a valid JSON array starting with [ and ending with ]

## context_bundle format

context_bundle is a JSON string that gives the sub-agent all the context it needs. Be DETAILED — a good context_bundle is 300-800 characters. Include:
- issue_text (string, required): Full description of the issue — not just the title, include symptoms, expected vs actual behavior
- file_paths (array of strings, required): All relevant file paths discovered so far
- code_snippets (array of strings, required): Key code excerpts that are relevant to the sub-agent's task (actual code, not just line references)
- stack_trace (string, optional): Stack trace if available
- test_output (string, optional): Test output if available
- failing_tests (array of strings, optional): Failing test names
- state_summary (string, optional): For phases 2+, summarize what previous sub-agents found — this accumulates knowledge across phases

Output ONLY a valid JSON array. Do NOT wrap in markdown code blocks.
"""


# ── Utility functions ────────────────────────────────────────────────────────

def extract_json_array(text: str) -> str:
    """Extract JSON array from LLM output, stripping markdown fences."""
    text = text.strip()
    text = re.sub(r'^```(?:json)?\s*\n?', '', text)
    text = re.sub(r'\n?```\s*$', '', text)
    text = text.strip()
    start = text.find('[')
    end = text.rfind(']')
    if start != -1 and end != -1 and end > start:
        text = text[start:end + 1]
    return text


def has_parallel_spawns(parsed: list[dict]) -> bool:
    """Check if any assistant message has multiple spawn calls (not allowed)."""
    for msg in parsed:
        if msg.get('role') == 'assistant':
            calls = msg.get('tool_calls', [])
            spawn_count = sum(
                1 for c in calls
                if c.get('function', {}).get('name') == 'spawn'
            )
            if spawn_count > 1:
                return True
    return False


def validate_sub_agent_trajectories(parsed: list[dict]) -> tuple[bool, str]:
    """Validate that each sub-agent result has detailed sub_agent_trajectory."""
    for msg in parsed:
        if msg.get('role') != 'tool':
            continue
        content = msg.get('content')
        if not isinstance(content, dict):
            continue
        traj = content.get('sub_agent_trajectory')
        if traj is None:
            return False, "sub-agent result missing 'sub_agent_trajectory'"
        if not isinstance(traj, list) or len(traj) == 0:
            return False, "sub_agent_trajectory is empty or not a list"
        has_tool_calls = any(
            step.get('tool_calls') for step in traj
            if step.get('role') == 'assistant'
        )
        if not has_tool_calls:
            return False, "sub_agent_trajectory has no tool_calls (too abstract)"
    return True, ""


def validate_structure(parsed: list[dict]) -> tuple[bool, str]:
    """Validate enhanced structural requirements."""
    if len(parsed) < 3:
        return False, "too few messages (need at least system + user + assistant)"
    if parsed[0].get('role') != 'system':
        return False, f"first message must be role=system, got role={parsed[0].get('role')}"
    if parsed[1].get('role') != 'user':
        return False, f"second message must be role=user, got role={parsed[1].get('role')}"
    for i, msg in enumerate(parsed):
        if msg.get('role') == 'assistant' and msg.get('agent') == 'main':
            content = str(msg.get('content', ''))
            if len(content) < 60:
                return False, f"msg[{i}] main-agent content too short ({len(content)} chars, need 60+)"
    return True, ""


def check_input_length(messages: list[dict]) -> bool:
    """Check if input trajectory fits within DeepSeek context limits."""
    return len(json.dumps(messages)) <= MAX_INPUT_CHARS


def load_progress(output_file: str) -> tuple[list[dict], set[str]]:
    """Load existing progress for checkpoint/resume."""
    if os.path.exists(output_file):
        with open(output_file, "r") as f:
            results = json.load(f)
        done_ids = {r.get('traj_id', r.get('instance_id')) for r in results}
        print(f"Resuming: {len(results)} already done, skipping those")
        return results, done_ids
    return [], set()


def save_progress(results: list[dict], output_file: str):
    """Save results to file."""
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


# ── Core conversion logic ────────────────────────────────────────────────────

async def convert_one(
    client: AsyncOpenAI,
    row: dict,
    semaphore: asyncio.Semaphore,
    idx: int,
    total: int,
) -> tuple[dict, str | None]:
    """Convert a single trajectory with retry + feedback."""
    async with semaphore:
        iid = row['instance_id']
        print(f"[start {idx}/{total}] {iid}", flush=True)

        raw_msgs = row['messages'] if isinstance(row['messages'], list) else json.loads(row['messages'])
        if not check_input_length(raw_msgs):
            input_len = len(json.dumps(raw_msgs))
            print(f"[SKIP {idx}] {iid} input too long ({input_len:,} chars > {MAX_INPUT_CHARS:,})", flush=True)
            return row, None

        base_messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Convert this trajectory:\n{json.dumps(raw_msgs)}"},
        ]

        last_error_hint = ""

        for attempt in range(1, MAX_RETRIES + 1):
            try:
                messages = list(base_messages)
                if last_error_hint:
                    messages[-1] = {
                        "role": "user",
                        "content": (
                            f"Convert this trajectory:\n{json.dumps(raw_msgs)}\n\n"
                            f"IMPORTANT: Your previous attempt failed because: {last_error_hint}\n"
                            f"Please fix this issue in your output."
                        )
                    }

                stream = await client.chat.completions.create(
                    model=MODEL,
                    max_tokens=MAX_OUTPUT_TOKENS,
                    messages=messages,
                    stream=True,
                )

                chunks = []
                async for chunk in stream:
                    if chunk.choices and chunk.choices[0].delta.content:
                        chunks.append(chunk.choices[0].delta.content)
                result_text = "".join(chunks)

                if not result_text:
                    print(f"[retry {idx} {attempt}/{MAX_RETRIES}] empty response", flush=True)
                    last_error_hint = "empty response"
                    await asyncio.sleep(SLEEP_ON_RETRY)
                    continue

                result_text = extract_json_array(result_text)
                try:
                    parsed = json.loads(result_text)
                except json.JSONDecodeError:
                    print(f"[retry {idx} {attempt}/{MAX_RETRIES}] invalid JSON", flush=True)
                    last_error_hint = "output was not valid JSON"
                    await asyncio.sleep(SLEEP_ON_RETRY)
                    continue

                if has_parallel_spawns(parsed):
                    print(f"[retry {idx} {attempt}/{MAX_RETRIES}] parallel spawns", flush=True)
                    last_error_hint = "multiple spawn calls in a single assistant message"
                    await asyncio.sleep(SLEEP_ON_RETRY)
                    continue

                valid, reason = validate_structure(parsed)
                if not valid:
                    print(f"[retry {idx} {attempt}/{MAX_RETRIES}] structure: {reason}", flush=True)
                    last_error_hint = f"{reason}. FIRST message MUST be role=system, SECOND must be role=user."
                    await asyncio.sleep(SLEEP_ON_RETRY)
                    continue

                valid, reason = validate_sub_agent_trajectories(parsed)
                if not valid:
                    print(f"[retry {idx} {attempt}/{MAX_RETRIES}] sub-agent: {reason}", flush=True)
                    last_error_hint = f"{reason}. Each sub-agent result must have sub_agent_trajectory with tool_calls."
                    await asyncio.sleep(SLEEP_ON_RETRY)
                    continue

                print(f"[done {idx}/{total}] {iid}", flush=True)
                return row, result_text

            except Exception as e:
                print(f"[error {idx} {attempt}/{MAX_RETRIES}] {e}", flush=True)
                last_error_hint = str(e)
                await asyncio.sleep(SLEEP_ON_ERROR)

        print(f"[SKIP {idx}] {iid} after {MAX_RETRIES} retries", flush=True)
        return row, None


# ── Merge command ─────────────────────────────────────────────────────────────

def merge_results(files: list[str], output: str):
    """Merge multiple result files, deduplicating by instance_id."""
    merged = {}
    for f in files:
        with open(f) as fh:
            data = json.load(fh)
        for r in data:
            merged[r.get('traj_id', r.get('instance_id'))] = r  # last wins on duplicates
    results = list(merged.values())
    with open(output, "w") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)
    print(f"Merged {len(results)} unique results from {len(files)} files -> {output}")


# ── Main ──────────────────────────────────────────────────────────────────────

async def main_async(args):
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("Set OPENROUTER_API_KEY in .env or environment")

    client = AsyncOpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)

    print("Loading dataset (SWE-bench/SWE-smith-trajectories)...")
    ds = load_dataset("SWE-bench/SWE-smith-trajectories")
    resolved = [row for row in ds['tool'] if row['resolved'] is True]
    print(f"Total resolved: {len(resolved)}")

    # Each traj_id is unique, no dedup needed
    print(f"Unique trajectories: {len(resolved)}")

    sample = resolved[args.start:args.end]
    total = len(sample)
    print(f"Processing: resolved[{args.start}:{args.end}] ({total} samples)")
    print(f"Model: {MODEL}, Concurrency: {args.concurrency}, Max retries: {MAX_RETRIES}")
    print(f"Output: {args.output}")

    results, done_ids = load_progress(args.output)
    todo = [row for row in sample if row['traj_id'] not in done_ids]
    print(f"To do: {len(todo)} (skipping {len(sample) - len(todo)} already done)")

    if not todo:
        print("All done!")
        return

    semaphore = asyncio.Semaphore(args.concurrency)
    save_lock = asyncio.Lock()

    async def run_and_save(row, idx):
        row, result_text = await convert_one(client, row, semaphore, idx, len(todo))
        if result_text is None:
            return
        async with save_lock:
            results.append({
                "traj_id": row['traj_id'],
                "instance_id": row['instance_id'],
                "original_messages": row['messages'],
                "multi_agent_trajectory": result_text,
                "resolved": row['resolved'],
                "patch": row['patch'],
            })
            save_progress(results, args.output)
            print(f"[saved] total={len(results)}", flush=True)

    t0 = time.time()
    await asyncio.gather(*[run_and_save(row, i + 1) for i, row in enumerate(todo)])
    elapsed = time.time() - t0
    print(f"\nDone! {elapsed:.0f}s elapsed, {len(results)} saved to {args.output}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate multi-agent trajectories from SWE-smith using DeepSeek V3.1",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py --start 0 --end 100                    # first 100 samples
  python run.py --start 100 --end 200 -o batch2.json   # next 100 on another machine
  python run.py --merge batch1.json batch2.json -o all.json  # merge results
        """,
    )
    sub = parser.add_subparsers(dest="command")

    # Default: generate
    parser.add_argument("--start", type=int, default=0, help="Start index (default: 0)")
    parser.add_argument("--end", type=int, default=500, help="End index (default: 500)")
    parser.add_argument("--output", "-o", type=str, default="results.json", help="Output file")
    parser.add_argument("--concurrency", "-c", type=int, default=20, help="Concurrent requests (default: 20)")

    # Merge subcommand
    merge_parser = sub.add_parser("--merge", help="Merge multiple result files")
    merge_parser.add_argument("files", nargs="+", help="Result files to merge")
    merge_parser.add_argument("--output", "-o", default="merged.json", help="Output file")

    args = parser.parse_args()

    if args.command == "--merge":
        merge_results(args.files, args.output)
    else:
        asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
