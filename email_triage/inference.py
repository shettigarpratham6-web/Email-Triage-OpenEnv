"""
inference.py — Email Triage RL Agent (OpenEnv Hackathon Submission)

Environment : email-triage
Task        : Classify incoming emails into one of five categories:
              urgent | spam | work | personal | newsletter
Agent       : LLM-based via OpenAI-compatible client
"""

import os
import sys

from openai import OpenAI

# ── Bring the local env onto the path when running from repo root ─────────────
sys.path.insert(0, os.path.dirname(__file__))
from email_env import EmailTriageEnv

# ── Environment Variables (required by submission spec) ───────────────────────

API_BASE_URL: str = os.getenv("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME: str = os.getenv("MODEL_NAME", "gpt-4.1-mini")
HF_TOKEN: str | None = os.getenv("HF_TOKEN")

if HF_TOKEN is None:
    raise ValueError("HF_TOKEN environment variable is required")

# ── OpenAI Client ─────────────────────────────────────────────────────────────

client = OpenAI(
    base_url=API_BASE_URL,
    api_key=HF_TOKEN,
)

# ── Prompt ────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an intelligent email triage assistant.
Your job is to classify an email into exactly ONE of the following categories:

  urgent     - Requires immediate attention (outages, security incidents, critical bugs)
  spam       - Unsolicited / junk / phishing / scam emails
  work       - Professional emails related to projects, meetings, or colleagues
  personal   - Emails from friends or family about personal matters
  newsletter - Subscribed newsletters, digests, or promotional updates

Rules:
- Reply with ONLY the single category label in lowercase.
- No explanation, no punctuation, no extra words.
- Valid responses: urgent | spam | work | personal | newsletter"""


def build_user_message(obs: dict) -> str:
    return (
        f"From: {obs['sender']}\n"
        f"Subject: {obs['subject']}\n\n"
        f"{obs['body']}\n\n"
        "Category:"
    )


# ── LLM Inference ─────────────────────────────────────────────────────────────

def get_action(obs: dict) -> str:
    """Call the LLM and return a triage label string."""
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_message(obs)},
        ],
        max_tokens=10,
        temperature=0.0,
    )
    raw = response.choices[0].message.content or ""
    # Normalise: strip whitespace, lowercase, take only first word
    label = raw.strip().lower().split()[0] if raw.strip() else "work"
    return label


# ── Episode Runner ────────────────────────────────────────────────────────────

def run_episode(task: str = "email-triage", episode_length: int = 5) -> None:
    env = EmailTriageEnv(episode_length=episode_length)
    obs = env.reset()

    # ── [START] ───────────────────────────────────────────────────────────────
    print(f"[START] task={task} env={env.name} model={MODEL_NAME}", flush=True)

    step_num = 0
    done = False

    try:
        while not done:
            step_num += 1

            action = get_action(obs)

            result = env.step(action)

            reward = result.reward
            done = result.done
            error = env.last_action_error if env.last_action_error else "null"

            # ── [STEP] ────────────────────────────────────────────────────────
            print(
                f"[STEP] step={step_num} action={action} "
                f"reward={reward:.2f} done={str(done).lower()} error={error}",
                flush=True,
            )

            obs = result.observation

    except Exception as exc:  # noqa: BLE001
        # Emit a final failed STEP so the [END] line is always reached
        error_msg = str(exc).replace("\n", " ")
        print(
            f"[STEP] step={step_num} action=null "
            f"reward=0.00 done=true error={error_msg}",
            flush=True,
        )
    finally:
        env.close()

        rewards_str = ",".join(f"{r:.2f}" for r in env.rewards)
        total_steps = len(env.rewards)
        success = (
            total_steps == episode_length
            and all(r > 0 for r in env.rewards)
        )

        # ── [END] ─────────────────────────────────────────────────────────────
        print(
            f"[END] success={str(success).lower()} "
            f"steps={total_steps} rewards={rewards_str}",
            flush=True,
        )


# ── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    run_episode(task="email-triage", episode_length=5)
