---
title: Email Triage RL Agent
emoji: 📧
colorFrom: blue
colorTo: green
sdk: docker
pinned: false
---

# Email Triage RL Agent — OpenEnv Hackathon

An LLM-powered reinforcement learning agent that triages incoming emails by classifying them into one of five categories:

| Label | Description |
|---|---|
| `urgent` | Outages, security incidents, critical issues requiring immediate action |
| `spam` | Unsolicited, phishing, or scam emails |
| `work` | Professional emails: meetings, projects, colleagues |
| `personal` | Emails from friends or family |
| `newsletter` | Subscribed digests, changelogs, or updates |

## Environment: `email-triage`

- **Observation**: `sender`, `subject`, `body` of an email
- **Action space**: one of `{urgent, spam, work, personal, newsletter}`
- **Reward**: `+1.0` for correct classification, `0.0` otherwise
- **Episode length**: 5 emails

## Setup

```bash
pip install -r requirements.txt
```

## Running

```bash
export HF_TOKEN=your_token_here
export API_BASE_URL=https://api.openai.com/v1   # optional, has default
export MODEL_NAME=gpt-4.1-mini                  # optional, has default

python inference.py
```

## Output Format

```
[START] task=email-triage env=email-triage model=gpt-4.1-mini
[STEP] step=1 action=urgent reward=1.00 done=false error=null
[STEP] step=2 action=spam reward=1.00 done=false error=null
[STEP] step=3 action=work reward=1.00 done=false error=null
[STEP] step=4 action=personal reward=1.00 done=false error=null
[STEP] step=5 action=newsletter reward=1.00 done=true error=null
[END] success=true steps=5 rewards=1.00,1.00,1.00,1.00,1.00
```
