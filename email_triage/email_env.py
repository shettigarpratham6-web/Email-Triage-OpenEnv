"""
Email Triage RL Environment
Provides a gym-compatible interface for email classification tasks.
"""

import random
from dataclasses import dataclass, field
from typing import Optional

# ── Dataset ──────────────────────────────────────────────────────────────────

EMAILS = [
    {
        "subject": "URGENT: Server down in production",
        "body": "Our main database server has crashed and the website is returning 500 errors. Customers cannot check out. Need immediate action from the DevOps team.",
        "sender": "alerts@company.com",
        "label": "urgent",
    },
    {
        "subject": "You've won a $1000 gift card!",
        "body": "Congratulations! You have been selected to receive a free $1000 Amazon gift card. Click here now to claim your prize before it expires.",
        "sender": "noreply@prizewinners.xyz",
        "label": "spam",
    },
    {
        "subject": "Q3 performance review schedule",
        "body": "Hi team, please find attached the schedule for Q3 performance reviews. Your manager will reach out to set up a 1:1 meeting in the coming week.",
        "sender": "hr@company.com",
        "label": "work",
    },
    {
        "subject": "Happy Birthday! 🎂",
        "body": "Hey! Just wanted to wish you a very happy birthday. Hope you have a wonderful day with friends and family. Let's catch up soon!",
        "sender": "sarah.jones@gmail.com",
        "label": "personal",
    },
    {
        "subject": "This week in tech: AI breakthroughs",
        "body": "Welcome to your weekly tech digest! This week: OpenAI releases new model, Google announces Pixel 9, Meta open-sources Llama 4. Read more inside.",
        "sender": "newsletter@techdigest.io",
        "label": "newsletter",
    },
    {
        "subject": "CRITICAL: Security breach detected",
        "body": "Automated security scan has detected an unauthorized login attempt from IP 192.168.1.45. Two-factor authentication was bypassed. Immediate review required.",
        "sender": "security@company.com",
        "label": "urgent",
    },
    {
        "subject": "Claim your FREE iPhone 15 Pro",
        "body": "Limited time offer! Be one of the first 100 people to respond and get a FREE iPhone 15 Pro. Just pay shipping and handling of $9.99. Act now!",
        "sender": "deals@freestuffnow.biz",
        "label": "spam",
    },
    {
        "subject": "Project Nexus kickoff meeting",
        "body": "Team, the kickoff meeting for Project Nexus is scheduled for Thursday at 2 PM in Conference Room B. Please review the attached brief beforehand.",
        "sender": "pm@company.com",
        "label": "work",
    },
    {
        "subject": "Our holiday plans",
        "body": "Hey! So excited for the trip next month. I've booked the Airbnb in Barcelona for 5 nights. Can you confirm you're still able to make it?",
        "sender": "mike.r@gmail.com",
        "label": "personal",
    },
    {
        "subject": "Monthly product updates — June edition",
        "body": "Here's what shipped in June: 3 new integrations, improved dashboard performance, and a redesigned onboarding flow. Click to read the full changelog.",
        "sender": "updates@productapp.com",
        "label": "newsletter",
    },
    {
        "subject": "Payment gateway failure — 47 transactions lost",
        "body": "Critical: Our Stripe integration threw a webhook timeout 20 minutes ago. An estimated 47 transactions may not have been recorded. Engineering please investigate.",
        "sender": "monitoring@company.com",
        "label": "urgent",
    },
    {
        "subject": "Earn $5000 from home every week!",
        "body": "No experience needed. Work whenever you want. Our proven system lets regular people make $5000+ per week from the comfort of their home. Sign up today.",
        "sender": "opportunity@quickcash.net",
        "label": "spam",
    },
    {
        "subject": "Client proposal feedback needed",
        "body": "Hi, the Acme Corp proposal needs your sign-off before we submit it Friday. I've added comments to section 3 and 5. Please review and approve by EOD Thursday.",
        "sender": "alex.chen@company.com",
        "label": "work",
    },
    {
        "subject": "Re: Dinner on Saturday?",
        "body": "That works perfectly! I'll bring the dessert. Should we say 7 PM at your place? Looking forward to catching up — it's been way too long.",
        "sender": "priya.k@gmail.com",
        "label": "personal",
    },
    {
        "subject": "🚀 Dev.to Weekly: Top articles this week",
        "body": "This week's most-read posts: 'Building RAG pipelines with LangChain', 'Why Rust is winning', '10 CSS tricks you forgot existed'. Open to read more.",
        "sender": "weekly@dev.to",
        "label": "newsletter",
    },
]

VALID_LABELS = {"urgent", "spam", "work", "personal", "newsletter"}


# ── Environment ───────────────────────────────────────────────────────────────

@dataclass
class StepResult:
    observation: dict
    reward: float
    done: bool
    info: dict


class EmailTriageEnv:
    """
    A simple RL environment for email triage.

    Episode:
        - The agent receives one email per step.
        - It must classify the email into one of 5 categories:
          urgent | spam | work | personal | newsletter
        - Reward: +1.0 for correct label, 0.0 for wrong label.
        - Episode ends after `episode_length` emails.
    """

    name = "email-triage"

    def __init__(self, episode_length: int = 5, seed: Optional[int] = None):
        self.episode_length = episode_length
        self.rng = random.Random(seed)
        self._emails: list[dict] = []
        self._step_idx: int = 0
        self._rewards: list[float] = []
        self._last_error: Optional[str] = None
        self._done: bool = True

    # ── Public API ────────────────────────────────────────────────────────────

    def reset(self) -> dict:
        """Start a new episode. Returns first observation."""
        pool = EMAILS.copy()
        self.rng.shuffle(pool)
        self._emails = pool[: self.episode_length]
        self._step_idx = 0
        self._rewards = []
        self._last_error = None
        self._done = False
        return self._make_obs()

    def step(self, action: str) -> StepResult:
        """
        action: a string label — one of urgent|spam|work|personal|newsletter
        Returns StepResult with reward, done flag, and info dict.
        """
        if self._done:
            raise RuntimeError("Episode has ended. Call reset() first.")

        action = action.strip().lower()
        email = self._emails[self._step_idx]
        correct_label = email["label"]

        # Validate action
        if action not in VALID_LABELS:
            self._last_error = f"Invalid label '{action}'. Choose from: {sorted(VALID_LABELS)}"
            reward = 0.0
        else:
            self._last_error = None
            reward = 1.0 if action == correct_label else 0.0

        self._rewards.append(reward)
        self._step_idx += 1
        self._done = self._step_idx >= self.episode_length

        result = StepResult(
            observation=self._make_obs() if not self._done else {},
            reward=reward,
            done=self._done,
            info={
                "correct_label": correct_label,
                "predicted_label": action,
                "error": self._last_error,
            },
        )
        return result

    def close(self):
        self._done = True

    @property
    def last_action_error(self) -> Optional[str]:
        return self._last_error

    @property
    def rewards(self) -> list[float]:
        return list(self._rewards)

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _make_obs(self) -> dict:
        if self._step_idx >= len(self._emails):
            return {}
        email = self._emails[self._step_idx]
        return {
            "step": self._step_idx + 1,
            "subject": email["subject"],
            "sender": email["sender"],
            "body": email["body"],
            "valid_labels": sorted(VALID_LABELS),
        }
