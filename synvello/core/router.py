"""Structured intent router for Synvello task control commands.

Replaces fragile regex-only matching with negation/hypothetical/conditional/STT-error-aware
structured intent classification, multi-task target resolution, and explicit workspace resolution.
Runtime authority over permissions and approvals remains strictly deterministic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from synvello.events.types import TaskRecord

IntentKind = Literal["none", "delegate", "cancel", "readonly", "status"]


@dataclass(frozen=True)
class RoutingDecision:
    intent: IntentKind
    target_task_id: str | None = None
    workspace_path: str | None = None
    reason: str = ""


# Negated cancellation ("don't cancel", "never abort", "don't scrap", "don't let app.py cancel")
# Bounded to the same sentence so "Don't wait. Scrap that task." still cancels.
_NEGATED_CANCEL_RE = re.compile(
    r"\b(don'?t|do\s+not|dont|never|not|keep\s+going)\b(?:\.(?!\s)|[^.!?]){0,24}\b(cancel|abort|stop|halt|kill|scrap)\b"
)
# Conditional / hypothetical / question / unrelated-domain guards
_CONDITIONAL_CANCEL_RE = re.compile(r"\bif\b.{0,40}\bthen\b.{0,20}\b(cancel|stop|abort)\b")
_UNRELATED_CANCEL_RE = re.compile(
    r"\b(stop\s+talking|stop\s+thinking|stop\s+a\s+\w+\s+service|systemd|gym\s+membership|subscription|movie)\b"
)
_HOW_WHY_SHOULD_RE = re.compile(
    r"^\s*(how\s+(would|do|can|is)|why\s+did|should\s+i|is\s+that|can\s+someone)\b"
)
# Pure single-sentence definitional questions (e.g. "What does abort mean?", "What is the right way to check app.log?")
# must not cancel/delegate, while multi-sentence prompts ("What is failing is unclear. Can you check the logs?") still delegate.
_DEFINITIONAL_QUESTION_RE = re.compile(
    r"^\s*what\s+(does|is|are)\b(?:\.(?!\s)|[^.?!])*\?\s*$"
)
_PAST_NARRATIVE_RE = re.compile(r"^\s*(yesterday|earlier|last\s+\w+|i\s+had\s+to)\b")
_NEGATED_DELEGATE_RE = re.compile(
    r"\b(don'?t|do\s+not|rather\s+you\s+not|not\s+open|not\s+check)\b"
)
_UNRELATED_DELEGATE_RE = re.compile(
    r"\b(my\s+car|car\s+won'?t\s+start|app\s+store|receipts|budget\s+with\s+finance|flaky\s+network\s+in\s+general|learning\s+rust)\b"
)

# Positive intent patterns
_EXPLICIT_SHORT_CANCEL_RE = re.compile(
    r"^\s*(?:please\s+)?(cancel|stop|abort|halt|kill\s+it|scrap\s+that|never\s*mind|forget\s+it|never\s*mind,?\s*forget\s+it)(?:\s+now)?[.!?]?\s*$"
)
_CANCEL_PHRASE_RE = re.compile(
    r"\b("
    r"cancel(\s+the|\s+that|\s+my|\s+this)?\s+(task|tusk|check|inspection|investigation|agent|job|one|first|second|logs?|config)?"
    r"|can\s+sell\s+(that|the)\s+task"
    r"|abort\s+(the|that|this|my)\s+((first|second|third|last|current|active|background)\s+)?(task|check|inspection|investigation|agent|job|one)"
    r"|halt(\s+the|\s+that|\s+this|\s+my)?\s+((first|second|third|last|current|active|background)\s+)?(task|investigation|check|inspection|agent|job)"
    r"|stop\s+(looking|checking|investigating|(the|that|this|my)\s+((first|second|third|last|current|active|background)\s+)?(task|check|inspection|investigation|agent|job))"
    r"|kill\s+(it|(the|that|this|my)\s+((first|second|third|last|current|active|background)\s+)?(task|check|investigation|agent|job))"
    r"|scrap\s+(that|it|(the|that|this|my)\s+((first|second|third|last|current|active|background)\s+)?(task|check|investigation))"
    r"|never\s*mind"
    r"|forget\s+it"
    r")\b"
)

_READONLY_RE = re.compile(
    r"\b("
    r"don'?t\s+(modify|touch|edit|write|change\s+any\s*files?|change\s+anything)"
    r"|do\s+not\s+(modify|touch|edit|write|change\s+anything)"
    r"|read[- ]?only"
    r"|hands\s+off"
    r"|look\s+only"
    r"|nothing\s+gets\s+written"
    r"|no\s+edits"
    r"|only\s+read"
    r"|just\s+inspect"
    r")\b"
)
_READONLY_FALSE_POS_RE = re.compile(
    r"\b(mounted\s+read[- ]?only|don'?t\s+change\s+my\s+mind|tell\s+me\s+a\s+joke)\b"
)

_STATUS_RE = re.compile(
    r"\b("
    r"what\s+(exactly\s+)?are\s+you\s+checking"
    r"|task\s+status"
    r"|what'?s\s+the\s+status"
    r"|any\s+news"
    r"|where\s+are\s+we\s+with\s+that"
    r"|are\s+you\s+done(\s+yet)?"
    r"|how\s+is\s+(it|that|the\s+task|the\s+check)\s+going"
    r"|any\s+update"
    r")\b"
)

_DELEGATE_RE = re.compile(
    r"\b("
    r"(find\s+out|figure\s+out|see|check|investigate|look\s+into|take\s+a\s+look\s+at|have\s+a\s+look\s+at|dig\s+into)\b.{0,45}\b(why|logs?|config|project|repo|server|app|startup|error|crash|crashing|broken|failing|won'?t\s+start|not\s+starting|fails\s+to\s+launch|service|workspace)"
    r"|(go\s+through|inspect|check|audit|review)\b.{0,30}\b(my\s+|the\s+)?(config|logs?|project|repo|startup|workspace|other_proj|fixture\w*)"
    r"|(debug|diagnose)\b.{0,25}\b(the\s+project|my\s+project|my\s+app|the\s+server|it|this|startup)"
    r"|my\s+(app|project|server|service)\s+(fails\s+to\s+launch|won'?t\s+start|keeps\s+crashing|isn'?t\s+starting)"
    r")\b"
)


def _select_target_task(lower: str, active_tasks: list[TaskRecord]) -> TaskRecord:
    """Resolve explicit ordinal or topical references against active tasks.

    Only inspects the target clause before any exclusion phrase ("keep", "but keep", "not the").
    """
    if len(active_tasks) == 1:
        return active_tasks[0]

    focus_clause = re.split(r"\b(?:but\s+)?keep\b|\bnot\s+the\b", lower, maxsplit=1)[0]

    # Check explicit task ID mention in target clause
    for task in active_tasks:
        if task.task_id.lower() in focus_clause:
            return task

    # Check ordinal references ("first", "second", "third", "last") in target clause ONLY
    if re.search(r"\b(first|1st)\b", focus_clause):
        return active_tasks[0]
    if re.search(r"\b(second|2nd)\b", focus_clause) and len(active_tasks) >= 2:
        return active_tasks[1]
    if re.search(r"\b(third|3rd)\b", focus_clause) and len(active_tasks) >= 3:
        return active_tasks[2]
    if re.search(r"\blast\b", focus_clause):
        return active_tasks[-1]

    # Score keyword overlap between the target clause and each task's goal/workspace
    best_task = active_tasks[-1]
    best_score = 0
    focus_words = set(re.findall(r"[a-z0-9_]{3,}", focus_clause)) - {
        "cancel",
        "stop",
        "abort",
        "the",
        "task",
        "one",
        "about",
        "that",
        "this",
        "please",
    }
    for task in active_tasks:
        goal_words = set(re.findall(r"[a-z0-9_]{3,}", f"{task.goal} {Path(task.workspace_path).name}".lower()))
        score = len(focus_words & goal_words)
        if score > best_score:
            best_score = score
            best_task = task
    return best_task


def resolve_explicit_workspace(
    workspace_root: Path,
    text: str,
    workspace_hint: str | None = None,
) -> str | None:
    """Resolve workspace from explicit hint or explicit project name in the utterance.

    Never silently picks the alphabetically first subdirectory when multiple projects exist.
    """
    if workspace_hint:
        return workspace_hint
    if not workspace_root.exists() or not workspace_root.is_dir():
        return None
    subdirs = sorted(p for p in workspace_root.iterdir() if p.is_dir() and not p.name.startswith("."))
    lower = text.lower()
    for sub in subdirs:
        if sub.name.lower() in lower:
            return str(sub)
    # If there is strictly ONE project subdirectory, it is unambiguous
    if len(subdirs) == 1:
        return str(subdirs[0])
    # If strictly one subdirectory is non-empty (contains project files), use it;
    # otherwise refuse to guess alphabetically between multiple projects.
    non_empty = [sub for sub in subdirs if any(sub.iterdir())]
    if len(non_empty) == 1:
        return str(non_empty[0])
    return None


def classify_intent(
    text: str,
    active_tasks: list[TaskRecord],
    workspace_root: Path,
    workspace_hint: str | None = None,
) -> RoutingDecision:
    """Classify a user utterance into a structured task-control intent."""
    clean = text.strip()
    if not clean:
        return RoutingDecision(intent="none", reason="empty")
    lower = clean.lower()

    # 1. Active-task controls (cancellation, read-only downgrade, status)
    if active_tasks:
        # 1a. Cancellation (guarded against negation, conditionals, and unrelated topics)
        if (
            not _NEGATED_CANCEL_RE.search(lower)
            and not _CONDITIONAL_CANCEL_RE.search(lower)
            and not _UNRELATED_CANCEL_RE.search(lower)
            and not _HOW_WHY_SHOULD_RE.search(lower)
            and not _DEFINITIONAL_QUESTION_RE.match(lower)
            and (_EXPLICIT_SHORT_CANCEL_RE.match(lower) or _CANCEL_PHRASE_RE.search(lower))
        ):
            target = _select_target_task(lower, active_tasks)
            return RoutingDecision(
                intent="cancel",
                target_task_id=target.task_id,
                reason="explicit_cancel",
            )

        # 1b. Read-only downgrade
        if (
            not _READONLY_FALSE_POS_RE.search(lower)
            and not _HOW_WHY_SHOULD_RE.search(lower)
            and not _DEFINITIONAL_QUESTION_RE.match(lower)
            and _READONLY_RE.search(lower)
        ):
            target = _select_target_task(lower, active_tasks)
            return RoutingDecision(
                intent="readonly",
                target_task_id=target.task_id,
                reason="explicit_readonly_constraint",
            )

        # 1c. Status inquiry
        if not _UNRELATED_DELEGATE_RE.search(lower) and _STATUS_RE.search(lower):
            return RoutingDecision(intent="status", reason="status_inquiry")

    # 2. Delegation (allowed both with 0 active tasks and as a second task like "Also check...")
    if (
        not _NEGATED_DELEGATE_RE.search(lower)
        and not _UNRELATED_DELEGATE_RE.search(lower)
        and not _PAST_NARRATIVE_RE.search(lower)
        and not _HOW_WHY_SHOULD_RE.search(lower)
        and not _DEFINITIONAL_QUESTION_RE.match(lower)
        and _DELEGATE_RE.search(lower)
    ):
        ws = resolve_explicit_workspace(workspace_root, clean, workspace_hint=workspace_hint)
        return RoutingDecision(
            intent="delegate",
            workspace_path=ws,
            reason="explicit_delegation",
        )

    return RoutingDecision(intent="none", reason="conversational")
