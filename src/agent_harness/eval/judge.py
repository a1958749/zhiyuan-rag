"""LLM-as-judge: 0–3 answer score against the expert reference answer."""

from __future__ import annotations

import json
import re

from ..evidence import CITATION
from ..llm.client import ChatModel
from ..prompts import JUDGE_FORMAT_REMINDER, JUDGE_RETRY, JUDGE_SYSTEM
from ..security import wrap_untrusted
from .dataset import Question


def parse_judgement(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        if not match:
            raise ValueError("no JSON object")
        data = json.loads(match.group(0))
    except (ValueError, json.JSONDecodeError):
        # a reply cut off by the token limit still usually carries the score: {"score": 3, "reason": "...
        score = re.search(r'"score"\s*:\s*([0-3](?:\.\d+)?)', text)
        if not score:
            raise ValueError(f"judge returned no JSON: {text[:200]}")
        reason = re.search(r'"reason"\s*:\s*"([^"]*)', text)
        data = {"score": float(score.group(1)), "reason": (reason.group(1) if reason else "") + " (truncated)"}
    score = data.get("score")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not 0 <= score <= 3:
        raise ValueError(f"judge score out of range: {score}")
    return {"score": int(round(score)), "reason": str(data.get("reason", ""))[:500]}


def parse_covered(text: str, total: int) -> list[int] | None:
    match = re.search(r'"covered"\s*:\s*\[([^\]]*)\]', text)
    if not match:
        return None
    numbers = {int(n) for n in re.findall(r"\d+", match.group(1))}
    return sorted(n for n in numbers if 1 <= n <= total)


def judge_answer(model: ChatModel, question: Question, answer: str, retries: int = 1) -> dict:
    """Return {score, reason, covered, nugget_recall}. Abstentions and empty answers score 0 without a call."""
    nuggets = [t for t in question.nugget_texts if t.strip()]
    if not answer.strip() or ("[INSUFFICIENT_EVIDENCE]" in answer and not CITATION.search(answer)):
        return {"score": 0, "reason": "empty or abstained", "called": False,
                "covered": [], "nugget_recall": 0.0 if nuggets else None}
    nugget_block = "\n".join(f"{i}. {t}" for i, t in enumerate(nuggets, 1)) or "(none provided)"
    user = (f"Question:\n{question.prompt}\n\nReference answer:\n{question.reference_answer}\n\n"
            f"Key points (nuggets):\n{nugget_block}\n\n"
            f"Candidate answer:\n{wrap_untrusted('candidate_answer', CITATION.sub('', answer))}\n\n"
            f"{JUDGE_FORMAT_REMINDER}")
    messages = [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}]
    # long, code-heavy questions sometimes pull the judge into answering them itself; retry once with a stricter turn
    for attempt in range(1 + retries):
        response = model.complete(messages, stage="judge", max_tokens=600)
        try:
            result = parse_judgement(response.content)
            break
        except (ValueError, json.JSONDecodeError) as exc:
            error = exc
            messages = messages + [{"role": "assistant", "content": response.content},
                                   {"role": "user", "content": JUDGE_RETRY}]
    else:
        return {"score": None, "reason": f"unparseable judgement: {error}", "called": True,
                "covered": None, "nugget_recall": None, "attempts": 1 + retries}
    result["attempts"] = attempt + 1
    covered = parse_covered(response.content, len(nuggets)) if nuggets else None
    result.update(called=True, covered=covered,
                  nugget_recall=round(len(covered) / len(nuggets), 4) if covered is not None else None)
    return result
