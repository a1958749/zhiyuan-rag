"""FreshStack-style questions with nugget relevance labels, plus a frozen DEV/TEST split."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Question:
    qid: str
    title: str
    body: str
    reference_answer: str
    nuggets: tuple[frozenset[str], ...]   # relevant doc ids per nugget
    nugget_texts: tuple[str, ...] = ()

    @property
    def prompt(self) -> str:
        return f"{self.title}\n\n{self.body}".strip()


def _relevant(nugget: dict) -> frozenset[str]:
    labels = nugget.get("relevant_corpus_ids", nugget.get("relevant", []))
    if labels is None:
        return frozenset()
    if isinstance(labels, dict):
        return frozenset(str(k) for k, v in labels.items() if v > 0)
    return frozenset(str(x) for x in list(labels))


def load_questions(path: str | Path) -> dict[str, Question]:
    path = Path(path)
    if path.suffix == ".parquet":
        import pandas as pd

        rows = pd.read_parquet(path).to_dict("records")
    else:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    questions = {}
    for row in rows:
        nuggets = [dict(n) for n in list(row.get("nuggets") if row.get("nuggets") is not None else [])]
        q = Question(qid=str(row["query_id"]), title=str(row.get("query_title") or ""),
                     body=str(row.get("query_text") or ""), reference_answer=str(row.get("answer_text") or ""),
                     nuggets=tuple(_relevant(n) for n in nuggets),
                     nugget_texts=tuple(str(n.get("text", "")) for n in nuggets))
        questions[q.qid] = q
    return questions


def load_split(path: str | Path) -> dict[str, list[str]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {"dev": [str(x) for x in data["dev_ids"]], "test": [str(x) for x in data["test_ids"]]}
