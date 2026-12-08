"""Lexical tokenizers.

Ported from my earlier DevSupport retrieval experiments (same behaviour, so indexes built
there remain compatible): an ordinary lowercase word tokenizer, and a code-aware tokenizer
that keeps full identifiers plus lowercase aliases and camel/snake sub-terms.
"""

from __future__ import annotations

import re

_IDENTIFIER = re.compile(r"[\w]+(?:[.@:/+\-][\w]+)*", re.UNICODE)
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\b)|[A-Z]?[a-z]+|[0-9]+")


def ordinary_tokens(text: str, is_query: bool = False) -> list[str]:
    return re.findall(r"\w+", text.lower(), flags=re.UNICODE)


def identifier_tokens(text: str, is_query: bool = False) -> list[str]:
    output: list[str] = []
    for token in _IDENTIFIER.findall(text):
        terms = [token, token.lower()]
        for piece in re.split(r"[_@:/+\-]", token):
            terms.append(piece.lower())
            terms.extend(part.lower() for part in _CAMEL.findall(piece) if len(part) >= 2)
        output.extend(dict.fromkeys(term for term in terms if term))
    return output
