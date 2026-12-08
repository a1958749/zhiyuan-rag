"""Tool abstraction and a small JSON-Schema subset validator (no external dependency)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

RISK_LEVELS = ("read", "write", "exec")


@dataclass
class ToolOutput:
    text: str                       # what the model sees (before context shaping)
    data: Any = None                # structured payload (e.g. evidence rows) for the harness
    is_error: bool = False


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict                # JSON Schema (object)
    handler: Callable[[dict], ToolOutput]
    risk: str = "read"
    source: str = "builtin"         # builtin | mcp:<server>
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.risk not in RISK_LEVELS:
            raise ValueError(f"unknown risk level {self.risk!r}")
        if self.parameters.get("type") != "object":
            raise ValueError(f"tool {self.name}: parameters schema must be an object")

    def spec(self) -> dict:
        """OpenAI ``tools`` entry."""
        return {"type": "function",
                "function": {"name": self.name, "description": self.description, "parameters": self.parameters}}


_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,), "integer": (int,), "number": (int, float), "boolean": (bool,),
    "array": (list,), "object": (dict,), "null": (type(None),),
}


def validate_arguments(schema: dict, value: Any, path: str = "$") -> list[str]:
    """Validate the subset of JSON Schema that tool definitions actually use.

    Supports type (incl. lists of types), required, properties, additionalProperties=false,
    enum, minimum/maximum, minLength/maxLength, items. Returns human-readable errors that
    are sent back to the model so it can correct itself.
    """
    errors: list[str] = []
    expected = schema.get("type")
    if expected:
        allowed = expected if isinstance(expected, list) else [expected]
        ok = False
        for name in allowed:
            types = _TYPES.get(name, ())
            if isinstance(value, bool) and name in ("integer", "number"):
                continue
            if isinstance(value, types):
                ok = True
                break
        if not ok:
            return [f"{path}: expected {'/'.join(allowed)}, got {type(value).__name__}"]
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: must be one of {schema['enum']}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: must be >= {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: must be <= {schema['maximum']}")
    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            errors.append(f"{path}: must have at least {schema['minLength']} characters")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errors.append(f"{path}: must have at most {schema['maxLength']} characters")
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in value:
                errors.append(f"{path}: missing required property '{key}'")
        if schema.get("additionalProperties") is False:
            for key in value:
                if key not in properties:
                    errors.append(f"{path}: unexpected property '{key}'")
        for key, sub in properties.items():
            if key in value:
                errors.extend(validate_arguments(sub, value[key], f"{path}.{key}"))
    if isinstance(value, list) and "items" in schema:
        for index, item in enumerate(value):
            errors.extend(validate_arguments(schema["items"], item, f"{path}[{index}]"))
    return errors
