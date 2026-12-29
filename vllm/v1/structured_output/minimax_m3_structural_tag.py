# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Serialize MiniMax-M3 XML argument schemas directly to LLGuidance Lark."""

from __future__ import annotations

import json
from typing import Any

_NAMESPACE = "]<]minimax[>["
_UNSUPPORTED = {
    "$ref",
    "$dynamicRef",
    "allOf",
    "oneOf",
    "not",
    "if",
    "then",
    "else",
    "dependentRequired",
    "dependentSchemas",
    "dependencies",
    "patternProperties",
    "propertyNames",
    "contains",
    "prefixItems",
    "additionalItems",
    "unevaluatedItems",
    "unevaluatedProperties",
    "contentSchema",
}
_ANNOTATIONS = {
    "$id",
    "$schema",
    "$defs",
    "definitions",
    "title",
    "description",
    "default",
    "examples",
    "deprecated",
    "readOnly",
    "writeOnly",
}


class _MinimaxM3XML:
    def __init__(self, max_whitespace: int | None, terminal_prefix: str) -> None:
        self.terminals: list[str] = []
        self.terminal_prefix = terminal_prefix
        whitespace = (
            r"[\x20\x0A\x0D\x09]*"
            if max_whitespace is None
            else r"[\x20\x0A\x0D\x09]{0," + str(max_whitespace) + "}"
        )
        self.ws = self._terminal(whitespace)

    def _terminal(self, expression: str) -> str:
        name = f"{self.terminal_prefix}_{len(self.terminals)}"
        self.terminals.append(f"{name}: /{expression}/")
        return name

    @staticmethod
    def _literal(value: str) -> str:
        return json.dumps(value, ensure_ascii=False)

    @staticmethod
    def _or(expressions: list[str]) -> str:
        if not expressions:
            raise ValueError("MiniMax-M3 schema has no representable value")
        if len(expressions) == 1:
            return expressions[0]
        return "(" + " | ".join(expressions) + ")"

    @staticmethod
    def _repeat(expression: str, minimum: int, maximum: int | None) -> str:
        if maximum is None:
            suffix = "*" if minimum == 0 else "+" if minimum == 1 else f"{{{minimum},}}"
        else:
            suffix = f"{{{minimum},{maximum}}}"
        return f"({expression}){suffix}"

    @staticmethod
    def _length(schema: dict[str, Any], prefix: str) -> tuple[int, int | None]:
        minimum = schema.get(f"min{prefix}", 0)
        maximum = schema.get(f"max{prefix}")
        if type(minimum) is not int or minimum < 0:
            raise ValueError(f"MiniMax-M3 min{prefix} must be a nonnegative integer")
        if maximum is not None and (type(maximum) is not int or maximum < minimum):
            raise ValueError(
                f"MiniMax-M3 max{prefix} must be an integer >= its minimum"
            )
        return minimum, maximum

    @staticmethod
    def _matches_type(value: Any, json_type: str) -> bool:
        if json_type == "string":
            return isinstance(value, str)
        if json_type == "boolean":
            return type(value) is bool
        if json_type == "null":
            return value is None
        if json_type in {"integer", "number"}:
            return isinstance(value, (int, float)) and not isinstance(value, bool)
        if json_type == "array":
            return isinstance(value, list)
        if json_type == "object":
            return isinstance(value, dict)
        return False

    @staticmethod
    def _value_type(value: Any) -> str:
        if value is None:
            return "null"
        if type(value) is bool:
            return "boolean"
        if isinstance(value, int):
            return "integer"
        if isinstance(value, float):
            return "number"
        if isinstance(value, str):
            return "string"
        if isinstance(value, list):
            return "array"
        if isinstance(value, dict):
            return "object"
        raise ValueError("MiniMax-M3 enum/const contains a non-JSON value")

    def _string(self, schema: dict[str, Any], end: str = "") -> str:
        if "pattern" in schema:
            raise ValueError("MiniMax-M3 raw-string pattern is not implemented")
        minimum, maximum = self._length(schema, "Length")
        if "enum" in schema:
            values = schema["enum"]
            if not isinstance(values, list) or not values or len(values) > 256:
                raise ValueError("MiniMax-M3 string enum must contain 1..256 values")
            values = [
                value
                for value in values
                if isinstance(value, str)
                and minimum <= len(value)
                and (maximum is None or len(value) <= maximum)
            ]
            if any(_NAMESPACE in value for value in values):
                raise ValueError(
                    "MiniMax-M3 string enum contains its reserved namespace"
                )
            return self._or([self._literal(value) for value in values]) + end
        if minimum == 0 and maximum is None:
            repetition = "*"
        elif maximum is None:
            repetition = f"{{{minimum},}}"
        else:
            repetition = f"{{{minimum},{maximum}}}"
        text = self._terminal(f"(?s:.){repetition}")
        if not end:
            return text
        # A lazy header includes its exact closing tag. A body-only lazy rule
        # would choose the empty string; a greedy namespace-negated terminal
        # rejects valid multi-token Unicode at the closing boundary.
        name = f"{self.terminal_prefix.lower()}_string_{len(self.terminals)}"
        self.terminals.append(f"{name}[lazy]: {text} {end}")
        return name

    def _object(self, schema: dict[str, Any], depth: int) -> str:
        if "enum" in schema:
            raise ValueError("MiniMax-M3 object enum/const is not implemented")
        if schema.get("additionalProperties", False) is not False:
            raise ValueError(
                "MiniMax-M3 additional object properties are not implemented"
            )
        properties = schema.get("properties", {})
        required = schema.get("required", [])
        if not isinstance(properties, dict) or not isinstance(required, list):
            raise ValueError("MiniMax-M3 object properties/required have invalid types")
        if (
            len(set(required)) != len(required)
            or any(not isinstance(name, str) for name in required)
            or not set(required).issubset(properties)
        ):
            raise ValueError(
                "MiniMax-M3 required properties must be unique declared names"
            )
        required_names = set(required)
        elements = []
        for name, child in properties.items():
            if (
                not isinstance(name, str)
                or not name.strip()
                or name.startswith("/")
                or ">" in name
                or _NAMESPACE in name
            ):
                raise ValueError(
                    "MiniMax-M3 property name cannot round-trip its XML tag"
                )
            element = " ".join(
                (
                    self.ws,
                    self._literal(f"{_NAMESPACE}<{name}>"),
                    self.value(
                        child,
                        depth + 1,
                        self._literal(f"{_NAMESPACE}</{name}>"),
                    ),
                )
            )
            elements.append(element if name in required_names else f"({element})?")
        if not elements:
            return '""'
        body = "(" + " ".join(elements) + " " + self.ws + ")"
        return body if required_names else body + "?"

    def _array(self, schema: dict[str, Any], depth: int) -> str:
        if "enum" in schema:
            raise ValueError("MiniMax-M3 array enum/const is not implemented")
        minimum, maximum = self._length(schema, "Items")
        if schema.get("uniqueItems", False) is not False:
            raise ValueError("MiniMax-M3 uniqueItems is not implemented")
        if maximum == 0:
            return '""'
        if "items" not in schema:
            raise ValueError("MiniMax-M3 array items require a constrained schema")
        item = " ".join(
            (
                self.ws,
                self._literal(f"{_NAMESPACE}<item>"),
                self.value(
                    schema["items"],
                    depth + 1,
                    self._literal(f"{_NAMESPACE}</item>"),
                ),
            )
        )
        body = self._repeat(item, max(1, minimum), maximum) + " " + self.ws
        return "(" + body + ")" + ("?" if minimum == 0 else "")

    def value(self, schema: Any, depth: int, end: str = "") -> str:
        if depth > 64:
            raise ValueError("MiniMax-M3 schema nesting exceeds 64")
        if not isinstance(schema, dict) or not schema:
            raise ValueError("MiniMax-M3 XML requires constrained object schemas")
        unsupported = _UNSUPPORTED.intersection(schema)
        if unsupported:
            raise ValueError(
                f"MiniMax-M3 schema features are not implemented: {sorted(unsupported)}"
            )
        if "anyOf" in schema:
            if set(schema) - _ANNOTATIONS != {"anyOf"}:
                raise ValueError("MiniMax-M3 anyOf cannot intersect other constraints")
            alternatives = schema["anyOf"]
            if not isinstance(alternatives, list) or not alternatives:
                raise ValueError("MiniMax-M3 anyOf must be a nonempty list")
            return self._or([self.value(item, depth + 1, end) for item in alternatives])

        declared_type = schema.get("type")
        if "const" in schema:
            schema = {**schema, "enum": [schema["const"]]}
        if "enum" in schema and not isinstance(declared_type, str):
            values = schema["enum"]
            if not isinstance(values, list) or not values or len(values) > 256:
                raise ValueError("MiniMax-M3 enum must contain 1..256 values")
            branches = []
            for value in values:
                value_type = self._value_type(value)
                if declared_type is None:
                    branch_types = [value_type]
                elif isinstance(declared_type, list):
                    branch_types = [
                        item
                        for item in declared_type
                        if isinstance(item, str) and self._matches_type(value, item)
                    ]
                else:
                    branch_types = []
                for branch_type in branch_types:
                    branch = {**schema, "type": branch_type, "enum": [value]}
                    branches.append(self.value(branch, depth + 1, end))
            return self._or(branches)

        if isinstance(declared_type, list):
            if not declared_type or any(
                not isinstance(item, str) for item in declared_type
            ):
                raise ValueError("MiniMax-M3 type union must contain type names")
            return self._or(
                [
                    self.value({**schema, "type": item}, depth + 1, end)
                    for item in dict.fromkeys(declared_type)
                ]
            )
        if declared_type is None:
            if "properties" in schema or "required" in schema:
                declared_type = "object"
            elif "items" in schema:
                declared_type = "array"
            else:
                raise ValueError("MiniMax-M3 unconstrained schemas are not supported")
        if declared_type == "string":
            return self._string(schema, end)
        if declared_type == "object":
            return self._object(schema, depth) + end
        if declared_type == "array":
            return self._array(schema, depth) + end
        if declared_type not in {"integer", "number", "boolean", "null"}:
            raise ValueError(
                f"MiniMax-M3 schema type is unsupported: {declared_type!r}"
            )
        return (
            "%json "
            + json.dumps(
                schema, ensure_ascii=False, separators=(",", ":"), allow_nan=False
            )
            + end
        )


def serialize_minimax_m3_xml(
    schema: Any,
    *,
    max_whitespace_cnt: int | None = None,
    terminal_prefix: str = "M3_XML",
) -> tuple[str, list[str]]:
    """Return one constrained M3 XML expression and its Lark terminals."""
    if not isinstance(schema, dict) or schema.get("type", "object") != "object":
        raise ValueError(
            "MiniMax-M3 tool parameters require a constrained object schema"
        )
    builder = _MinimaxM3XML(max_whitespace_cnt, terminal_prefix)
    return builder.value(schema, 0), builder.terminals
