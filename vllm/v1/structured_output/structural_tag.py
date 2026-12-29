# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Strict OpenAI structural-tag AST serialization for LLGuidance.

Legacy triggers/structures remain owned by backend_guidance.py. This module
handles the modern format AST without passing through XGrammar IR.
"""

from __future__ import annotations

import json
from typing import Any

import regex as re


class _ModernStructuralTag:
    def __init__(self, *, disable_additional_properties: bool = False) -> None:
        self.terminals: list[str] = []
        self.disable_additional_properties = disable_additional_properties

    @staticmethod
    def _object(value: Any, label: str) -> dict[str, Any]:
        if not isinstance(value, dict):
            raise ValueError(f"{label} must be an object")
        return value

    @staticmethod
    def _keys(value: dict[str, Any], allowed: set[str], label: str) -> None:
        unknown = set(value) - allowed
        if unknown:
            raise ValueError(f"unsupported {label} fields: {sorted(unknown)}")

    @staticmethod
    def _literal(value: Any, label: str) -> str:
        if not isinstance(value, str):
            raise ValueError(f"{label} must be a literal string")
        return json.dumps(value, ensure_ascii=False)

    @staticmethod
    def _budget(value: Any, label: str) -> int:
        if type(value) is not int or not 0 <= value <= 2_147_483_647:
            raise ValueError(f"{label} must be an integer in [0, 2^31-1]")
        return value

    @staticmethod
    def _regex_literal(value: str) -> str:
        # LLGuidance regexes use Rust syntax and '/' is the Lark delimiter.
        return re.escape(value).replace("/", r"\/")

    def _strict_objects(self, value: Any) -> None:
        if isinstance(value, list):
            for child in value:
                self._strict_objects(child)
            return
        if not isinstance(value, dict):
            return
        for child in value.values():
            if isinstance(child, (dict, list)):
                self._strict_objects(child)
        if "additionalProperties" not in value and (
            isinstance(value.get("properties"), dict)
            or isinstance(value.get("patternProperties"), dict)
        ):
            value["additionalProperties"] = False

    def _boundary(self, value: Any, label: str) -> str:
        if isinstance(value, str):
            return self._literal(value, label)
        value = self._object(value, label)
        self._keys(value, {"type", "token"}, label)
        if value.get("type") != "token" or type(value.get("token")) is not int:
            raise ValueError(f"{label} token format requires a numeric token ID")
        token = self._budget(value["token"], label + " token")
        return f"<[{token}]>"

    def _json(self, value: dict[str, Any], depth: int) -> str:
        self._keys(
            value,
            {
                "type",
                "json_schema",
                "style",
                "any_order",
                "max_whitespace_cnt",
                "excludes",
            },
            "json_schema format",
        )
        style = value.get("style", "json")
        if style not in {"json", "minimax_m3_xml"}:
            raise ValueError(
                "LLGuidance modern structural tags support only JSON and M3 XML styles"
            )
        if value.get("any_order", False) is not False:
            raise ValueError(
                "LLGuidance has no equivalent structural-tag any_order mode"
            )
        if value.get("excludes", []) != []:
            raise ValueError("LLGuidance JSON-string excludes are not implemented")
        schema = value.get("json_schema")
        if type(schema) is not bool and not isinstance(schema, dict):
            raise ValueError("json_schema must be a boolean or object")
        max_whitespace = value.get("max_whitespace_cnt")
        if max_whitespace is not None:
            max_whitespace = self._budget(max_whitespace, "max_whitespace_cnt")
        if type(schema) is bool:
            if max_whitespace is not None or self.disable_additional_properties:
                raise ValueError(
                    "boolean JSON schema cannot carry requested frontend options"
                )
        else:
            schema = json.loads(json.dumps(schema, ensure_ascii=False, allow_nan=False))
            if "x-guidance" in schema:
                raise ValueError("source x-guidance options are not accepted")
            if self.disable_additional_properties:
                self._strict_objects(schema)
        if style == "minimax_m3_xml":
            from .minimax_m3_structural_tag import serialize_minimax_m3_xml

            expression, terminals = serialize_minimax_m3_xml(
                schema,
                max_whitespace_cnt=max_whitespace,
                terminal_prefix=f"M3_XML_{len(self.terminals)}",
            )
            self.terminals.extend(terminals)
            return expression
        if isinstance(schema, dict):
            options: dict[str, Any] = {"whitespace_flexible": True}
            if max_whitespace is not None:
                options = {
                    "whitespace_pattern": (
                        r"[\x20\x0A\x0D\x09]{0," + str(max_whitespace) + "}"
                    )
                }
            schema["x-guidance"] = options
        # Inline %json is handled by the Scheme-3 prepared-wire compiler. An
        # external @named JSON subgrammar validates natively but is not transported.
        return "%json " + json.dumps(
            schema, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        )

    def _any_text(self, value: dict[str, Any], extra_excludes: list[str]) -> str:
        self._keys(
            value, {"type", "excludes", "max_tokens", "max_chars"}, "any_text format"
        )
        if value.get("max_tokens") is not None:
            raise ValueError(
                "any_text max_tokens is intentionally rejected: it disables "
                "speculative rollback"
            )
        excludes = value.get("excludes", [])
        if not isinstance(excludes, list) or any(
            not isinstance(x, str) for x in excludes
        ):
            raise ValueError("any_text excludes must be a list of strings")
        excludes = list(dict.fromkeys([*excludes, *extra_excludes]))
        if any(not item for item in excludes):
            raise ValueError("any_text excludes must be non-empty")
        maximum = value.get("max_chars")
        if maximum is not None:
            maximum = self._budget(maximum, "max_chars")
        repetition = "*" if maximum is None else "{0," + str(maximum) + "}"
        expression = f"/(?s:.){repetition}/"
        for excluded in excludes:
            escaped = self._regex_literal(excluded)
            expression += f" & ~/(?s:.*){escaped}(?s:.*)/"
        name = f"STAG_TEXT_{len(self.terminals)}"
        self.terminals.append(f"{name}: {expression}")
        return name

    def format(self, value: Any, depth: int = 0) -> str:
        if depth > 64:
            raise ValueError("structural tag format nesting exceeds 64")
        value = self._object(value, "structural tag format")
        kind = value.get("type")
        if kind == "any_text":
            return self._any_text(value, [])
        if kind == "token":
            return self._boundary(value, "token format")
        if kind == "const_string":
            self._keys(value, {"type", "value"}, "const_string format")
            return self._literal(value.get("value"), "const_string value")
        if kind == "json_schema":
            return self._json(value, depth)
        if kind in {"sequence", "or"}:
            self._keys(value, {"type", "elements"}, f"{kind} format")
            elements = value.get("elements")
            if not isinstance(elements, list) or (kind == "or" and not elements):
                raise ValueError(
                    f"{kind} elements must be a non-empty list"
                    if kind == "or"
                    else "sequence elements must be a list"
                )
            children = [self.format(item, depth + 1) for item in elements]
            if not children:
                return '""'
            joiner = " | " if kind == "or" else " "
            return "(" + joiner.join(children) + ")"
        if kind == "tags_with_separator":
            self._keys(
                value,
                {"type", "tags", "separator", "at_least_one", "stop_after_first"},
                "tags_with_separator format",
            )
            tags = value.get("tags")
            separator = value.get("separator")
            at_least_one = value.get("at_least_one", False)
            stop_after_first = value.get("stop_after_first", False)
            if not isinstance(tags, list) or not tags:
                raise ValueError("tags_with_separator tags must be a non-empty list")
            if not isinstance(separator, str):
                raise ValueError("tags_with_separator separator must be a string")
            if type(at_least_one) is not bool or type(stop_after_first) is not bool:
                raise ValueError("tags_with_separator flags must be boolean")
            children = [self.format(item, depth + 1) for item in tags]
            choice = (
                children[0] if len(children) == 1 else "(" + " | ".join(children) + ")"
            )
            if stop_after_first:
                return f"({choice})" + ("" if at_least_one else "?")
            if not separator:
                return f"({choice})" + ("+" if at_least_one else "*")
            separator = self._literal(separator, "tags_with_separator separator")
            repeated = f"({choice}) ({separator} ({choice}))*"
            return f"({repeated})" + ("" if at_least_one else "?")
        if kind in {"optional", "plus", "star", "repeat"}:
            allowed = {"type", "content"} | (
                {"min", "max"} if kind == "repeat" else set()
            )
            self._keys(value, allowed, f"{kind} format")
            child = self.format(value.get("content"), depth + 1)
            if kind == "optional":
                return f"({child})?"
            if kind == "plus":
                return f"({child})+"
            if kind == "star":
                return f"({child})*"
            minimum = self._budget(value.get("min"), "repeat min")
            maximum = value.get("max")
            if type(maximum) is not int or maximum < -1 or maximum > 2_147_483_647:
                raise ValueError("repeat max must be -1 or an integer in [0, 2^31-1]")
            if maximum != -1 and maximum < minimum:
                raise ValueError("repeat max must be -1 or >= min")
            suffix = f"{{{minimum},}}" if maximum == -1 else f"{{{minimum},{maximum}}}"
            return f"({child}){suffix}"
        if kind == "tag":
            self._keys(value, {"type", "begin", "content", "end"}, "tag format")
            begin = self._boundary(value.get("begin"), "tag begin")
            end_value = value.get("end")
            ends = end_value if isinstance(end_value, list) else [end_value]
            if not ends:
                raise ValueError("tag end list must not be empty")
            end = (
                "(" + " | ".join(self._boundary(item, "tag end") for item in ends) + ")"
            )
            content = value.get("content")
            if isinstance(content, dict) and content.get("type") == "any_text":
                # Direct any_text in a tag dispatches at the first end marker.
                self._keys(
                    content,
                    {"type", "excludes", "max_tokens", "max_chars"},
                    "any_text format",
                )
                body = self._any_text(
                    content, [item for item in ends if isinstance(item, str) and item]
                )
            else:
                body = self.format(content, depth + 1)
            return f"({begin} {body} {end})"
        raise ValueError(f"unsupported modern structural tag format type: {kind!r}")

    def serialize(self, root: dict[str, Any]) -> str:
        self._keys(root, {"type", "format"}, "modern structural tag")
        if root.get("type") != "structural_tag":
            raise ValueError("modern structural tag root type must be structural_tag")
        expression = self.format(root.get("format"))
        lark = (
            "%llguidance {}\nstart: "
            + expression
            + "\n"
            + "\n".join(self.terminals)
            + "\n"
        )
        import llguidance

        return llguidance.LLMatcher.grammar_from_lark(lark)


def serialize_modern_structural_tag(
    source: str | dict[str, Any], *, disable_additional_properties: bool = False
) -> str | None:
    """Serialize a modern AST, or return None for the legacy trigger shape."""
    if isinstance(source, str):
        try:
            source = json.loads(source)
        except json.JSONDecodeError as error:
            raise ValueError("structural tag must be valid JSON") from error
    if not isinstance(source, dict):
        raise ValueError("structural tag must be an object")
    if "triggers" in source or "structures" in source:
        if "format" in source:
            raise ValueError("mixed legacy and modern structural tag shapes")
        return None
    if source.get("type") != "structural_tag" or "format" not in source:
        raise ValueError("invalid structural tag source")
    return _ModernStructuralTag(
        disable_additional_properties=disable_additional_properties
    ).serialize(source)
