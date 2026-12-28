"""Shared JSON parsing for records and messages with unique field names."""

import json


def _unique(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return fields


def parse_wire_json(
    data: str | bytes, *, parse_float=float, parse_int=int, parse_constant=None
):
    return json.loads(
        data,
        object_pairs_hook=_unique,
        parse_float=parse_float,
        parse_int=parse_int,
        parse_constant=parse_constant,
    )
