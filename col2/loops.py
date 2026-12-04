"""Mechanical loop detector for cut-off thinking. Amendment 2 item 12.

A reply whose thinking was cut off at the budget counts as a loop, not as lack of room, if in the last 60,000 characters
of its thinking, after every digit is replaced by '#', at most 20% of the non-empty lines are distinct.
Both cut-off replies of the 65,536-token budget check meet this: one lists 'It is Codeforces <id>? No.' through problem
numbers, the other repeats the same three lines 288 times.
"""
import re

TAIL_CHARS, MAX_UNIQUE_SHARE = 60000, 0.20


def unique_line_share(thinking):
    lines = [re.sub(r"\d", "#", l.strip()) for l in (thinking or "")[-TAIL_CHARS:].split("\n") if l.strip()]
    return len(set(lines)) / len(lines) if lines else 1.0


def is_loop(row):
    return bool(row.get("forced")) and unique_line_share(row.get("thinking", "")) <= MAX_UNIQUE_SHARE
