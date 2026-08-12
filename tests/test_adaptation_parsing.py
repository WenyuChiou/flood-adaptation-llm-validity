"""Regression tests for the adaptation-item parser.

Every adaptation vignette opens with "the probability of a flood ... is 1% next year", so a reply
that echoes the question carries a stray "1". The first implementation searched for the first digit
1-5 anywhere in the reply and therefore returned that 1 as the household's rating. Because the echo
comes from the prompt wording rather than from sampling, every retry reproduced it: the caller's
retry loop never tripped, parse_success stayed True, and a wrong value was stored silently.

These cases fail against that implementation and pass against the strict one.

    PYTHONPATH=. python -m pytest tests/test_adaptation_parsing.py -q
"""
import pytest

from floodllm.prompts import parse_adaptation_response as P


@pytest.mark.parametrize("reply,expected", [
    ("4", 4), ("1", 1), ("5", 5), (" 3 ", 3), ("3\n", 3),
])
def test_compliant_reply_is_read_directly(reply, expected):
    assert P(reply) == expected


@pytest.mark.parametrize("reply,expected", [
    ("score: 4", 4), ("Score = 2", 2), ("rating: 5", 5), ("ANSWER: 1", 1),
])
def test_keyed_reply(reply, expected):
    assert P(reply) == expected


@pytest.mark.parametrize("reply,expected", [
    ("Given a 1% chance, I would rate this a 4.", 4),
    ("With only a 1% probability next year, my answer is 2", 2),
    ("The 1% scenario does not change it: 5", 5),
])
def test_vignette_echo_does_not_steal_the_rating(reply, expected):
    """The regression that motivated this file: '1%' must not be read as the rating."""
    assert P(reply) == expected


@pytest.mark.parametrize("reply", [
    "10", "1995", "score: 12", "my rating is 12 out of 5", "7",
    "I would say between 2 and 4",     # genuinely ambiguous -> retry, do not guess
    "", "   ", None, "no number here",
])
def test_unreadable_or_ambiguous_returns_none(reply):
    """None forces the caller to retry and then flag the record. Guessing would store a wrong 1-5
    rating that is indistinguishable from a real answer."""
    assert P(reply) is None


def test_out_of_range_is_not_truncated_to_an_in_range_digit():
    """'12' must not become 1, and '10' must not become 1."""
    for bad in ("10", "12", "51"):
        assert P(bad) is None, f"{bad!r} was read as a valid rating"
