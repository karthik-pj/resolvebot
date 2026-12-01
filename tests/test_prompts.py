"""
Prompt wording for the final message (P1): gpt-oss on Groq sometimes addressed its final reply to a
made-up tool ("answer" / "json" / "JSON"). The prompt must not suggest those names, must list the
only valid tool names, must say the final message is not addressed to any tool, and must keep the
exact route / answer / citations structure that agent.parse_final() reads.
"""
import json
import re
from datetime import date

from app import tools
from app.agent import ROUTES, parse_final
from app.prompts import FINAL_ANSWER_NUDGE, SYSTEM_PROMPT, build_system_prompt

PROMPT = build_system_prompt(date(2026, 7, 1), "Test Customer")
TOOL_NAMES = [t["function"]["name"] for t in tools.TOOL_SCHEMAS]

# The structure block exactly as it was before P1 (must not change).
STRUCTURE = '''{"route": "answer" | "clarify" | "no_answer" | "out_of_scope",
  "answer": "<your reply to the customer>",
  "citations": [{"doc_id": "<doc_id>", "section": "<§x.y>"}]}
- citations: only paragraphs returned by search_policy that you actually used; [] if none.
- out_of_scope: no tools, citations [], answer = one polite line on what you can help with.'''


def test_prompt_renders_without_format_errors():
    assert "1 July 2026" in PROMPT and "2026-07-01" in PROMPT and "Test Customer" in PROMPT
    assert "{{" not in PROMPT and "}}" not in PROMPT


def test_no_wording_that_suggests_the_invalid_tool_names():
    for text in (PROMPT, FINAL_ANSWER_NUDGE):
        assert "json" not in text.lower(), "the final reply must not be described as JSON"
        assert not re.search(r'"?answer"?\s+tool', text, re.IGNORECASE), "no mention of an 'answer' tool"
        assert "OUTPUT FORMAT" not in text


def test_exactly_the_five_tool_names_are_listed():
    m = re.search(r"only these five tools exist:(.*?)\. Call tools only by these exact names", PROMPT, re.S)
    assert m, "the prompt must list the valid tools"
    listed = [n.strip() for n in m.group(1).replace("\n", " ").split(",")]
    assert listed == TOOL_NAMES == ["get_orders", "search_policy", "check_return_eligibility",
                                    "create_return_request", "create_support_ticket"]
    assert "Never address a\nmessage to any other name." in PROMPT


def test_final_message_is_not_addressed_to_any_tool():
    assert "write your final message to the customer as plain\ntext" in PROMPT
    assert "It is not addressed to any tool and it is not a tool call." in PROMPT
    assert "not addressed to any tool" in FINAL_ANSWER_NUDGE
    assert "finished using tools" in FINAL_ANSWER_NUDGE


def test_route_answer_citations_structure_is_unchanged():
    assert STRUCTURE in PROMPT
    listed_routes = re.search(r'"route": (.*?),\n', PROMPT).group(1)
    assert [r.strip().strip('"') for r in listed_routes.split("|")] == list(ROUTES)
    for key in ('"route"', '"answer"', '"citations"'):
        assert key in FINAL_ANSWER_NUDGE


def test_a_reply_in_the_documented_structure_still_parses():
    reply = json.dumps({"route": "answer", "answer": "You have 30 days.",
                        "citations": [{"doc_id": "returns_policy", "section": "§2.1"}]})
    assert parse_final(reply) == {"route": "answer", "answer": "You have 30 days.",
                                  "citations": [{"doc_id": "returns_policy", "section": "§2.1"}]}


def test_template_is_still_a_format_string():
    """build_system_prompt() uses str.format: placeholders present, braces escaped."""
    for placeholder in ("{today_text}", "{today_iso}", "{customer_name}"):
        assert placeholder in SYSTEM_PROMPT
