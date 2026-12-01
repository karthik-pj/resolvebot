"""
confirmation.py - decides, in plain Python, whether a message is a CLEAR yes.

This is deliberately NOT left to the LLM: saving to the database must never
depend on the model's mood. TASK.pdf: a clear yes is e.g. "yes", "confirm",
"go ahead", "please do" - and nothing is saved "even if the customer says
'just do it'". So the rule is strict:

  * the message must contain a confirmation word or phrase:
      yes / yeah / yep / yup / ya / sure / ok / okay / confirm / confirmed / proceed,
      or the exact phrases "go ahead" / "please do"
  * every other word must be harmless filler ("please", "thanks", "create it" ...)
  * "do" is NOT a confirmation word on its own, so "do it", "just do it" and
    even "yes do it" are NOT a yes (the safe side: the proposal is dropped and
    the bot asks again).

  "yes"                         -> yes
  "Yes, go ahead."              -> yes
  "ok please do"                -> yes
  "just do it" / "do it"        -> NOT yes
  "yes but only the power bank" -> NOT yes (extra words = new details)
  "no" / "not now" / "wait"     -> NOT yes
"""
import re

CONFIRM_WORDS = {"yes", "yeah", "yep", "yup", "ya", "sure", "ok", "okay", "confirm", "confirmed",
                 "proceed"}
CONFIRM_PHRASES = {"go ahead": "goahead", "please do": "pleasedo"}   # joined into one token
FILLER = {"please", "it", "that", "thats", "s", "is", "fine", "correct", "right", "sounds", "good",
          "great", "thanks", "thank", "you", "and", "the", "now", "create", "open", "submit", "file"}
NEVER_YES = re.compile(r"\bdo\s+it\b")     # "do it" / "just do it" never authorise a write


def is_do_it(message: str) -> bool:
    """True for "do it" / "just do it" style replies. After a proposal these are a rejected
    confirmation: the agent answers with a fixed clarification and does NOT call the LLM."""
    text = " ".join(re.findall(r"[a-z]+", (message or "").lower().replace("'", "")))
    return bool(NEVER_YES.search(text))


def is_clear_yes(message: str) -> bool:
    text = " ".join(re.findall(r"[a-z]+", (message or "").lower().replace("'", "")))
    if not text or NEVER_YES.search(text):
        return False
    for phrase, token in CONFIRM_PHRASES.items():
        text = re.sub(rf"\b{phrase}\b", token, text)
    words = text.split()
    strong = CONFIRM_WORDS | set(CONFIRM_PHRASES.values())
    if len(words) > 8 or any(w not in strong | FILLER for w in words):
        return False
    return any(w in strong for w in words)


QUESTION_STARTS = {"can", "could", "may", "might", "is", "am", "are", "will", "would", "do", "does",
                   "did", "should", "how", "what", "when", "where", "which", "why", "whats", "if"}


def looks_like_question(message: str) -> bool:
    """'Can I return it?' -> True (answer + OFFER only).
    'Return the speaker, I changed my mind.' -> False (the customer asks us to DO it)."""
    text = (message or "").strip().lower()
    if text.endswith("?"):
        return True
    words = re.findall(r"[a-z]+", text.replace("'", ""))
    return bool(words) and words[0] in QUESTION_STARTS


# Words that show the customer actually GAVE a return reason (we never guess one).
REASON_WORDS = {
    "changed_mind": ["changed my mind", "change of mind", "changed mind", "don't want", "dont want",
                     "do not want", "don't need", "dont need", "no longer need", "don't like", "dont like",
                     "not needed", "not happy", "unwanted"],
    "defective": ["defect", "broken", "broke", "damaged", "damage", "faulty", "fault", "not working",
                  "doesn't work", "doesnt work", "stopped", "dead", "wrong item", "wrong product",
                  "cracked", "malfunction"],
}


def reason_stated(texts: list[str], reason: str) -> bool:
    """True if any of the customer's messages states this return reason."""
    joined = " ".join(t.lower() for t in texts)
    return any(w in joined for w in REASON_WORDS.get(reason, []))
