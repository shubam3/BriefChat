import re
from typing import List


def _tag_turn(turn: str) -> str:
    low = turn.lower()
    if "?" in turn:
        tag = "[Question]"
    elif any(x in low for x in ["thank", "thanks"]):
        tag = "[Thanks]"
    elif any(x in low for x in ["sorry", "apologize"]):
        tag = "[Apology]"
    elif any(x in low.split() for x in ["yes", "sure", "okay", "ok"]):
        tag = "[Agreement]"
    elif any(x in low.split() for x in ["no", "not", "can't", "cannot", "dont", "don't"]):
        tag = "[Disagreement]"
    elif any(x in low.split() for x in ["hi", "hello", "hey"]):
        tag = "[Greeting]"
    else:
        tag = "[Statement]"
    return f"{tag} {turn}"


def _clean_turn(turn: str) -> str:
    if ":" in turn:
        speaker, utt = turn.split(":", 1)
    else:
        speaker, utt = "", turn
    utt = re.sub(r"\b(uh|um|like|you know|hmm|yeah|okay)\b", "", utt, flags=re.I)
    utt = re.sub(r"\s+", " ", utt).strip()
    if speaker:
        speaker = speaker.strip()
        return f"{speaker}: {utt}" if utt else ""
    return utt


def preprocess_dialogue(dialogue: str, add_tags: bool = True) -> str:
    turns: List[str] = []
    for raw in dialogue.strip().split("\n"):
        raw = raw.strip()
        if not raw:
            continue
        cleaned = _clean_turn(raw)
        if not cleaned:
            continue
        turns.append(cleaned)
    if add_tags:
        turns = [_tag_turn(t) for t in turns]
    return "\n".join(turns)