"""Lightweight dialogue summarization utilities for Project 2.

This file supports the executable demo. The notebook also includes a BERT2BERT
implementation path for GPU-based fine-tuning.
"""

import re

KEYWORDS = {
    'will': 3, 'should': 2, 'need': 2, 'needs': 2, 'deadline': 3, 'decision': 3,
    'decide': 3, 'decided': 3, 'update': 2, 'send': 2, 'call': 2, 'meeting': 2,
    'tomorrow': 2, 'today': 2, 'monday': 2, 'friday': 2, 'tuesday': 2, 'summary': 2,
    'summaries': 2, 'review': 2, 'arrange': 2, 'approve': 2, 'approved': 2, 'pilot': 2,
    'test': 2, 'add': 1, 'report': 1, 'help': 1, 'model': 1, 'users': 1, 'data': 1
}


def clean_text(text: str) -> str:
    return re.sub(r'\s+', ' ', str(text)).strip()


def tokenize(text: str):
    return re.findall(r"[a-z0-9']+", str(text).lower())


def split_turns(dialogue: str):
    return [line.strip() for line in str(dialogue).split('\n') if line.strip()]


def lead_summary(dialogue: str, max_turns: int = 2) -> str:
    turns = split_turns(dialogue)
    selected = turns[:max_turns]
    selected = [re.sub(r'^[^:]+:\s*', '', turn) for turn in selected]
    return clean_text(' '.join(selected))[:280]


def action_aware_summary(dialogue: str, max_sentences: int = 2) -> str:
    turns = split_turns(dialogue)
    scored_turns = []
    for i, turn in enumerate(turns):
        cleaned = re.sub(r'^[^:]+:\s*', '', turn)
        tokens = tokenize(cleaned)
        score = sum(KEYWORDS.get(token, 0) for token in tokens)
        score += 1.0 if i >= len(turns) - 2 else 0.2
        if '?' in turn:
            score -= 0.5
        scored_turns.append((score, i, cleaned))

    selected = sorted(scored_turns, key=lambda x: (-x[0], x[1]))[:max_sentences]
    selected = sorted(selected, key=lambda x: x[1])
    if not selected:
        return lead_summary(dialogue)

    summary = clean_text(' '.join(item[2] for item in selected))
    summary = re.sub(r'\bI will\b', 'The responsible person will', summary)
    summary = re.sub(r'\bwe should\b', 'the team should', summary, flags=re.I)
    return summary[:320]
