"""Contextual, non-explicit alternatives for sexual requests in captions.

These are utterance rules, not a blacklist of anatomical or medical words.
Offsets always refer to the unchanged OCR line.
"""
from dataclasses import dataclass
import re


@dataclass(frozen=True)
class ObsceneEdit:
    start: int
    end: int
    replacement: str


_PHOTO = re.compile(
    r'\b(?P<verb>скинь|кинь|пришли|покажи|отправь|сфотка[йи]|да[йи])'
    r'(?P<between>(?:\s+(?:мне|нам|ему|ей|им|свои|свою|твои|пожалуйста|уже)){0,3})'
    r'\s+(?:сиськ[иу]|нюдсы?|дикпик[и]?|гол(?:ые|ую|ый)\s+(?:фот\w*|грудь))\b', re.I)
_PROPOSITION = re.compile(r'\b(?P<verb>трахни(?:те)?|оттрахай(?:те)?|вы[её]б(?:ни|и)(?:те)?|от[её]би(?:те)?)\s*(?P<person>меня|нас|е[ёе]|его|их|тебя|вас)'
                          r'(?:\s*в\s*(?P<destination>жопу|попку|попу|задницу))?\b', re.I)
_INVITE = re.compile(
    r'\b(?P<act>трах(?:аться|аца|атся)|потрахаться)\s+(?P<suffix>будем|хочешь|хотите|дава[йи])\b'
    r'|\b(?P<prefix>дава[йи]|будем|хочешь|хотите)\s+(?:трахаться|трахаца|трахатся|потрахаться)\b', re.I)
_TOGETHER = re.compile(r'\b(?:потрахаемся|трахнемся|трахнёмся)\b', re.I)
_PURPOSE = re.compile(
    r'\b(?:еду|едем|едете|едут|ехал[аои]?|поехал[аои]?|ид[её]м|иду|идут|пошли|'
    r'пойд[её]м|собираюсь|собираемся|собираются|пришли)\s+(?:сюда\s+|туда\s+)?'
    r'(?P<act>(?:по)?трахаться)\b(?!\s+(?:с|со|над)\s)', re.I)
_SEXUAL_SARCASTIC = re.compile(r'\bпососи\s+(?:(?:мой|мои)\s+)?(?:ху[йиияе]|член|писюн)\b', re.I)
_EXCHANGE = re.compile(r'\bза\s+отсос\b(?=\s+(?:любо[йие]|отвечу|отвечать|вопрос|готов|сделаю|дам)\b)', re.I)
_EXCHANGE_END = re.compile(r'^\s*(за\s+отсос)\s*[!?….,]*\s*$', re.I)
_EXCHANGE_NEXT = re.compile(r'^\s*(?:любо[йие]|отвечу|отвечать|вопрос|готов|сделаю|дам)\b', re.I)
_SOLO = re.compile(r'^\s*(пососи)\s*[!?….,]*\s*$', re.I)


def phrase_edits(text: str, following: str = '') -> list[ObsceneEdit]:
    """Return disjoint edits. A neutral object/anatomical noun alone is not a target."""
    edits = []

    def add(match, replacement, group=0):
        start, end = match.span(group)
        if not any(start < prev.end and prev.start < end for prev in edits):
            edits.append(ObsceneEdit(start, end, replacement))

    for match in _PHOTO.finditer(text):
        between = re.sub(r'\bсвою\b', 'своё', match.group('between'), flags=re.I)
        add(match, match.group('verb') + between + ' фото')
    for match in _PROPOSITION.finditer(text):
        verb='обнимите' if match.group('verb').casefold().endswith('те') else 'обними'
        add(match, verb + ' ' + match.group('person') + (' крепко' if match.group('destination') else ''))
    for match in _INVITE.finditer(text):
        replacement = ('обниматься ' + match.group('suffix') if match.group('act')
                       else match.group('prefix') + ' обниматься')
        add(match, replacement)
    for match in _TOGETHER.finditer(text):
        add(match, 'обнимемся')
    for match in _PURPOSE.finditer(text):
        add(match, 'обниматься', 'act')
    for match in _SEXUAL_SARCASTIC.finditer(text):
        add(match, 'отстань')
    for match in _EXCHANGE.finditer(text):
        add(match, 'за улыбку')
    if _EXCHANGE_NEXT.match(following):
        match = _EXCHANGE_END.fullmatch(text)
        if match:
            add(match, 'за улыбку', 1)
    # A standalone sarcastic demand is unlike «пососи леденец». Avoid
    # assuming the latter is standalone if the object is on the next line.
    solo = _SOLO.fullmatch(text)
    if solo and not re.match(r'^\s*(?:леденец|конфет\w*|таблетк\w*|пастил\w*|соску|трубочк\w*)\b', following, re.I):
        add(solo, 'отстань', 1)
    return sorted(edits, key=lambda item: item.start)


def mark_obscene_lines(lines):
    """Annotate existing, completely aligned OCR words for shared rendering."""
    for i, line in enumerate(lines):
        text = str(line.get('text', ''))
        following = str(lines[i+1].get('text', '')) if i+1 < len(lines) else ''
        for edit in phrase_edits(text, following):
            words = [word for word in line['words'] if edit.start <= word['start'] and word['end'] <= edit.end]
            if not words or min(word['start'] for word in words) != edit.start or max(word['end'] for word in words) != edit.end:
                continue
            for word in words:
                word['profane'] = True
                word['obscene_phrase'] = {'start': edit.start, 'end': edit.end, 'replacement': edit.replacement}
