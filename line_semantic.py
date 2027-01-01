"""Plan contextual edits against entire OCR words and complete captions.

Offsets in the plan refer to the unmodified OCR text.  Linguistic validation
uses the canonical spelling and the existing rewrite policy.  Rendering never
receives a partial obscenity as an eligible word replacement.
"""
from __future__ import annotations

import json
import re

from censor_rewrite import _known_checker, _morph, run_local_model, validate_draft, propose_rewrite, validate_phrase_preservation
from rewrite_policy import (
    _approved_fallback, _case_like, guarded_model_replacement, trusted_replacement,
    _noun_intent, _noun_inflected, _attack_intent, _attack_fallback,
    _is_blya_interjection, _partial_final_blya, _split_merged_token, _discourse_contract, model_semantic_supported,
)
from russian_profanity import emphatic_profanity, literal_dog_noun, profanity_spans


# These are standalone speech acts, not literal actions.  Their meaning spans
# the complete utterance, so retaining the surrounding words would be wrong.
_EXCLAMATIONS = (
    # A stand-alone invitation can stay equally unspecific about the action.
    # Never apply this to a statement or discard an explicit object.
    (re.compile(r'\s*(?:[её]башим|хуярим|хуячим)\s*\?[!?…]*\s*', re.I), 'Погнали'),
    (re.compile(r'\s*(?:ну\s+)?(?:ч[её]|что)\s*,?\s+(?:[её]бан[её]м|[её]башим|хуярим|хуячим)\s*\?[!?…]*\s*', re.I),
     'Ну что, давай'),
    (re.compile(r'\s*в\s+рот\s+(?:(?:его|её|ее|их|тебя|меня)\s+)?[её]бать\s*[!?….,]*\s*', re.I),
     'Да что ж такое'),
    (re.compile(r'\s*[её]бать\s+копать\s*[!?….,]*\s*', re.I), 'Вот это да'),
    (re.compile(r'\s*[её]бать\s*ту\s*люсю\s*[!?….,]*\s*', re.I), 'Вот это да'),
    (re.compile(r'\s*[её]бан(?:ый|ный)\s+рот\s*[!?….,]*\s*', re.I), 'Ё-моё'),
    (re.compile(r'\s*[её]бан(?:ый|ный)\s+стыд\s*[!?….,]*\s*', re.I), 'Какой стыд'),
    (re.compile(r'\s*завали\s+[её]бал(?:о|ьник)\s*[!?….,]*\s*', re.I), 'Закрой рот'),
    (re.compile(r'\s*не\s+[её]би\s+мне\s+мозги\s*[!?….,]*\s*', re.I), 'Не морочь мне голову'),
    (re.compile(r'\s*не\s+[её]би\s+нам\s+мозги\s*[!?….,]*\s*', re.I), 'Не морочь нам голову'),
    (re.compile(r'\s*не\s+[её]би\s+(?:мозги|голову)\s*[!?….,]*\s*', re.I), 'Не морочь голову'),
    (re.compile(r'\s*не\s+[её]би\s+мне\s+голову\s*[!?….,]*\s*', re.I), 'Не морочь мне голову'),
    (re.compile(r'\s*не\s+[её]би\s+нам\s+голову\s*[!?….,]*\s*', re.I), 'Не морочь нам голову'),
)
_MOUTH_PAST = re.compile(r'(?<!\w)(?:в\s+рот\s+(?:(?P<before>его|её|ее|их|тебя|меня|это|вс[её]|такое)\s+)?(?P<verb>[её]бал(?:а|о|и)?)(?:\s+(?P<after>его|её|ее|их|тебя|меня|это|вс[её]|такое))?)(?!\w)',re.I)
_NEGATIVE_CACHE_LIMIT = 128
_NEGATIVE_RETRY_LIMIT = 2


def _cache_miss(proposal_cache,key):
    if not isinstance(proposal_cache,dict):
        return
    previous=proposal_cache.get(key,{})
    if key in proposal_cache or len(proposal_cache)<_NEGATIVE_CACHE_LIMIT:
        proposal_cache[key]={'valid_model_misses':previous.get('valid_model_misses',0)+1}


_EMBEDDED_IDIOMS=(
    (re.compile(r'(?<!\w)сукин\s+сын(?!\w)',re.I),'негодяй'),
    # In this construction the second word intensifies exhaustion.
    (re.compile(r'(?<!\w)за[её]банн?ая\s+нахуй(?!\w)',re.I),'очень уставшая'),
    (re.compile(r'(?<!\w)за[её]банн?ый\s+нахуй(?!\w)',re.I),'очень уставший'),
    (re.compile(r'(?<!\w)за[её]банн?ые\s+нахуй(?!\w)',re.I),'очень уставшие'),
    (re.compile(r'(?<!\w)да\s+по[её]бать\s+мне(?!\w)',re.I),'да всё равно'),
    (re.compile(r'(?<!\w)п[ие]здец\s+нахуй(?!\w)',re.I),'полный кошмар'),
    (re.compile(r'(?<!\w)это\s+в\s+рот\s+ебал(?!\w)',re.I),'это оставил без внимания'),
    (re.compile(r'(?<!\w)это\s+в\s+рот\s+ебала(?!\w)',re.I),'это оставила без внимания'),
    (re.compile(r'(?<!\w)это\s+в\s+рот\s+ебали(?!\w)',re.I),'это оставили без внимания'),
    (re.compile(r'(?<!\w)мне\s+по[её]бать(?!\w)',re.I),'мне всё равно'),
    (re.compile(r'(?<!\w)ху[её]во(?!\w)',re.I),'плохо'),
    (re.compile(r'(?<!\w)нах(?:уй|уи|уя|ер|рен)\s+(?:надо|нужно)(?=\s*[!?….,;]*\s*$)',re.I),'зачем это нужно'),
    (re.compile(r'(?<!\w)я\s+ху[йи]\s+знает(?!\w)',re.I),'я не знаю'),
    (re.compile(r'(?<!\w)ху[йи]\s+знает(?!\w)',re.I),'кто знает'),
    (re.compile(r'(?<!\w)с\s*хуя\s*л[иь](?!\w)',re.I),'с какой стати'),
    (re.compile(r'(?<!\w)в\s+рот\s+(?:(?:его|её|ее|их|тебя|меня)\s+)?[её]б(?:ать|ись)(?!\w)',re.I),'ё-моё'),
    (re.compile(r'(?<!\w)[её]бать\s+копать(?!\w)',re.I),'вот это да'),
    (re.compile(r'(?<!\w)(?:высший|высочайший)\s+п[ие]здец(?!\w)',re.I),'полный кошмар'),
    (re.compile(r'(?<!\w)(?:в\s+)?смысле\s+наху[йи](?!\w)',re.I),'в смысле вообще'),
)

_CROSS_MOUTH_LEFT=re.compile(r'(?<!\w)в\s+рот(?:\s+(?:его|её|ее|их|тебя|меня))?\s*$',re.I)
_CROSS_MOUTH_RIGHT=re.compile(r'^\s*[её]б(?:ать|ись)(?!\w)(?=[!?….,\s]*$)',re.I)
_SURPRISE_IDIOM=re.compile(
    r'(?<!\w)(?P<verb>[её]+б+а+т+ь+)\s+мой\s+(?:рот|ху[йи])'
    r'(?:\s*[,—–]?\s*(?P<particle>н+а+х+у+[йи]+))?(?!\w)',re.I)
_VOWEL_RUN=re.compile(r'([аеёиоуыэюя])\1+',re.I)
_VOWEL=re.compile(r'[аеёиоуыэюя]',re.I)
_MAX_RENDERED_VOWELS=8
_CONTACT=re.compile(r'(?<!\w)(?P<first>хуй|хуем|хуём)\s+об\s+хуй(?!\w)',re.I)
_CONTACT_LEFT=re.compile(r'(?<!\w)(?P<first>хуй|хуем|хуём)\s*$',re.I)
_CONTACT_RIGHT=re.compile(r'^\s*об\s+(?P<contact>хуй)(?!\w)',re.I)
_DEGREE_LEFT=re.compile(r'(?<!\w)(?:высший|высочайший)\s*$',re.I)
_DEGREE_RIGHT=re.compile(r'^\s*п[ие]здец(?!\w)',re.I)
_SPEECH_SIMILE=re.compile(
    r'(?<!\w)(?P<verb>ору|ор[её](?:шь|т|м|те)|орут|орал[аио]?|кричу|кричишь|кричит|кричим|кричите|кричат|кричал[аио]?)'
    r'\s*как\s*(?P<epithet>[а-яё]+)(?!\w)',re.I)


def _contact_first(form,prefix):
    # A repeated bodily contact is deliberately softened to a nonsexual
    # repeated body part, preserving instrumental or nominal construction.
    if form.casefold().replace('ё','е')=='хуем' or re.search(
            r'\b(?:могу|можешь|может|можем|можете|могут)\s*(?:(?:только|тока|лишь|просто)\s*)?$',prefix,re.I):
        return 'лбом'
    return 'лоб'


def _adjacent_rows(left,right,*,degree=False):
    a,b=left.get('box'),right.get('box')
    if not a or not b or right.get('uncertain',False) or right.get('confidence',1)<.78:
        return False
    if left.get('uncertain',False) or left.get('confidence',1)<.78:
        # A low-confidence standalone adjective can still be established by
        # the exact lexical pair with a confident adjacent noun. No unknown
        # neighbouring source words are ever included under this exception.
        words=left.get('words',[])
        if (not degree or left.get('confidence',0)<.65 or len(words)!=1 or
                not words[0].get('geometry_complete') or not _DEGREE_LEFT.fullmatch(left['text'])):
            return False
    h1,h2=a[3]-a[1],b[3]-b[1]
    w1,w2=a[2]-a[0],b[2]-b[0]
    if min(h1,h2,w1,w2)<=0:return False
    gap=b[1]-a[3]
    overlap=max(0,min(a[2],b[2])-max(a[0],b[0]))
    return (.5<=h1/h2<=2 and -.35*min(h1,h2)<=gap<=1.2*max(h1,h2)
            and overlap>=.5*min(w1,w2))


def _span_words(line,start,end):
    words=[word for word in line['words'] if word['end']>start and word['start']<end]
    if (not words or any(word['start']<start or word['end']>end or word.get('obscene_phrase')
                         or word.get('geometry_complete') is False for word in words)):
        return None
    return words


def _stretch_replacement(replacement,source):
    """Restore emphasis after a replacement has passed lexical validation."""
    repeats=max((len(run[0]) for run in _VOWEL_RUN.finditer(source)),default=1)
    if repeats<2 or (repeats==2 and not emphatic_profanity(source)):
        return replacement
    first=re.search(r'[а-яё]+',replacement,re.I)
    vowels=list(_VOWEL.finditer(first[0])) if first else []
    if not vowels:return replacement
    # Ё marks the stressed vowel and should be elongated before an
    # unstressed reflexive ending such as -ся.
    vowel=next((v for v in vowels if v[0].casefold()=='ё'),vowels[-1])
    i=first.start()+vowel.start()
    return replacement[:i]+replacement[i]*min(repeats,_MAX_RENDERED_VOWELS)+replacement[i+1:]


def _mark_surprise(specs):
    selected=[_span_words(row,start,end) for row,start,end,_ in specs]
    if any(not words or words[0]['start']!=start or words[-1]['end']!=end
           for words,(_,start,end,_) in zip(selected,specs)):
        return False
    if not any(w.get('profane') for words in selected for w in words):
        return False
    basis='contextual_cross_line_exclamation' if len(specs)>1 else 'contextual_idiom'
    for words,(_,start,end,replacement) in zip(selected,specs):
        for word in words:
            word['profane']=True
            word['obscene_phrase']={'start':start,'end':end,'replacement':replacement,'basis':basis}
    return True


def _surprise_parts(match):
    tail=match.group('particle')
    lead=max((_stretch_replacement('ну',form) for form in (match.group('verb'),tail or '')),key=len)
    return lead,'ничего себе, блин' if tail else 'ничего себе'


def mark_cross_line_idioms(lines):
    """Mark coordinated intervals in adjacent, reliably read caption rows.

    Call before image target enumeration, so a non-profane fragment of the
    same speech act is not left committed while only the vulgar verb changes.
    An existing obscene-phrase span wins; unrelated rows are never joined.
    """
    for row in lines:
        text=row['text']
        for match in _SURPRISE_IDIOM.finditer(text):
            before=text[:match.start()].rstrip(' \t«"')
            after=text[match.end():].lstrip()
            # Only a self-contained exclamation may consume the body-part noun.
            if before and before[-1] not in ',.!?…:;—–':continue
            if after and after[0] not in ',.!?…:;—–»"':continue
            lead,reaction=_surprise_parts(match)
            _mark_surprise(((row,match.start(),match.end(),lead+' '+reaction),))
    for left,right in zip(lines,lines[1:]):
        # A top/bottom meme caption may deliberately surround the subject.
        # Join only the complete, distinctive exclamation on two verified rows.
        if all(not row.get('uncertain') and row.get('confidence',0)>=.78 for row in (left,right)):
            left_text,right_text=left['text'],right['text']
            joined=left_text+' '+right_text
            match=_SURPRISE_IDIOM.search(joined)
            if (match and match.start()<len(left_text)<match.end()-1 and not joined[:match.start()].strip()
                    and re.fullmatch(r'[!?….,\s]*(?::\d{2})?\s*',joined[match.end():])):
                lead,reaction=_surprise_parts(match)
                # Exclude an OCR timestamp fragment and preserve any punctuation
                # to the right of the exclamation in its original row.
                specs=((left,match.start(),len(left_text.rstrip()),lead),
                       (right,len(right_text)-len(right_text.lstrip()),match.end()-len(left_text)-1,reaction))
                if _mark_surprise(specs):continue
        degree=bool(_DEGREE_LEFT.search(left['text']) and _DEGREE_RIGHT.match(right['text']))
        if not _adjacent_rows(left,right,degree=degree):continue
        first=_CROSS_MOUTH_LEFT.search(left['text'])
        second=_CROSS_MOUTH_RIGHT.match(right['text'])
        if first and second:
            prefix=left['text'][:first.start()].rstrip()
            replacements=('—','ё-моё') if prefix and prefix[-1].isalnum() else ('да что ж','такое')
            basis='contextual_cross_line_idiom'
            specs=((left,first.start(),first.end(),replacements[0]),
                   (right,second.start(),second.end(),replacements[1]))
        else:
            first=_DEGREE_LEFT.search(left['text'])
            second=_DEGREE_RIGHT.match(right['text'])
            if first and second:
                # The existing full idiom has fixed adjective agreement.
                # Keep the same wording when the OCR separates the words.
                basis='contextual_cross_line_idiom'
                specs=((left,first.start(),first.end(),'полный'),(right,second.start(),second.end(),'кошмар'))
            else:
                first=_CONTACT_LEFT.search(left['text'])
                second=_CONTACT_RIGHT.match(right['text'])
                if not first or not second:continue
                basis='contextual_contact_euphemism'
                specs=((left,first.start('first'),first.end('first'),_contact_first(first.group('first'),left['text'][:first.start()])),
                       (right,second.start('contact'),second.end('contact'),'лоб'))
        selected=[_span_words(row,start,end) for row,start,end,_ in specs]
        if any(words is None for words in selected) or not any(word.get('profane') for words in selected for word in words):
            continue
        for (_,start,end,replacement),words in zip(specs,selected):
            for word in words:
                word['profane']=True
                word['obscene_phrase']={'start':start,'end':end,'replacement':replacement,'basis':basis}
    return lines


def _canonical_text(line):
    """Keep OCR offsets immutable while giving the linguistic model real words."""
    text = str(line.get('text', ''))
    parts = []
    targets = []
    previous = 0
    length = 0
    for word in sorted(line.get('words', []), key=lambda item: item['start']):
        start, end = int(word['start']), int(word['end'])
        if not previous <= start < end <= len(text):
            continue
        prefix = text[previous:start]
        # The OCR tokenizer holds separately aligned lexical spans, even
        # where CTC omitted a space. The semantic transcript restores those
        # boundaries without shifting source-coordinate edit intervals.
        if previous == start and start > 0 and text[start-1].isalnum() and text[start].isalnum():
            prefix = ' '
        original = text[start:end]
        if word.get('profane') and literal_dog_noun(text,start,end):
            word=dict(word,profane=False)
        canonical = original
        if not word.get('profane') and word.get('contextual_correction') in {'pronoun_particle','pronoun_visual_consensus'}:
            canonical=_case_like(str(word['normalized']),original)
        if not word.get('profane') and re.search(r'[A-Za-z]',original) and re.search(r'[А-Яа-яЁё]',original):
            # Only the semantic transcript is normalized; the renderer keeps
            # the original unedited glyphs and their coordinates.
            normalized=str(word.get('normalized') or '')
            from line_ocr import _OCR_VISUAL, _known_word
            if (normalized and re.fullmatch(r'[А-Яа-яЁё]+',normalized) and
                    original.casefold().translate(_OCR_VISUAL)==normalized.casefold() and _known_word(normalized)):
                canonical=_case_like(normalized,original)
        if word.get('profane'):
            canonical = str(word.get('normalized') or original)
            if (not word.get('contextual_correction') and re.fullmatch(r'[А-Яа-яЁё]+',original)
                    and profanity_spans(original)):
                canonical=original
            if not profanity_spans(canonical):
                canonical=original
            canonical=emphatic_profanity(canonical) or canonical
            canonical = _case_like(canonical,original)
        parts.extend((prefix,canonical))
        offset=length+len(prefix)
        if word.get('profane'):
            targets.append({'word':word,'start':start,'end':end,
                            'canonical':canonical,'canonical_start':offset})
        length=offset+len(canonical)
        previous=end
    parts.append(text[previous:])
    return ''.join(parts), targets


def _whole_exclamation(canonical, original):
    past = _MOUTH_PAST.search(canonical)
    if past and re.fullmatch(r'\s*(?:(?:я|ты|он|она|оно|мы|вы|они)\s+)?',canonical[:past.start()],re.I) and re.fullmatch(r'[!?….,\s]*',canonical[past.end():]):
        subject = (past.group('before') or past.group('after') or 'его').casefold()
        suffix = re.search(r'[!?….,]+\s*$',original)
        phrase = 'Да ну ' + subject
        return _case_like(phrase,original.rstrip('!?…., ')) + (suffix.group().strip() if suffix else '')
    for pattern, replacement in _EXCLAMATIONS:
        if pattern.fullmatch(canonical):
            suffix = re.search(r'[!?….,]+\s*$', original)
            return _case_like(replacement, original.rstrip('!?…., ')) + (suffix.group().strip() if suffix else '')
    return None


def _clean_choice(target, replacement):
    if not isinstance(replacement, str):
        return False
    checker = _known_checker()
    return bool(checker and not validate_draft(target, replacement, word_is_known=checker)
                and re.fullmatch(r'[А-Яа-яЁё]+(?:[ -][А-Яа-яЁё]+){0,3}', replacement.strip()))


def _known_contextual(local, full, target, local_start, full_start):
    """Prefer accepted feedback and the existing grammatical fallback."""
    for context in (local, full):
        approved = trusted_replacement(context, target)
        if approved and _clean_choice(target, approved['replacement']):
            return approved
    # Common expanded-level insults have a regular animate-noun paradigm.
    # Keep their case and number without invoking the language model.
    insult=re.fullmatch(r'дебил(ами|ам|ах|ов|ом|а|у|е|ы)?',target,re.I)
    if insult:
        replacement='болван'+(insult.group(1) or '')
        return {'replacement':_case_like(replacement,target),'basis':'contextual_fallback'}
    if re.fullmatch(r'\s*блядь[!?….,]*\s*',local,re.I):
        return {'replacement':_case_like('блин',target),'basis':'interjection'}
    if re.fullmatch(r'\s*пизда[!?….,]*\s*',local,re.I):
        return {'replacement':_case_like('блин',target),'basis':'contextual_fallback'}
    morph = _morph()
    local_contract=_discourse_contract(target.casefold().replace('ё','е'),local[:local_start],local[local_start+len(target):],morph)
    if (local_contract and local_contract[2] is not None
            and local_contract[0] in {'question_semantic_class','dismissal_semantic_class','emphasis_semantic_class'}
            and re.search(r'[а-яё]',local[:local_start]+local[local_start+len(target):],re.I)):
        replacement=_approved_fallback(local,target,local_start,morph)
        if replacement and _clean_choice(target,replacement):
            return {'replacement':_case_like(replacement,target),'basis':'contextual_fallback'}
    # Prefer the line's own complete nominal predicate (e.g. «я флексер»)
    # to an unrelated following line when distinguishing a filler from a noun.
    if _is_blya_interjection(target.casefold().replace('ё','е'),local[:local_start],local[local_start+len(target):],morph):
        replacement=_approved_fallback(local,target,local_start,morph)
        if replacement and _clean_choice(target,replacement):
            return {'replacement':_case_like(replacement,target),'basis':'contextual_fallback'}
    if _partial_final_blya(target):
        if _split_merged_token(target,morph):
            # The existing merged-token resolver is responsible for preserving
            # each clean source word; no model is needed for a terminal filler.
            return guarded_model_replacement(full,target,proposer=lambda *args: {'candidates':[]},allow_fallback=True)
        return None
    # Full sentences can span lines.  Try the whole caption before treating a
    # single word on its own as an exclamation.
    contexts = [(full, full_start), (local, local_start)] if full != local else [(local, local_start)]
    for context, start in contexts:
        replacement = _approved_fallback(context, target, start, morph)
        if replacement and _clean_choice(target, replacement):
            return {'replacement': _case_like(replacement, target), 'basis': 'contextual_fallback'}
    return None


def _batch_prompt(lines, tasks):
    data = {'caption_lines': lines, 'words': [{'id': task['id'], 'line': task['line'],
             'word': task['canonical'], 'offset': task['canonical_start']} for task in tasks]}
    return ('Ты редактор коротких русских мемов и стикеров. Для каждого слова из words '
            'подбери естественную нематерную замену по смыслу всей надписи. '
            'Сохрани действие, адресата, падеж, число, эмоцию и рифму. '
            'Остальной текст сохраняется. Замена — одно или до трёх обычных русских слов. '
            'Не повторяй соседние слова. Не придумывай подробности. '
            'Ответ — только JSON-объект, ключ id, значение массив из двух или трёх коротких вариантов. '
            'Первым дай самый естественный разговорный вариант. Если смысл неясен, массив пуст. Данные: '
            + json.dumps(data, ensure_ascii=False))


def _decode_batch(text, allowed):
    if not isinstance(text, str):
        return {}
    start, end = text.find('{'), text.rfind('}')
    if start < 0 or end < start:
        return {}
    try:
        answers = json.loads(text[start:end + 1])
    except (ValueError, TypeError):
        return {}
    if not isinstance(answers, dict):
        return {}
    result={}
    for key,value in answers.items():
        if key not in allowed:continue
        if not isinstance(value,(str,list)) or isinstance(value,list) and not all(isinstance(item,str) for item in value):
            continue
        options=[value] if isinstance(value,str) else value
        result[key]=[option.strip() for option in options[:3]
                     if isinstance(option,str) and option.strip()]
    return result


def _validate_model_choice(context, token, replacement):
    if not _clean_choice(token, replacement):
        return None
    # Reuse the production semantic class, agreement and lexical checks.
    def proposer(source, target):
        return {'candidates': [{'replacement': replacement, 'reasons': []}], 'reasons': []}
    return guarded_model_replacement(context, token, proposer=proposer, allow_fallback=True)


def apply_line_edits(line, edits):
    """Apply semantic intervals and restore OCR-identified word boundaries."""
    text = line['text']
    # The OCR tokenizer can correctly infer two words that the recognizer
    # wrote without a whitespace (e.g. "Тыебанутый"). A row renderer must
    # draw them separately, using the original word offsets as evidence.
    insertions = []
    words = sorted(line.get('words', []), key=lambda word: word['start'])
    for left, right in zip(words, words[1:]):
        boundary = left['end']
        if boundary != right['start'] or not 0 < boundary < len(text):
            continue
        if not (text[boundary-1].isalnum() and text[boundary].isalnum()):
            continue
        if any(edit['start'] < boundary < edit['end'] for edit in edits):
            continue
        if edits:
            insertions.append({'start': boundary, 'end': boundary, 'replacement': ' '})
    # For equal start positions replace the source word before inserting a
    # separator at its start, so offsets always refer to the unchanged OCR.
    corrections=[{'start':w['start'],'end':w['end'],'replacement':_case_like(w['normalized'],w['text'])} for w in words
                 if edits and w.get('contextual_correction') in {'pronoun_particle','pronoun_visual_consensus'} and not any(e['start']<w['end'] and e['end']>w['start'] for e in edits)]
    for edit in sorted([*edits, *insertions,*corrections], key=lambda item: (item['start'], item['end']), reverse=True):
        text = text[:edit['start']] + edit['replacement'] + text[edit['end']:]
    return text


def plan_edits(lines, *, runner=run_local_model, proposal_cache=None, diagnostic=None,
               allow_model=True):
    """Plan all edits and the exact expected text for every line of an image."""
    mark_cross_line_idioms(lines)
    prepared = [_canonical_text(line) for line in lines]
    canonical_lines = [item[0] for item in prepared]
    # Keep meaningful caption lines, including a comparison or predicate far
    # from its subject.  UI timestamps and nonlinguistic noise aren't context.
    caption_indices = [i for i, text in enumerate(canonical_lines) if re.search(r'[А-Яа-яЁё]{2}', text)]
    offsets = {}
    caption_parts = []
    cursor = 0
    for i in caption_indices:
        offsets[i] = cursor
        caption_parts.append(canonical_lines[i])
        cursor += len(canonical_lines[i]) + 1
    full = ' '.join(caption_parts)
    output = [{'line': i, 'expected': str(line.get('text', '')), 'edits': [], 'unresolved': []}
              for i, line in enumerate(lines)]
    tasks = []
    unsupported_lines=set()
    used_nouns={}

    def add_edit(i, target, choice):
        lemma=None
        morph=_morph()
        token=target['canonical']
        replacement=choice['replacement']
        # A model occasionally echoes the same context word twice when
        # recovering a run of letters without spaces.
        if not re.search(r'\b(\w+)\s+\1\b',token,re.I):
            replacement=re.sub(r'\b([А-Яа-яЁё]+)(?:\s+\1)+\b',r'\1',replacement,flags=re.I)
            choice=dict(choice,replacement=replacement)
        noun=next((form for form in morph.parse(replacement) if form.tag.POS=='NOUN'),None)
        if noun and ' ' not in replacement:
            lemma=noun.normal_form
            previous=used_nouns.get(lemma)
            if previous and previous.casefold()!=token.casefold() and not token.casefold().startswith(previous.casefold()):
                start=target['canonical_start']
                context=canonical_lines[i]
                form=_noun_intent(token,context[:start],context[start+len(token):],morph)
                if form and form[0]=='insult':
                    preferred=tuple(x for x in ('балбес','дурак','болван','мерзавец','чудак')
                                    if x not in used_nouns and x!=lemma)
                    varied=_noun_inflected(form,context[:start],context[start+len(token):],morph,preferred)
                    if varied and _clean_choice(token,varied):
                        choice=dict(choice,replacement=varied)
                        lemma=next((f.normal_form for f in morph.parse(varied) if f.tag.POS=='NOUN'),lemma)
            used_nouns[lemma]=token
        source=str(target['word'].get('text',''))
        replacement = _case_like(_stretch_replacement(choice['replacement'],source),source)
        output[i]['edits'].append({'start': target['start'], 'end': target['end'],
                                  'replacement': replacement, 'basis': choice['basis'],
                                  'targets': [target['word']]})

    for i, (canonical, targets) in enumerate(prepared):
        if not targets:
            continue
        covered=set()
        original=lines[i]['text']
        # A stack of interjections can end in an adjective whose noun starts
        # the next line. Keep the sentence together instead of inflecting
        # each expletive as an independent noun or adjective.
        if (re.fullmatch(r'\s*(?:сука|бля(?:дь|ть))\s+(?:сука|бля(?:дь|ть))\s+ебанн?ый\s*',canonical,re.I)
                and re.match(r'\s*п[ие]здец\b',full[offsets.get(i,0)+len(canonical):],re.I)):
            output[i]['edits'].append({'start':0,'end':len(original),
                'replacement':_case_like('блин ну это',original),'basis':'contextual_idiom',
                'targets':[target['word'] for target in targets]})
            continue
        # A sexual request can span several individually ordinary words.
        # The OCR stage marks the exact source interval and the shared
        # renderer replaces the whole utterance while preserving its context.
        for target in targets:
            phrase=target['word'].get('obscene_phrase')
            if not phrase or target['start'] in covered:
                continue
            start,end=phrase['start'],phrase['end']
            matching=[item for item in targets if start<=item['start'] and item['end']<=end]
            if not matching:
                continue
            output[i]['edits'].append({'start':start,'end':end,
                'replacement':_case_like(phrase['replacement'],original[start:end]),
                'basis':phrase.get('basis','contextual_obscene_phrase'),'targets':[item['word'] for item in matching]})
            covered.update(item['start'] for item in matching)
        group = _whole_exclamation(canonical, original) if not covered else None
        if group:
            output[i]['edits'].append({'start': 0, 'end': len(lines[i]['text']),
                'replacement': group, 'basis': 'contextual_idiom',
                'targets': [target['word'] for target in targets]})
            continue
        # A greeting and an addressed noun form a vocative utterance, not
        # adjective agreement. Restore the conventional comma before a
        # grammatical noun alternative.
        if len(targets)==1 and not covered:
            target=targets[0];offset=target['canonical_start'];before=canonical[:offset]
            if re.fullmatch(r'\s*(?:здаро(?:ва|во)|дарова|здоров(?:а|о)|привет|приветствую|здравствуйте|салют|добрый день|доброе утро)\s*[,!]?',before.strip(),re.I):
                noun=_noun_intent(target['canonical'],'',canonical[offset+len(target['canonical']):],_morph())
                if noun and noun[0]=='insult':
                    greeting=before.rstrip(' ,!')+', '
                    replacement=_noun_inflected(noun,greeting,canonical[offset+len(target['canonical']):],_morph())
                    if replacement and _clean_choice(target['canonical'],replacement):
                        phrase=greeting+_case_like(replacement,target['canonical'])+canonical[offset+len(target['canonical']):]
                        output[i]['edits'].append({'start':0,'end':len(original),'replacement':_case_like(phrase,original),'basis':'contextual_vocative','targets':[target['word']]})
                        continue
        for match in _CONTACT.finditer(original):
            matched=[target for target in targets if match.start()<=target['start'] and target['end']<=match.end()]
            if len(matched)!=2 or any(target['start'] in covered for target in matched):continue
            replacement=_contact_first(match.group('first'),original[:match.start()])+' об лоб'
            output[i]['edits'].append({'start':match.start(),'end':match.end(),
                'replacement':_case_like(replacement,match.group()),'basis':'contextual_contact_euphemism',
                'targets':[target['word'] for target in matched]})
            covered.update(target['start'] for target in matched)
        for match in _SPEECH_SIMILE.finditer(original):
            # A crude nominal comparison after a verb of shouting conveys
            # intensity, not an insult directed at somebody. The spelling
            # of OCR whitespace is immaterial, but only a complete detected
            # profane nominal/adjectival comparison may be rewritten.
            epithet=match.group('epithet')
            if not profanity_spans(epithet) or not any(p.tag.POS in {'NOUN','ADJF','ADJS'} for p in _morph().parse(epithet)):
                continue
            matched=[target for target in targets if match.start()<=target['start'] and target['end']<=match.end()]
            if (len(matched)!=1 or matched[0]['start'] in covered or matched[0]['end']!=match.end() or
                    not matched[0]['start']<=match.start('epithet')<matched[0]['end']):continue
            replacement=match.group('verb')+' во весь голос'
            output[i]['edits'].append({'start':match.start(),'end':match.end(),
                'replacement':_case_like(replacement,match.group()),'basis':'contextual_intensity_simile',
                'targets':[matched[0]['word']]})
            covered.add(matched[0]['start'])
        for pattern,replacement in _EMBEDDED_IDIOMS:
            for match in pattern.finditer(original):
                matched=[target for target in targets if match.start()<=target['start'] and target['end']<=match.end()]
                if not matched or any(target['start'] in covered for target in matched):continue
                chosen=replacement
                if (match.group().casefold()=='это в рот ебал' and i in offsets
                    and re.search(r'\bя\s+вс[её]\s*$',full[:offsets[i]+match.start()],re.I)):
                    chosen='это терпеть не могу'
                output[i]['edits'].append({'start':match.start(),'end':match.end(),
                    'replacement':_case_like(chosen,match.group()),'basis':'contextual_idiom',
                    'targets':[target['word'] for target in matched]})
                covered.update(target['start'] for target in matched)
        for match in _MOUTH_PAST.finditer(original):
            matched=[target for target in targets if match.start()<=target['start'] and target['end']<=match.end()]
            if not matched or any(target['start'] in covered for target in matched):
                continue
            subject=(match.group('before') or match.group('after') or 'это').casefold()
            replacement='забил'+match.group('verb').casefold()[4:]+' на '+subject
            output[i]['edits'].append({'start':match.start(),'end':match.end(),
                'replacement':_case_like(replacement,match.group()),'basis':'contextual_idiom',
                'targets':[target['word'] for target in matched]})
            covered.update(target['start'] for target in matched)
        for target in targets:
            if target['start'] in covered:continue
            prefix=canonical[:target['canonical_start']]
            if len(targets)==1 and re.fullmatch(r'\s*(?:предупреждаю|учти|смотри)\s*',prefix,re.I):
                attack=_attack_intent(canonical,target['canonical'],target['canonical_start'],_morph())
                if attack:
                    replacement=_attack_fallback(attack,_morph())
                    if replacement and _clean_choice(target['canonical'],replacement):
                        phrase=prefix.rstrip()+', '+_case_like(replacement,target['canonical'])+canonical[target['canonical_start']+len(target['canonical']):]
                        output[i]['edits'].append({'start':0,'end':len(original),'replacement':_case_like(phrase,original),
                            'basis':'contextual_full_line','targets':[target['word']]})
                        continue
            context = full if i in offsets else canonical
            offset = offsets.get(i, 0) + target['canonical_start']
            token = target['canonical']
            key = (context, token, offset)
            cached = proposal_cache.get(key) if isinstance(proposal_cache,dict) else None
            choice = cached if cached and 'replacement' in cached else None
            if cached and cached.get('valid_model_misses',0)>=_NEGATIVE_RETRY_LIMIT:
                output[i]['unresolved'].append(target['word'])
                if diagnostic:
                    diagnostic({'stage':'semantic_batch','outcome':'cached_hold','reason':'valid_candidate_limit'})
                continue
            if not choice:
                choice = _known_contextual(canonical, context, token, target['canonical_start'], offset)
            if choice:
                add_edit(i, target, choice)
                if isinstance(proposal_cache, dict):
                    proposal_cache[key] = choice
            else:
                if (_partial_final_blya(token)
                    or not model_semantic_supported(context,token,offset,_morph())):
                    output[i]['unresolved'].append(target['word'])
                    unsupported_lines.add(i)
                    if diagnostic:
                        diagnostic({'stage':'semantic_batch','outcome':'held','reason':'unverified_semantics'})
                else:
                    tasks.append(dict(target, id=str(len(tasks) + 1), line=i, context=context, key=key))

    for base in range(0, len(tasks), 3):
        chunk = tasks[base:base + 3]
        answers = {}
        if allow_model:
            try:
                result = runner(_batch_prompt(canonical_lines, chunk), timeout=90)
                answers = _decode_batch(result.get('text'), {x['id'] for x in chunk})
                if diagnostic:
                    diagnostic({'stage': 'semantic_batch', 'requested': len(chunk),
                                'received': len(answers), 'seconds': result.get('seconds')})
            except Exception as exc:
                if diagnostic:
                    diagnostic({'stage': 'semantic_batch', 'requested': len(chunk), 'received': 0,
                                'reason': type(exc).__name__})
        for task in chunk:
            i = task['line']
            choice = next((accepted for option in answers.get(task['id'],[])
                           if (accepted:=_validate_model_choice(task['context'],task['canonical'],option))),None)
            if choice:
                add_edit(i, task, choice)
                if isinstance(proposal_cache, dict):
                    proposal_cache[task['key']] = choice
            else:
                output[i]['unresolved'].append(task['word'])
                # Explicit valid model responses (including an empty array)
                # can be remembered in this job. Transport errors and invalid
                # JSON cannot suppress a later successful attempt.
                if task['id'] in answers:
                    _cache_miss(proposal_cache,task['key'])

    for i,result in enumerate(output):
        if (result['unresolved'] and allow_model and i not in unsupported_lines and not lines[i].get('uncertain',False)
                and len(canonical_lines[i])<180 and len(prepared[i][1])>=2
                and not any(_partial_final_blya(str(w.get('normalized') or w['text'])) for w in result['unresolved'])):
            key=('whole_line',canonical_lines[i],full[:500])
            cached=proposal_cache.get(key) if isinstance(proposal_cache,dict) else None
            try:
                if cached and cached.get('valid_model_misses',0)>=_NEGATIVE_RETRY_LIMIT:
                    whole={}
                elif cached and 'whole_text' in cached:
                    whole={'status':'candidate','text':cached['whole_text']}
                else:
                    whole=propose_rewrite(canonical_lines[i],scene=full[:500],runner=runner,timeout=45)
                    if isinstance(proposal_cache,dict) and whole.get('status')=='candidate':
                        proposal_cache[key]={'whole_text':whole['text']}
                    elif whole.get('status')=='hold' and whole.get('text'):
                        _cache_miss(proposal_cache,key)
                if whole.get('status')=='candidate' and not validate_phrase_preservation(canonical_lines[i],whole['text']):
                    replacement=whole['text']
                    result['edits']=[{'start':0,'end':len(lines[i]['text']),
                        'replacement':_case_like(replacement,lines[i]['text']),'basis':'contextual_full_line',
                        'targets':[target['word'] for target in prepared[i][1]]}]
                    result['unresolved']=[]
            except Exception:
                pass
        result['expected'] = apply_line_edits(lines[i], result['edits'])
    return output
