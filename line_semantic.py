"""Plan contextual edits against entire OCR words and complete captions.

Offsets in the plan refer to the unmodified OCR text.  Linguistic validation
uses the canonical spelling and the existing rewrite policy.  Rendering never
receives a partial obscenity as an eligible word replacement.
"""
from __future__ import annotations

import json
import re

from censor_rewrite import _known_checker, _morph, run_local_model, validate_draft, propose_rewrite
from rewrite_policy import (
    _approved_fallback, _case_like, guarded_model_replacement, trusted_replacement,
    _noun_intent, _noun_inflected, _attack_intent, _attack_fallback,
    _is_blya_interjection, _partial_final_blya, _split_merged_token,
)
from russian_profanity import profanity_spans


# These are standalone speech acts, not literal actions.  Their meaning spans
# the complete utterance, so retaining the surrounding words would be wrong.
_EXCLAMATIONS = (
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
    (re.compile(r'(?<!\w)с\s*хуя\s*л[иь](?!\w)',re.I),'с какой стати'),
    (re.compile(r'(?<!\w)в\s+рот\s+(?:(?:его|её|ее|их|тебя|меня)\s+)?[её]б(?:ать|ись)(?!\w)',re.I),'ё-моё'),
    (re.compile(r'(?<!\w)[её]бать\s+копать(?!\w)',re.I),'вот это да'),
    (re.compile(r'(?<!\w)(?:высший|высочайший)\s+п[ие]здец(?!\w)',re.I),'полный кошмар'),
)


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
    if re.fullmatch(r'\s*блядь[!?….,]*\s*',local,re.I):
        return {'replacement':_case_like('блин',target),'basis':'interjection'}
    if re.fullmatch(r'\s*пизда[!?….,]*\s*',local,re.I):
        return {'replacement':_case_like('блин',target),'basis':'contextual_fallback'}
    morph = _morph()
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
        replacement = _case_like(choice['replacement'], str(target['word'].get('text', '')))
        output[i]['edits'].append({'start': target['start'], 'end': target['end'],
                                  'replacement': replacement, 'basis': choice['basis'],
                                  'targets': [target['word']]})

    for i, (canonical, targets) in enumerate(prepared):
        if not targets:
            continue
        group = _whole_exclamation(canonical, lines[i]['text'])
        if group:
            output[i]['edits'].append({'start': 0, 'end': len(lines[i]['text']),
                'replacement': group, 'basis': 'contextual_idiom',
                'targets': [target['word'] for target in targets]})
            continue
        covered=set()
        original=lines[i]['text']
        # A greeting and an addressed noun form a vocative utterance, not
        # adjective agreement. Restore the conventional comma before a
        # grammatical noun alternative.
        if len(targets)==1:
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
        for pattern,replacement in _EMBEDDED_IDIOMS:
            for match in pattern.finditer(original):
                matched=[target for target in targets if match.start()<=target['start'] and target['end']<=match.end()]
                if not matched or any(target['start'] in covered for target in matched):continue
                output[i]['edits'].append({'start':match.start(),'end':match.end(),
                    'replacement':_case_like(replacement,match.group()),'basis':'contextual_idiom',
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
                if _partial_final_blya(token):
                    output[i]['unresolved'].append(target['word'])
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
        if (result['unresolved'] and allow_model and not lines[i].get('uncertain',False)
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
                if whole.get('status')=='candidate':
                    replacement=whole['text']
                    result['edits']=[{'start':0,'end':len(lines[i]['text']),
                        'replacement':_case_like(replacement,lines[i]['text']),'basis':'contextual_full_line',
                        'targets':[target['word'] for target in prepared[i][1]]}]
                    result['unresolved']=[]
            except Exception:
                pass
        result['expected'] = apply_line_edits(lines[i], result['edits'])
    return output
