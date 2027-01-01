"""Heuristic profanity matching for Russian transcripts and OCR.

Recognition errors, novel spellings and context cannot be reliably resolved here.
This module is deliberately dependency-free and shared by both processing paths.
"""
import re
import unicodedata
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache

PROFANITY_LEVELS = ('standard', 'extended')
_level = ContextVar('profanity_level', default='standard')


def profanity_level(value):
    return value if value in PROFANITY_LEVELS else 'standard'


@contextmanager
def use_profanity_level(value):
    """Keep independent jobs' language preferences isolated."""
    token = _level.set(profanity_level(value))
    try:
        yield
    finally:
        _level.reset(token)


_ROUGH = re.compile(
    r'^(?:сра(?:ть|л[аио]?|ли|нь)|ср(?:у|ешь|ет|ем|ете|ут|и|ите)|'
    r'насра(?:ть|л[аио]?|ли)|(?:за|об|вы|по)сра(?:ть(?:ся)?|л[аио]?(?:сь|ся)?)|'
    r'жоп(?:а|ы|е|у|ои|ою|ам|ами|ах)?|задниц(?:а|ы|е|у|еи|ами|ах)|'
    r'дерьм(?:о|а|у|е|ом)|срач(?:а|у|ем|е|и)?|сран(?:ыи|ая|ое|ые|ого|ои|ому|ым|ыми|ых|ую|ом)|хреновин(?:а|ы|е|у|ои|ам|ами|ах))$'
)

# Visual lookalikes, applied only to tokens containing Cyrillic to avoid
# turning ordinary English words into Cyrillic by accident.
_LOOKALIKES = str.maketrans({
    'a': 'а', 'b': 'в', 'c': 'с', 'e': 'е', 'h': 'н', 'i': 'и',
    'k': 'к', 'm': 'м', 'o': 'о', 'p': 'р', 't': 'т', 'x': 'х',
    'y': 'у', '0': 'о', '1': 'и', '3': 'з',
})
_TOKEN = re.compile(r"[\w\u0300-\u036f]+", re.UNICODE)
_CYRILLIC = re.compile(r'[а-яё]')
# A specifically requested vulgar compound.  Do not treat neutral medical
# vocabulary with the same beginning as profanity.
_VULGAR_SEMENO_COMPOUND = re.compile(
    r'^спермо(?:бак|глот|ед|жор|слив|приемник|жуй|лиз)'
    r'(?:а|у|ом|е|и|ы|ов|ам|ами|ах|ка|ки|ище)?$'
)
_VULGAR_COMPOUNDS = (
    (_VULGAR_SEMENO_COMPOUND, 6),
    (re.compile(r'^жопо(?:лиз|рук|голов|грыз|сос)\w*$'), 4),
    (re.compile(r'^срако(?:лиз|рук|голов)\w*$'), 5),
    (re.compile(r'^дроче(?:гон|дроч)\w*$'), 5),
)
_SHORT_YOB = re.compile(r'^(?:раз|под|на|за|вы|пере|про|от|об|с|у|до|при)ъ?еб$')
_UNAMBIGUOUS = re.compile(r'пизд|пезд|пизж|пезж|хуй|бляд|блят|залуп|пидор|пидар|гандон|гондон|долб[оа]еб|мудоеб')
# Common non-profane words which contain short ambiguous stems.
_SAFE = re.compile(r'^(?:хлеб\w*|неб\w*|колеб\w*|тереб\w*|(?:у|по)?потреб\w*|жереб\w*|'
                   r'ребен\w*|ребят\w*|сереб\w*|ебонит\w*|скреб\w*|греб\w*|погреб\w*|жреб\w*|истреб\w*|'
                   r'чебураш\w*|(?:под|пере|за|по|при|рас|от|до)?страху\w*|'
                   r'херсон\w*|херувим\w*|мандат\w*|мандари\w*|мандал\w*|мандолин\w*|мандель\w*|'
                   r'сучок|сучков\w*|сукно\w*|суку?лент\w*|хулиган\w*|педикюр\w*)$')
# Match roots within longer compounds, but do not match an arbitrary «еб» or
# «хер» substring, which would censor many neutral Russian words.
_RU = re.compile(
    r'(?:^выеб[а-я]*$|хуй|ху[еяиюй]|пизд|пезд|пизж|пезж|бляд|блят|(?:у|вы|за|под|от|с)ъ?ебок|'
    r'еб(?:а+т|ал|ан|ар|аш|ав|ош|ос|обо|ешь|ет|ете|ем|ит|ил|ись|ист|ище|уч|ут|н(?:ешь|ет|ем|ете|ут|усь|итесь|ул|у)|к|л|у|и|ы|ен)|^ебя$|(?:на|про|объ|разъ)ебщи[кц]|'
    r'долб[оа]еб|мудоеб|херо(?:грыз|плет|сос)|хрено(?:грыз|плет)|'
    r'херн[яеюи]|херов|херотень|^нахера$|^похер(?:ить|ил[аио]?|или|ю|ишь|ит|им|ите|ят)$|мудак|мудач|мудил|мудозвон|^муд(?:ень|ня|ню|нем|не|ни|ней|ням|нями|нях)$|гандон|гондон|манд[аыоуе]|шлюх|пидор|пидар|пидр|педик|педераст|пидераст|залуп|'
    r'охрен(?:ел|ев|еет|еть)|обосра|'
    r'^(?:по|от|за|вы|пере)?трах(?:ну(?:ть(?:ся)?|л(?:ся|ась|ось|ись|а|и|о)?)|н(?:у|ешь|ет|ем|ете|ут|и|ите)(?:сь|ся|тесь)?)$|'
    r'сука|суки|суку|сукой|сукам|сукин|сучар|сучк|'
    r'г[оа]вн|говен|говни|говнюк)'
)
# Common transliterations are handled independently; these are deliberately
# narrow to limit false positives in ordinary English text.
_LATIN = re.compile(r'(?:pizd|pizde|blyad|blyat|khuy|khui|huy|hui|'
                    r'ebat|ebash|yebat|yobann|yeban|mudak|gandon)')


def normalize_token(token: str) -> str:
    """Normalize case, Unicode and common mixed-script substitutions."""
    token = ''.join(c for c in unicodedata.normalize('NFKD', token).casefold() if not unicodedata.combining(c))
    if _CYRILLIC.search(token):
        token = token.translate(_LOOKALIKES)
    return token


def _unambiguous_hits(token: str):
    # «употреблять» contains the letters «блять» across a neutral root.
    # Ignore only that occurrence, not a second obscene root appended later.
    benign = token.find('потребля')
    for hit in _UNAMBIGUOUS.finditer(token):
        if hit.group() == 'блят' and benign >= 0 and hit.start() == benign + 5:
            continue
        yield hit


def _safe_token(token: str) -> bool:
    return bool(_SAFE.fullmatch(token)) and next(_unambiguous_hits(token),None) is None


_QUESTION_FORMS = re.compile(r'^хул{1,2}[ие]$|^хуль$|^хуля$')
_ELONGATED_BLYA = re.compile(r'^б+л+я+(?:т+ь+|д+ь+)?$')
_EMPHATIC_ROOTS = (
    ('ебать', re.compile(r'е+б+а+т+ь+')),
    ('бля', re.compile(r'б+л+я+')),
    ('блять', re.compile(r'б+л+я+т+ь+')),
    ('блядь', re.compile(r'б+л+я+д+ь+')),
    ('пиздец', re.compile(r'п+и+з+д+е+ц+')),
    ('нахуя', re.compile(r'н+а+х+у+я+')),
    ('похуй', re.compile(r'п+о+х+у+и+')),
    ('выебать', re.compile(r'в+ы+е+б+а+т+ь+')),
    ('выебу', re.compile(r'в+ы+е+б+у+')),
) + tuple((form, re.compile(''.join(re.escape(char)+'+' for char in form))) for form in (
    'ебаться','ебусь','ебешься','ебется','ебемся','ебетесь','ебутся',
    'ебался','ебалась','ебались','ебись','ебитесь','ебал','ебала','ебали',
    'отъебись','отъебитесь','отъебался','отъебалась','доебался','доебалась',
    'заебался','заебалась','заебали','заебало','заебись','поебать',
    'ахуел','ахуела','ахуели','ахуею','ахуеешь','ахуеет','ахуеем','ахуеете','ахуеют',
    'охуел','охуела','охуели','охуею','охуеешь','охуеет','охуеем','охуеете','охуеют',
))


@lru_cache(maxsize=1)
def _eb_emphatic_index():
    """Index only complete verb forms, so repeated letters cannot invent roots."""
    adjective = ('ий','его','ему','им','ем','ая','ей','ую','ее','ие','их','ими','ею')
    direct = ('ать','у','ёшь','ёт','ём','ёте','ут','ал','ала','ало','али','и','ите',
              'я','ав','авши', *('ущ'+e for e in adjective), *('авш'+e for e in adjective))
    reflexive = ('аться','усь','ёшься','ётся','ёмся','ётесь','утся','ался','алась','алось',
                 'ались','ись','итесь','авшись', *('ущ'+e+'ся' for e in adjective),
                 *('авш'+e+'ся' for e in adjective))
    habitual = ('ываться','ываюсь','ываешься','ывается','ываемся','ываетесь','ываются',
                'ывался','ывалась','ывалось','ывались','ывайся','ывайтесь','ываясь','ывавшись',
                *('ывающ'+e+'ся' for e in adjective),*('ывавш'+e+'ся' for e in adjective))
    forms={'еб'+ending for ending in direct+reflexive}
    for stem, endings in (
        ('еблан', ('ить','ю','ишь','ит','им','ите','ят','ил','ила','ило','или','ь','ьте')),
        ('хуяр', ('ить','ю','ишь','ит','им','ите','ят','ил','ила','ило','или','ь','ьте')),
        ('хуяч', ('ить','у','ишь','ит','им','ите','ат','ил','ила','ило','или','ь','ьте')),
        ('ебаш', ('ить','у','ишь','ит','им','ите','ат','ил','ила','ило','или','ь','ьте')),
    ):
        forms.update(stem+ending for ending in endings)
    for prefix in ('по','вы','отъ','до','за','на','про','съ','разъ','у','въ','подъ','пере'):
        forms.update(prefix+'еб'+ending for ending in direct+reflexive+habitual)
    index={}
    exact=set()
    for form in sorted(forms):
        normalized=normalize_token(form)
        exact.add(normalized)
        collapsed=re.sub(r'(.)\1+',r'\1',normalized)
        index.setdefault(collapsed,[]).append(form)
    return exact,index


def complete_profanity_verb(token: str) -> bool:
    """Whole-word evidence for OCR segmentation, never a substring test."""
    value=normalize_token(token)
    return value in _eb_emphatic_index()[0] or bool(emphatic_profanity(value))


def emphatic_profanity(token: str) -> str | None:
    """Reduce only a complete known obscene expression with repeated letters.

    The source token and its geometry remain untouched. Repetition length is
    unrestricted, including several independently repeated characters.
    """
    value=normalize_token(token)
    if not re.search(r'(.)\1',value):return None
    # Ordinary spelling can already have adjacent vowels (ахуеете).
    # These are grammatical endings, not expressive lengthening.
    if any(value==canonical for canonical,_ in _EMPHATIC_ROOTS):return None
    for canonical,pattern in _EMPHATIC_ROOTS:
        if pattern.fullmatch(value):return canonical
    exact,index=_eb_emphatic_index()
    if value in exact:return None
    candidates=index.get(re.sub(r'(.)\1+',r'\1',value),[])
    # Do not confuse natural repeated letters with an elongated shorter form.
    if len(candidates)==1 and len(value)>len(normalize_token(candidates[0])):
        return candidates[0]
    return None
_HULYA_SUBJECTS = {'я','мы','ты','вы','он','она','оно','они'}
_HULA_PREPOSITIONS = {'о','об','обо','к','ко','по','при','в','во'}


def _is_hulya_question(following, has_previous: bool) -> bool:
    return normalize_token(following) in _HULYA_SUBJECTS if following else not has_previous


def is_elongated_blya(token: str) -> bool:
    """An entire emphatically stretched interjection, never a root substring."""
    normalized = normalize_token(token)
    return (normalized not in {'бля', 'блять', 'блядь'}
            and bool(_ELONGATED_BLYA.fullmatch(normalized)))


def literal_dog_noun(text: str, start: int, end: int) -> bool:
    """Limit the neutral animal sense to an explicit breeding/nursing clause."""
    if text[start:end].casefold()!='сука':
        return False
    return bool(re.match(
        r'\s+(?:ощенил[ао]сь\b|(?:кормит|кормила|выкармливает|выкормила|родила|принесла)'
        r'\s+(?:(?:своих|всех|двоих|троих|четверых|пятерых|шестерых|семерых|'
        r'двух|трёх|трех|четырёх|четырех|пять|шесть|семь|новорождённых|новорожденных|'
        r'маленьких|\d+)\s+){0,3}щен(?:ят|ков|ка)\b)',
        text[end:],re.I))


def _token_matches(text: str):
    """Do not mark the noun хула in an explicit prepositional construction."""
    previous=None
    for match in _TOKEN.finditer(text):
        token=normalize_token(match.group())
        if token=='сука' and literal_dog_noun(text,match.start(),match.end()):
            previous=match
            continue
        if (token=='хуле' and previous is not None
                and normalize_token(previous.group()) in _HULA_PREPOSITIONS
                and text[previous.end():match.start()].isspace()):
            previous=match
            continue
        if token=='хуля':
            # The gerund of «хулить» has the same spelling. A following
            # subject is strong evidence for the colloquial question.
            following=re.match(r'\s+([а-яё]+)\b',text[match.end():],re.I)
            if not _is_hulya_question(following.group(1) if following else None, previous is not None):
                previous=match
                continue
        yield match
        previous=match


def is_profanity(text: str) -> bool:
    """Return whether any word in text matches known profanity heuristics."""
    for match in _token_matches(text):
        token = normalize_token(match.group())
        if _safe_token(token):
            continue
        if _level.get() == 'extended' and _ROUGH.fullmatch(token):
            return True
        if _QUESTION_FORMS.fullmatch(token) or _SHORT_YOB.fullmatch(token) or emphatic_profanity(token) or is_elongated_blya(token):
            return True
        if any(pattern.fullmatch(token) for pattern,_ in _VULGAR_COMPOUNDS):
            return True
        if token in {'бля', 'блеать', 'лять', 'еб', 'епт', 'епта', 'иопт', 'иопта', 'ептыть', 'пох',
                     'хули', 'хер', 'хера', 'херу', 'хером', 'нахер',
                     'похер', 'нихера', 'хрен', 'нахрен', 'похрен'}:
            return True
        if _CYRILLIC.search(token):
            if _RU.search(token):
                return True
        elif _LATIN.search(token):
            return True
    return False


def find_profanity(text: str) -> list[str]:
    """Return matched surface forms in order (without altering the source)."""
    return [match.group() for match in _token_matches(text)
            if is_profanity(match.group())]



def profanity_spans(text: str):
    """Best-effort profanity spans, with offsets in the original OCR text."""
    spans=[]
    for match in _token_matches(text):
        token=match.group()
        normalized=normalize_token(token)
        if not is_profanity(token): continue
        if emphatic_profanity(token) or is_elongated_blya(token):
            spans.append((match.start(),match.end()));continue
        # Track normalization expansion and combining marks back to source offsets.
        mapped=[]
        for index,ch in enumerate(token):
            piece=unicodedata.normalize('NFKD',ch).casefold()
            mapped.extend([index for c in piece if not unicodedata.combining(c)])
        if len(mapped)!=len(normalized):
            spans.append((match.start(),match.end()));continue
        compound_prefix=next((length for pattern,length in _VULGAR_COMPOUNDS if pattern.fullmatch(normalized)),None)
        if compound_prefix:
            # Blur the coarse component and preserve the rest of the compound.
            spans.append((match.start()+mapped[0],match.start()+mapped[compound_prefix-1]+1))
            continue
        hits=list(_RU.finditer(normalized)) if _CYRILLIC.search(normalized) else list(_LATIN.finditer(normalized))
        # A known neutral prefix can be followed by a real profane root. Do
        # not mask false matches inside that prefix when the latter is found.
        hard=next(_unambiguous_hits(normalized),None)
        if hard and hard.start()>0 and _safe_token(normalized[:hard.start()]):
            hits=[hit for hit in hits if hit.start()>=hard.start()]
        if not hits:
            spans.append((match.start(),match.end()));continue
        starts=[]
        for hit in hits:
            start=hit.start()
            if hit.group().startswith(('ху','еб')):
                for prefix in ('пере','раз','рас','под','при','вы','за','на','по','ни','от','об','до','у','о','а','с'):
                    if start >= len(prefix) and normalized[start-len(prefix):start] == prefix:
                        start-=len(prefix);break
            starts.append(start)
        for i,hit in enumerate(hits):
            start=starts[i]
            end=starts[i+1] if i+1<len(hits) else len(normalized)
            if i+1<len(hits) and hit.group().startswith(('бляд','блят')):
                tail=normalized[hit.end():end]
                suffix=re.match(r'(?:ь|и|ей|ями|ям|ина|ство|ский)',tail)
                end=hit.end()+(len(suffix.group()) if suffix else 0)
            if end>start:
                src_start=mapped[start]
                src_end=mapped[end-1]+1
                while src_end<len(token) and unicodedata.combining(token[src_end]):src_end+=1
                spans.append((match.start()+src_start,match.start()+src_end))
    return spans


def profanity_span(text: str):
    """Return the first profanity span, or None."""
    spans=profanity_spans(text)
    return spans[0] if spans else None
