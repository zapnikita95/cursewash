"""Local, line-oriented OCR with complete source-word geometry.

The OCR text is kept verbatim. Each glyph and word refers to Python string
offsets in that text; a missing glyph box is explicitly represented rather
than silently extending a profanity mask into neighboring words.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import re
import sys
import threading
import unicodedata
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

from russian_profanity import (complete_profanity_verb, is_profanity, literal_dog_noun, normalize_token,
                               profanity_spans, _HULA_PREPOSITIONS, _is_hulya_question)


class LineOCRError(RuntimeError):
    """The local OCR engine could not provide a usable result."""


class LineOCRUnavailable(LineOCRError):
    """Required local model weights or Python dependencies are unavailable."""


ROOT = Path(__file__).resolve().parent
_PILOT = ROOT / 'tests' / 'scale_pilot_20261220'
_MODEL_FILES = {
    'detector': ('PP-OCRv6_det_small.onnx',
                 '090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f'),
    'cyrillic': ('cyrillic_PP-OCRv5_rec_mobile.onnx',
                 '90f761b4bfcce0c8c561c0cb5c887b0971d3ec01c32164bdf7374a35b0982711'),
    'eslav': ('eslav_PP-OCRv5_rec_mobile.onnx',
              '08705d6721849b1347d26187f15a5e362c431963a2a62bfff4feac578c489aab'),
}
_ENGINE_LOCK = threading.RLock()
_LOG = logging.getLogger(__name__)
_WORD = re.compile(r'[\w\u0300-\u036f]+', re.UNICODE)

# The obfuscated vowel may occur in multiple prefixed forms, but a real
# obscene verb ending is required. Never replace arbitrary «иб» in a word.
_VERB_ALIAS = re.compile(
    r'(?P<prefix>за|на|вы|про|пере|под|от|раз|об|съ|у|до|по)?'
    r'(?P<vowel>[иіїєэе])б(?P<ending>ався|авсь|алися|алася|атися|ати|ав|'
    r'ался|алась|алось|ались|аться|ать|ала|ало|али|ал|аный|аная|аное|аные|'
    r'ану|анул|анула|анули|ашу|ашишь|ашит|ашил|ошу|ошишь|ошит|ошил|'
    r'нуть|нулся|нулась|нулись|нусь|нешься|нется|нусь|нутся|у|ешь|ет|ут|ем|ете)'
)
_UKRAINIAN_ENDINGS = {
    'ався': 'ался', 'авсь': 'ался', 'алися': 'ались', 'алася': 'алась',
    'атися': 'аться', 'ати': 'ать', 'ав': 'ал',
}
_JOINED_FORMS = re.compile(
    r'(?:(?:(?:вз|в|за|на|вы|про|пере|под|от|раз|об|из|с|у|до|по)ъ?)?еб(?:ать(?:ся)?|'
    r'ал(?:ся|ась|ось|ись|а|о|и)?|ан(?:ый|ая|ое|ые|ого|ому|ым|ых)|'
    r'анул(?:ся|ась|ись|а|и)?|аш(?:у|ишь|ит|ил|ить)|ош(?:у|ишь|ит|ил|ить)|'
    r'н(?:уть(?:ся)?|ул(?:ся|ась|ись)?|ешься|ется|ут|усь)|у|ешь|ет|ут)|'
    r'долб[оа]еб(?:а|у|ом|ами|ы|ов|ам|ах|е)?|пизд(?:а|ец|ой|ы|е|у|ами|юк|атый|ить)|'
    r'п[ие]здюл(?:я|ей|и|ям|ями|ях)|[ао]хуительн(?:ый|ая|ое|ые|ого|ой|ому|ым|ыми|ых|ую|ом)|'
    r'бля(?:ть|дь|дина|динами|дей|дям|ди)|(?:на|по|ни|до|о)?ху(?:[йи]|я|е|ю|ев|[йи]ня|[йи]ни|[йи]не|евый|енно))'
)
_NO_JOIN = {'и', 'а', 'но', 'да', 'нет', 'ты', 'вы', 'мы', 'он', 'она', 'они',
            'я', 'мне', 'тебе', 'нас', 'вас', 'это', 'что', 'как', 'так', 'там',
            'здесь', 'его', 'ее', 'их', 'меня', 'тебя', 'бы', 'ли', 'же', 'не'}
_FUNCTION_WORDS = _NO_JOIN | {'ну', 'в', 'на', 'с', 'к', 'по', 'об', 'от', 'до',
                              'даже', 'мне', 'тебе', 'ему', 'ей', 'им', 'нам', 'вам', 'оно',
                              'все', 'кому', 'чему', 'как', 'какого',
                              'абсолютно', 'очень', 'просто', 'совсем'}
_ATTACHED_PREFIXES = {'на','по','до','за','под','с','в','об','от','пере','вы','раз','из','у','а','о',
                      'не','ни',
                      'одно','дву','двух','три','трех','много','мало','само','полу','взаимо','обще',
                      'сверх','ультра','супер','гипер','анти','псевдо'}
_SHORT_FUSED_TARGETS = {'бля','епт','епта','хер','хрен','лять','хули','хуле','хуль'}
# Reviewed conversational vocabulary missing from the morphological dictionary.
_SLANG_NOUN = re.compile(r'флексер(?:а|у|ом|е|ы|ов|ам|ами|ах)?$',re.I)
_FUSED_QUESTION_PRONOUN = re.compile(r'(ху(?:л{1,2}[ие]|ль))(я|ты|он|она|оно|мы|вы|они|мне|тебе|нам|вам)$',re.I)
_TRAILING_INTERJECTION = re.compile(r'([бд]ля(?:ть|дь)|бля)$',re.I)
_FUSED_SURPRISE_SUBJECT = re.compile(r'^(они|она|оно|мы|вы|ты|он|я)([ао]хуе)(ю|ешь|ет|ем|ете|ют)$', re.I)
_SURPRISE_AGREEMENT = {'я':'ю','ты':'ешь','он':'ет','она':'ет','оно':'ет','мы':'ем','вы':'ете','они':'ют'}
_FUSED_IMPERATIVE_OBJECT = re.compile(r'^((?:вы|от)еби)(меня|нас|его|ее|их)(?:(в)(жопу|попку|попу|задницу))?$', re.I)
_GEOGRAPHIC_NOUNS = {'заповедник','район','область','округ','край','город','парк','село',
                     'поселок','волость','уезд','залив','остров','архипелаг','полуостров',
                     'водохранилище','заказник','регион','кантон','провинция','губерния',
                     'острова','районы','парки','округа','города','села','заповедники'}
_TOPONYM_ENDING = re.compile(r'(?:ский|ская|ское|ские)$')
_ADJECTIVE_VISUAL_ROOT = re.compile(
    r'(?P<prefix>за|на|вы|про|пере|под|от|раз|об|съ|у|до|по)?'
    r'(?P<vowel>[её])д(?P<suffix>анн?(?:ый|ая|ое|ые|ого|ой|ому|ым|ую|ых|ыми|ен))$',
    re.I,
)
_ADJECTIVE_PREDICATES = {'я','ты','он','она','оно','мы','вы','они','это','такой','такая',
                         'какой','какая','совсем','просто','очень','ну','весь','вся'}
_OCR_VISUAL = str.maketrans({'a':'а','b':'в','c':'с','e':'е','h':'н','k':'к','m':'м',
                            'o':'о','p':'р','t':'т','x':'х','y':'у','0':'о','3':'з',
                            '6':'б','n':'п','u':'и','ү':'у'})
# Russian cursive П, з and д resemble Latin T, s and g. A Latin reading
# can only be relabelled with independent mixed-script OCR evidence.
_CURSIVE_VISUAL = dict(_OCR_VISUAL)
_CURSIVE_VISUAL.update(str.maketrans({'t':'п','s':'з','g':'д'}))
_NEGATED_IMPERATIVE = re.compile(r'не(?:[её]би(?:те|сь|тесь)?|п[ие]зди(?:те)?|[её]башь(?:те)?)$', re.I)
_NEUTRAL_PARTICLE_PRONOUN = re.compile(r'(же|ли|бы|ведь)(я|ты|он|она|оно|мы|вы|они)$', re.I)
_NEUTRAL_PREPOSITION_PRONOUN = re.compile(
    r'(?:(с)(ним|ней|ними|нами|вами|тобой|кем|чем|него|не[её]|них)|'
    r'(со)(мной|мною)|(к)(нему|ней|ним|тебе|нам|вам|кому)|(ко)(мне)|'
    r'(от|без|для|у|до|после|кроме)(меня|тебя|него|не[её]|них|нас|вас|кого|чего)|'
    r'(о|об|при)(н[её]м|ней|них|тебе|мне|нас|вас|ком|ч[её]м)|'
    r'(по)(нему|ней|ним|тебе|нам|вам|кому))$', re.I)
_MASKED_WORD = re.compile(r'(?<!\w)(?:бл[я*#@]+ть|еб[*#@]ть|х[*#@][йи]|п[*#@]зд\w*)(?!\w)', re.I)


@lru_cache(maxsize=1)
def _morphology():
    try:
        import pymorphy3
        return pymorphy3.MorphAnalyzer()
    except (ImportError, OSError):
        return None


@lru_cache(maxsize=8192)
def _known_word(text):
    analyzer = _morphology()
    return bool(_SLANG_NOUN.fullmatch(text) or (analyzer and analyzer.word_is_known(text.casefold())))


def _model_root() -> Path:
    configured = os.environ.get('CURSEWASH_RAPIDOCR_MODEL_DIR')
    if configured:
        return Path(configured).expanduser()
    default = ROOT / 'ocr-tools' / 'rapidocr'
    return default if default.is_dir() else _PILOT


def _vendor_root() -> Path:
    configured = (os.environ.get('CURSEWASH_RAPIDOCR_VENDOR_DIR') or
                  os.environ.get('CURSEWASH_RAPIDOCR_VENDOR'))
    if configured:
        return Path(configured).expanduser()
    default=ROOT/'vendor'
    return default if (default/'rapidocr').is_dir() else _PILOT/'vendor'


@lru_cache(maxsize=12)
def _verified(path: str, expected_hash: str, size: int, modified: int) -> bool:
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() == expected_hash


def _model_path(kind: str) -> Path:
    name, expected = _MODEL_FILES[kind]
    path = _model_root() / name
    if kind == 'detector' and not path.is_file() and not os.environ.get('CURSEWASH_RAPIDOCR_MODEL_DIR'):
        path = _vendor_root() / 'rapidocr' / 'models' / name
    if not path.is_file():
        raise LineOCRUnavailable(f'Missing local RapidOCR model: {name}')
    try:
        stat = path.stat()
        if not _verified(str(path), expected, stat.st_size, stat.st_mtime_ns):
            raise LineOCRUnavailable(f'Unexpected SHA-256 for local RapidOCR model: {name}')
    except OSError as exc:
        raise LineOCRUnavailable(f'Cannot read local RapidOCR model: {name}') from exc
    return path


def _rapidocr_module():
    try:
        import rapidocr
    except ImportError:
        vendor = _vendor_root()
        if not vendor.is_dir():
            raise LineOCRUnavailable('RapidOCR 3.10.0 is not installed')
        if str(vendor) not in sys.path:
            sys.path.insert(0, str(vendor))
        try:
            import rapidocr
        except ImportError as exc:
            raise LineOCRUnavailable('RapidOCR dependencies are unavailable') from exc
    # Resolving the lazy export here checks required dependencies.
    try:
        rapidocr.RapidOCR
    except ImportError as exc:
        raise LineOCRUnavailable('RapidOCR dependencies are unavailable') from exc
    return rapidocr


def is_available() -> bool:
    """Report availability without initializing ONNX sessions or downloading anything."""
    try:
        with _ENGINE_LOCK:
            _model_path('detector')
            _model_path('cyrillic')
            _rapidocr_module()
    except LineOCRError:
        return False
    return True


@lru_cache(maxsize=2)
def _engine(lang: str):
    rapid = _rapidocr_module()
    detector = _model_path('detector')
    recognizer = _model_path(lang)
    try:
        threads = max(1, int(os.environ.get('CURSEWASH_RAPIDOCR_THREADS', '4')))
    except ValueError as exc:
        raise LineOCRUnavailable('Invalid CURSEWASH_RAPIDOCR_THREADS') from exc
    # A local font prevents RapidOCR's visualization helper from fetching one.
    font = os.environ.get('CURSEWASH_RAPIDOCR_FONT')
    if not font:
        candidates = [Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts' / 'arial.ttf',
                      Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'),
                      Path('/System/Library/Fonts/Supplemental/Arial.ttf')]
        font = next((str(p) for p in candidates if p.is_file()), None)
    if not font or not Path(font).is_file():
        raise LineOCRUnavailable('Set CURSEWASH_RAPIDOCR_FONT to an existing local font')
    try:
        return rapid.RapidOCR(params={
            'Rec.lang_type': rapid.LangRec(lang),
            'Rec.ocr_version': rapid.OCRVersion.PPOCRV5,
            'Rec.model_type': rapid.ModelType.MOBILE,
            'Rec.model_path': str(recognizer),
            'Det.model_path': str(detector),
            'Global.use_cls': False,
            'Global.return_word_box': True,
            'Global.return_single_char_box': True,
            'Global.text_score': .25,
            'Global.log_level': 'error',
            'Global.font_path': str(font),
            'EngineConfig.onnxruntime.intra_op_num_threads': threads,
            'EngineConfig.onnxruntime.inter_op_num_threads': 1,
        })
    except Exception as exc:
        raise LineOCRUnavailable(f'Cannot initialize local RapidOCR {lang} engine') from exc


def _graphemes(text: str):
    """Non-whitespace graphemes with offsets into the original Python string."""
    items = []
    for i, char in enumerate(text):
        if unicodedata.combining(char) and items and items[-1][1] == i:
            start, _, previous = items[-1]
            items[-1] = (start, i + 1, previous + char)
        elif not char.isspace():
            items.append((i, i + 1, char))
    return items


def _key(text: str) -> str:
    return unicodedata.normalize('NFC', text).casefold().replace('ё', 'е')


def _polygon(points, width, height, sx=1.0, sy=1.0):
    try:
        raw = [[float(x) / sx, float(y) / sy] for x, y in points]
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    if len(raw) < 3 or not all(math.isfinite(v) for point in raw for v in point):
        return None
    return [[max(0., min(width, x)), max(0., min(height, y))] for x, y in raw]


def _bounds(polygon):
    if not polygon:
        return None
    box = [math.floor(min(p[0] for p in polygon)), math.floor(min(p[1] for p in polygon)),
           math.ceil(max(p[0] for p in polygon)), math.ceil(max(p[1] for p in polygon))]
    return box if box[2] > box[0] and box[3] > box[1] else None


def _union(boxes):
    boxes = [b for b in boxes if b is not None]
    if not boxes:
        return None
    return [min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes)]


def _intersection(a, b):
    if a is None or b is None:
        return 0
    return max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))


def _area(box):
    return max(0, box[2]-box[0])*max(0, box[3]-box[1]) if box is not None else 0


def _overlap(a, b):
    return _intersection(a, b) / max(1, min(_area(a), _area(b)))


def _score(value):
    try:
        result = float(value)
        return max(0., min(1., result)) if math.isfinite(result) else 0.
    except (TypeError, ValueError):
        return 0.


def _partition_polygon(polygon, index: int, count: int):
    if count <= 1:
        return polygon
    if len(polygon) != 4:
        return polygon
    def lerp(a, b, t):
        return [(1-t)*a[0]+t*b[0], (1-t)*a[1]+t*b[1]]
    a, b = index/count, (index+1)/count
    return [lerp(polygon[0], polygon[1], a), lerp(polygon[0], polygon[1], b),
            lerp(polygon[3], polygon[2], b), lerp(polygon[3], polygon[2], a)]


def _glyphs(text, units, width, height, sx, sy):
    target = _graphemes(text)
    observed = []
    for group_id, unit in enumerate(() if units is None else units):
        if not isinstance(unit, (tuple, list)) or len(unit) != 3:
            continue
        part, confidence, points = unit
        if not isinstance(part, str):
            continue
        polygon = _polygon(points, width, height, sx, sy)
        if not polygon:
            continue
        glyphs = _graphemes(part)
        for i, (_, _, ch) in enumerate(glyphs):
            piece = _partition_polygon(polygon, i, len(glyphs))
            observed.append({'text': ch, 'confidence': _score(confidence),
                             'box': _bounds(piece), 'polygon': piece,
                             'approximate': len(glyphs) != 1, 'group': group_id})
    matcher = SequenceMatcher(a=[_key(i[2]) for i in target],
                              b=[_key(i['text']) for i in observed], autojunk=False)
    aligned = {}
    for a, b, count in matcher.get_matching_blocks():
        for i in range(count):
            aligned[a+i] = observed[b+i]
    result = []
    for i, (start, end, char) in enumerate(target):
        glyph = dict(aligned.get(i, {'confidence': 0., 'box': None,
                                    'polygon': None, 'approximate': True}))
        glyph.update(text=char, start=start, end=end)
        result.append(glyph)
    return result


def _canonical_word(word: str, *, line='', start=0) -> str:
    token = normalize_token(word)
    # Stickers frequently use an OCR-friendly visual alphabet: Latin capitals
    # mixed with Cyrillic, a six in place of «б», or a non-Russian Cyrillic «ү».
    # Accept a visual substitution only when it produces a censurable word.
    # This leaves ordinary English and identified Russian vocabulary intact.
    if _MASKED_WORD.fullmatch(word):
        candidate = re.sub(r'[\W_]+', '', word.casefold())
        if candidate.startswith('бл'):
            return 'блять'
        if candidate.startswith('еб'):
            return 'ебать'
        if candidate.startswith('х'):
            return 'хуй'
        if candidate.startswith('пзд'):
            return 'пи' + candidate[1:]
    visual = unicodedata.normalize('NFC', word.casefold()).translate(_OCR_VISUAL)
    # Tight OCR crops often isolate a short account-name segment. Reading
    # Latin n as Cyrillic п alone can manufacture «епт» or «пох» there.
    # Keep the original Latin token eligible for direct transliteration
    # checks. Mixed-script evidence and stronger visual roots still apply.
    if 'n' in token and visual in {'епт', 'епта', 'пох'}:
        # OCR can also return a Cyrillic е or т in an otherwise Latin
        # account. Restrict that mixed-script exception to one segment.
        end = start + len(word)
        if (token.isascii() or (start and line[start-1]=='@')
                or re.fullmatch(r'[a-zA-Z0-9_]{2}\.', line[max(0,start-3):start])
                or re.fullmatch(r'\.[a-zA-Z0-9_]{2}', line[end:end+3])):
            return token
    # A root match can survive a damaged ending. Accept a mixed reading
    # only if it reconstructs a complete form without moving glyph offsets.
    if re.search('[a-z]',token) and re.search('[а-яё]',token):
        candidate = visual.replace('r','р')
        if len(candidate)==len(word) and complete_profanity_verb(candidate) and is_profanity(candidate):
            token = normalize_token(candidate)
    if visual != word.casefold() and not is_profanity(token) and is_profanity(visual):
        if len(visual) >= 3 and not _known_word(word):
            token = normalize_token(visual)
    # In narrow condensed fonts a recognizer may read an uppercase Π as Н.
    # Recover only a hard profanity root that has the same number of glyphs.
    if not is_profanity(token) and not _known_word(word):
        corrected = re.sub(r'^н(и(?:зд|дар|дор))', r'п\1', token)
        corrected = re.sub(r'^гобн', 'говн', corrected)
        if corrected != token and is_profanity(corrected):
            token = corrected
    match = _VERB_ALIAS.fullmatch(token)
    if match:
        prefix = match.group('prefix') or ''
        ending = _UKRAINIAN_ENDINGS.get(match.group('ending'), match.group('ending'))
        candidate = prefix + 'еб' + ending
        # Vowel variants without a prefix are ambiguous (e.g. «ибала»).
        if is_profanity(candidate) and (prefix or match.group('vowel') in 'еєїі' or
                                       ending in {'ать', 'аться', 'аный', 'аная', 'аное', 'аные'}):
            token = candidate
    # The shared detector strips combining marks for root matching, which
    # collapses й to и and ё to е. Preserve the actual lexical spelling for
    # contextual rewriting; the detector will still fold these separately.
    original = ''.join(ch for ch in unicodedata.normalize('NFC',word.casefold())
                       if not unicodedata.combining(ch))
    if len(original)==len(token):
        token = ''.join(source if (source=='й' and target=='и') or (source=='ё' and target=='е') else target
                        for source,target in zip(original,token))
    return token


def normalize_profanity(text: str) -> str:
    """Normalize word spellings for profanity checks without changing separators."""
    pattern = re.compile(_MASKED_WORD.pattern + '|' + _WORD.pattern, re.I)
    text = str(text)
    return pattern.sub(lambda m: _canonical_word(m.group(),line=text,start=m.start()), text)


def _function_form(text):
    value = normalize_token(text)
    return value.translate(_OCR_VISUAL) if value.isascii() else value


def _neutral_parts(text):
    """Find complete dictionary words in an OCR run with omitted spaces."""
    if not text:
        return []
    text = text.casefold()
    words = {0: []}
    for stop in range(1, len(text)+1):
        for start in range(max(0, stop-22), stop):
            if start not in words:
                continue
            part = text[start:stop]
            folded = _function_form(part)
            if folded not in _FUNCTION_WORDS and (len(part) < 3 or not _known_word(part)):
                continue
            if is_profanity(_canonical_word(part)):
                continue
            candidate = words[start] + [part]
            if stop not in words or len(candidate) < len(words[stop]):
                words[stop] = candidate
    return words.get(len(text))


def _gap_at(chars, offset):
    left = next((c for c in chars if c['end'] == offset), None)
    right = next((c for c in chars if c['start'] == offset), None)
    if not left or not right or not left['box'] or not right['box']:
        return 0.
    a, b = left['box'], right['box']
    return (b[0]-a[2])/max(1., (a[2]-a[0]+b[2]-b[0])/2)


def _adjective_noun_agreement(adjective,noun):
    analyzer=_morphology()
    if not analyzer or not _known_word(noun):return False
    a=[p.tag for p in analyzer.parse(adjective) if p.tag.POS=='ADJF']
    n=[p.tag for p in analyzer.parse(noun) if p.tag.POS=='NOUN' and p.is_known]
    return any(all(not getattr(x,feature,None) or not getattr(y,feature,None) or getattr(x,feature)==getattr(y,feature)
                   for feature in ('number','case','gender')) for x in a for y in n)


def _split_fused(text, start, end, chars):
    """Recover lexical boundaries without cutting a genuine profane compound.

    PP-OCR often omits spaces altogether in tightly set, outlined lettering.
    A split requires a complete profanity with neutral dictionary neighbors
    and either a geometric gap or a standalone grammatical word at the seam.
    """
    source = text[start:end]
    n = len(source)
    if n < 4 or n > 48 or _known_word(source):
        return None
    # Preserve grammatical negation before a distinct imperative even if
    # CTC omitted the space. Do not separate genuinely attached adjective
    # prefixes (for example неебаный). Every original character is retained.
    complete = sum(c['end']-c['start'] for c in chars if c['box'] and start <= c['start'] < end) == n
    # Pronouns and agreeing finite verbs, or a full imperative plus its
    # object, remain distinct words even when the OCR loses the space.
    surprise = _FUSED_SURPRISE_SUBJECT.fullmatch(normalize_token(source))
    if complete and surprise and _SURPRISE_AGREEMENT[surprise.group(1)] == surprise.group(3):
        seam = start + surprise.end(1)
        return [(start,seam),(seam,end)]
    imperative = _FUSED_IMPERATIVE_OBJECT.fullmatch(normalize_token(source))
    if complete and imperative:
        return [(start+imperative.start(i),start+imperative.end(i))
                for i in range(1,5) if imperative.group(i)]
    if complete and _NEGATED_IMPERATIVE.fullmatch(source):
        return [(start,start+2),(start+2,end)]
    neutral_pair = _NEUTRAL_PARTICLE_PRONOUN.fullmatch(source)
    if complete and neutral_pair and _gap_at(chars,start+len(neutral_pair.group(1))) >= 0:
        seam = start+len(neutral_pair.group(1))
        return [(start,seam),(seam,end)]
    preposition_pair = _NEUTRAL_PREPOSITION_PRONOUN.fullmatch(source)
    if complete and preposition_pair:
        # A visible seam plus a valid grammatical preposition/pronoun
        # construction disambiguates a fused neighboring word. Keep known
        # one-word commands such as «сними» intact (checked above).
        groups = [part for part in preposition_pair.groups() if part is not None]
        seam = start + len(groups[0])
        if _gap_at(chars,seam) >= .14 and any(
                is_profanity(_canonical_word(match.group()))
                for match in _WORD.finditer(text)
                if match.end() <= start or match.start() >= end):
            return [(start,seam),(seam,end)]
    # A complete question particle can be glued to a following pronoun.
    question=_FUSED_QUESTION_PRONOUN.fullmatch(source)
    if complete and question:
        seam=start+question.end(1)
        if _gap_at(chars,seam)>=.08:
            return [(start,seam),(seam,end)]
    # Preserve complete neutral words before a separately aligned terminal
    # expletive, including recognized slang absent from the formal dictionary.
    tail=_TRAILING_INTERJECTION.search(source)
    if complete and tail and tail.start()>0 and not re.search(r'[А-Яа-яЁё]',text[end:]):
        seam=start+tail.start()
        pieces=_neutral_parts(source[:tail.start()])
        first=next((c for c in chars if c['start']==seam),None)
        alias=tail.group().casefold().startswith('д')
        if (pieces and _gap_at(chars,seam)>=.08 and
                (not alias or (first and first['confidence']<.85))):
            spans=[]
            offset=start
            for part in pieces:
                spans.append((offset,offset+len(part)))
                offset+=len(part)
            return [*spans,(seam,end)]
    # A personal pronoun followed by a recognized colloquial noun can lose
    # its space. Preserve lexical units using source glyph separation.
    if complete and not is_profanity(_canonical_word(source)):
        pronoun=re.match(r'^(?:они|она|оно|мы|вы|ты|он|я)',source,re.I)
        if pronoun:
            seam=pronoun.end()
            noun=source[seam:]
            if _SLANG_NOUN.fullmatch(noun) and _gap_at(chars,start+seam)>=.14:
                return [(start,start+seam),(start+seam,end)]
    whole_profane=is_profanity(_canonical_word(source))
    if not whole_profane:
        # A standalone interjection may be recognized only as an exact word
        # by the root detector. Recover it after an unambiguous grammatical
        # word only when a visible gap independently supports the boundary.
        possible=any(_function_form(source[:i]) in (_FUNCTION_WORDS-_ATTACHED_PREFIXES)
                     and normalize_token(source[i:]) in _SHORT_FUSED_TARGETS
                     and _gap_at(chars,start+i)>=.14 for i in range(1,n-2))
        if not possible:
            return None
    # A fully inflected known vulgar family is already one lexical word.
    # In particular the hard-sign verbal prefixes must not become a separate
    # neutral token (разъебали, съебался, въебу).
    whole = _canonical_word(source)
    if _JOINED_FORMS.fullmatch(whole.replace('ё','е')) or complete_profanity_verb(whole):
        return None
    # A complete transliterated root can start with a glyph resembling a
    # Russian preposition. Do not split «khuy» into neutral «k» and «huy».
    if whole.isascii() and whole.isalpha() and profanity_spans(whole)==[(0,len(whole))]:
        return None
    # All original glyphs must be available to place an edit safely.
    if not complete:
        return None
    # A recognizer can join an entire imperative to its directional particle
    # in handwriting. Both forms and every source glyph must be accounted for.
    joined=re.fullmatch(r'(отойдите|отойди|идите|иди|уйдите|уйди|валите|вали|пош[её]л|пошла|пошли)(нахуй|нахер|нахрен)',source,re.I)
    if joined:
        seam=start+joined.end(1)
        return [(start,seam),(seam,end)]
    prefixes = {i: p for i in range(n-2) if (p := _neutral_parts(source[:i])) is not None}
    suffixes = {j: p for j in range(3, n+1) if (p := _neutral_parts(source[j:])) is not None}
    best = None
    for i, prefix in prefixes.items():
        if prefix and _function_form(prefix[-1]) in _ATTACHED_PREFIXES:
            continue
        if prefix and _function_form(prefix[-1]) not in _FUNCTION_WORDS and _gap_at(chars,start+i) < .14:
            continue
        for j, suffix in suffixes.items():
            if j-i < 3 or (i == 0 and j == n):
                continue
            candidate = _canonical_word(source[i:j])
            if suffix and (len(suffix[0]) < 4 or (_gap_at(chars,start+j) < .22 and not _adjective_noun_agreement(candidate,suffix[0]))):
                continue
            if not is_profanity(candidate):
                continue
            if not whole_profane and (not prefix or suffix or _function_form(prefix[-1]) not in _FUNCTION_WORDS
                                      or normalize_token(candidate) not in _SHORT_FUSED_TARGETS
                                      or _gap_at(chars,start+i)<.14):
                continue
            hits = profanity_spans(candidate)
            if (hits and hits[0][0] != 0 and not _known_word(source[i:j]) and
                    not re.match(r'^(?:в|с|от|под|об|раз|из|на|по|за|вы|пере|про|у|до|при)(?:ъ?[её]б|п[ие]з[дж])',candidate)):
                continue
            # Keep the complete profanity, including its inflection and its
            # attached prefix, once a grammatical boundary is established.
            score = (j-i, -len(prefix)-len(suffix), _gap_at(chars,start+i)+_gap_at(chars,start+j))
            if best is None or score > best[0]:
                best = (score, prefix, i, j, suffix)
    if best is None:
        return None
    _, prefix, i, j, suffix = best
    spans = []
    offset = start
    for part in prefix:
        spans.append((offset,offset+len(part))); offset += len(part)
    spans.append((start+i,start+j)); offset = start+j
    for part in suffix:
        spans.append((offset,offset+len(part))); offset += len(part)
    return spans


def _token_parts(text, start, end, chars, alternate_text):
    source = text[start:end]
    normalized = _canonical_word(source)
    split = _split_fused(text, start, end, chars)
    if split:
        return split
    # OCR may join the final word to an overlapping timestamp. Two independent
    # recognizers have to agree on the complete prefixed verb before we split
    # off a short conflicting suffix. Never strip a legitimate known ending.
    if alternate_text and not is_profanity(normalized):
        prefix = _VERB_ALIAS.match(normalize_token(source))
        if prefix and prefix.group('prefix') and prefix.end() < len(source):
            lexical = source[:prefix.end()]
            suffix = source[prefix.end():]
            alt_tokens = [m.group() for m in _WORD.finditer(alternate_text)]
            if (len(suffix) <= 3 and len(normalize_token(source)) == len(source)
                    and is_profanity(_canonical_word(lexical))
                    and any(normalize_token(w).startswith(normalize_token(lexical))
                            and normalize_token(w) != normalize_token(source)
                            for w in alt_tokens)):
                return [(start, start+len(lexical)), (start+len(lexical), end)]
    return [(start, end)]


def _word(text, start, end, chars, line_box, sole=False):
    subset = [ch for ch in chars if ch['start'] >= start and ch['end'] <= end]
    complete = bool(subset) and all(ch['box'] is not None for ch in subset)
    groups = {ch['group'] for ch in subset if ch.get('approximate') and 'group' in ch}
    if any(ch.get('group') in groups and (ch['start'] < start or ch['end'] > end) for ch in chars):
        complete = False
    box = _union(ch['box'] for ch in subset) if complete else None
    if sole:
        # A full one-word detected line has a trustworthy outer boundary even
        # when character alignment is absent. Multiword lines need glyphs.
        box = line_box or box
    source = text[start:end]
    normalized = _canonical_word(source,line=text,start=start)
    conf = sum(ch['confidence'] for ch in subset)/len(subset) if subset else 0.
    geometry = complete or (sole and box is not None)
    result={'text': source, 'start': start, 'end': end, 'box': box,
            'confidence': conf, 'profane': is_profanity(normalized),
            'normalized': normalized, 'geometry_complete': bool(geometry)}
    # In cursive, OCR can substitute д for б in a final discourse marker.
    # Require uncertain source glyph evidence and a complete aligned token.
    if (complete and normalized in {'длять','длядь'} and not _known_word(source)
            and subset and subset[0]['confidence']<.85
            and not re.search(r'[А-Яа-яЁё]',text[end:])):
        result['normalized']='б'+normalized[1:]
        result['profane']=True
        result['contextual_correction']='interjection_visual_initial'
    return result


def _can_join(first, second, separator):
    if len(separator) > 2 or not (separator.isspace() or separator in ('-', '‐', '–', '.', '_')):
        return False
    if first['normalized'] in _NO_JOIN and first['normalized'] not in {'на', 'по', 'до'}:
        return False
    if second['normalized'] in _NO_JOIN:
        return False
    combined = _canonical_word(first['normalized'] + second['normalized'])
    if not (_JOINED_FORMS.fullmatch(combined.replace('ё','е')) or
            _JOINED_FORMS.fullmatch(normalize_token(combined))) or not is_profanity(combined):
        return False
    if first['profane'] and second['profane']:
        return False
    a, b = first['box'], second['box']
    if a is None or b is None:
        return False
    height = max(a[3]-a[1], b[3]-b[1])
    gap = max(0, b[0]-a[2])
    vertical = max(0, min(a[3], b[3])-max(a[1], b[1]))
    return gap <= height*.40 and vertical >= min(a[3]-a[1], b[3]-b[1])*.35


def _geographic_title(word, following, separator):
    """Keep a narrowly ambiguous title-cased geographical name intact.

    It must be immediately followed by an explicit geographical noun. The
    sole suspicious sequence may be an embedded homographic «хуй/хуи» at
    the end of the name stem. A profane lexical prefix (на-, по-, не-, etc.)
    or an independently profane stem is never treated as a place name.
    """
    title=word['text']
    if not word['profane'] or not title.istitle() or not separator.isspace():
        return False
    if normalize_token(following['text']) not in _GEOGRAPHIC_NOUNS:
        return False
    value=title.casefold()
    ending=_TOPONYM_ENDING.search(value)
    if ending is None:
        return False
    stem=normalize_token(value[:ending.start()])
    # Other roots and normal obscene adjectives such as «хуёвский» remain
    # subject to censorship even when someone labels a geographical object.
    if not stem.endswith('хуи'):
        return False
    prefix=stem[:-3]
    return (len(prefix)>=2 and prefix not in _ATTACHED_PREFIXES and prefix not in _FUNCTION_WORDS
            and not is_profanity(prefix) and not re.search(r'(?:хуй|хуи|хуе|пизд|пезд|бляд|блят|еб)',prefix))


def _adjective_visual_candidate(source):
    """One Cyrillic glyph substitution within a complete inflected family."""
    value=unicodedata.normalize('NFC',source.casefold())
    match=_ADJECTIVE_VISUAL_ROOT.fullmatch(value)
    if not match or _known_word(value) or is_profanity(value):
        return None
    index=match.end('vowel')
    candidate=value[:index]+'б'+value[index+1:]
    return candidate if is_profanity(candidate) else None


def _adjective_context(source, candidate, previous, following, alternate_text):
    if alternate_text and any(normalize_token(w.group())==normalize_token(candidate)
                               for w in _WORD.finditer(alternate_text)):
        return True
    analyzer=_morphology()
    # Prefixed forms can be misspellings of neutral eating verbs. Without
    # independent agreement, require either the distinctive ё in the source
    # or a dictionary-confirmed slang adjective instead of a guessed parse.
    if 'ё' not in source.casefold():
        if analyzer is None or not any(p.is_known and 'Slng' in p.tag for p in analyzer.parse(candidate)):
            return False
    if previous and normalize_token(previous['text']) in _ADJECTIVE_PREDICATES:
        return True
    if not following or not _known_word(following['text']):
        return False
    if analyzer is None:
        return False
    # Russian adjective+noun agreement is an independent lexical clue. A
    # random unknown sequence next to a known verb cannot trigger the repair.
    adjectives=[p.tag for p in analyzer.parse(candidate) if p.tag.POS in {'ADJF','PRTF'}]
    nouns=[p.tag for p in analyzer.parse(following['text'].casefold()) if p.tag.POS=='NOUN']
    return any(all(getattr(a,key,None)==getattr(n,key,None) or not getattr(a,key,None) or not getattr(n,key,None)
                   for key in ('case','number','gender')) for a in adjectives for n in nouns)


def _words(text, chars, line_box, alternate_text=None):
    spans = []
    pattern = re.compile(_MASKED_WORD.pattern + '|' + _WORD.pattern, re.I)
    for match in pattern.finditer(text):
        spans.extend(_token_parts(text, match.start(), match.end(), chars, alternate_text))
    words = [_word(text, start, end, chars, line_box, sole=len(spans)==1) for start, end in spans]
    merged = []
    i = 0
    while i < len(words):
        first = words[i]
        if i+1 < len(words):
            second = words[i+1]
            # A neutral dictionary word fragmented by OCR must remain neutral
            # even if its final segment happens to be obscene in isolation.
            combined_text = first['text'] + second['text']
            if not first['profane'] and second['profane'] and _known_word(combined_text) and not is_profanity(_canonical_word(combined_text)):
                first = _word(text, first['start'], second['end'], chars, line_box, sole=len(words)==2)
                first['normalized'] = _canonical_word(combined_text)
                first['profane'] = False
                merged.append(first); i += 2
                continue
            if _can_join(first, second, text[first['end']:second['start']]):
                combined = _word(text, first['start'], second['end'], chars, line_box,
                                 sole=len(words)==2)
                combined['normalized'] = _canonical_word(first['normalized']+second['normalized'])
                combined['profane'] = True
                merged.append(combined)
                i += 2
                continue
        merged.append(first)
        i += 1
    # Resolve a grammatical «что за + noun» boundary from a complete
    # profanity noun and disallow attached verbal prefixes. This retains
    # the exact source glyph intervals for downstream placement.
    for i in range(len(merged)-1,0,-1):
        previous,word=merged[i-1:i+1]
        if previous['normalized']!='что' or not word['profane'] or not word['geometry_complete'] or not word['text'].casefold().startswith('за'):
            continue
        tail=word['text'][2:]
        if not is_profanity(_canonical_word(tail)) or _JOINED_FORMS.fullmatch(word['text'].casefold().replace('ё','е')):
            continue
        from rewrite_policy import _noun_form
        if _morphology() and _noun_form(_canonical_word(tail),_morphology()):
            seam=word['start']+2
            merged[i:i+1]=[_word(text,word['start'],seam,chars,line_box),_word(text,seam,word['end'],chars,line_box)]
    for index in range(1,len(merged)-1):
        prior,word,following=merged[index-1:index+2]
        match=re.fullmatch(r'(ты|мы|вы|они)[ий]',word['text'],re.I)
        if match and not word['profane'] and word['geometry_complete'] and prior['normalized'] in {'ну','да','ах','эх','вот'} and following['profane']:
            from rewrite_policy import _noun_form
            form=_noun_form(following['normalized'],_morphology()) if _morphology() else None
            if form and form[0]=='insult':
                word['normalized']=match.group(1).casefold()+' и'
                word['contextual_correction']='pronoun_particle'
    for index in range(1,len(merged)):
        previous,word=merged[index-1:index+1]
        if (word['normalized']=='хуле' and previous['normalized'] in _HULA_PREPOSITIONS
                and text[previous['end']:word['start']].isspace()):
            word['profane']=False
            word['contextual_exception']='hula_noun'
    for index,word in enumerate(merged):
        if word['normalized']!='хуля':
            continue
        following=merged[index+1] if index+1<len(merged) else None
        gap=text[word['end']:following['start']] if following else None
        subject=following['normalized'] if following and (not gap or gap.isspace()) else None
        if not _is_hulya_question(subject,index>0):
            word['profane']=False
            word['contextual_exception']='hula_gerund'
    for word,following in zip(merged,merged[1:]):
        if literal_dog_noun(text,word['start'],word['end']):
            word['profane']=False
            word['contextual_exception']='literal_dog'
        if _geographic_title(word,following,text[word['end']:following['start']]):
            word['profane']=False
            word['contextual_exception']='geographic_title'
    for index,word in enumerate(merged):
        if word['profane']:
            continue
        candidate=_adjective_visual_candidate(word['text'])
        previous=merged[index-1] if index else None
        following=merged[index+1] if index+1<len(merged) else None
        if candidate and _adjective_context(word['text'],candidate,previous,following,alternate_text):
            word['normalized']=candidate
            word['profane']=True
            word['contextual_correction']='adjective_visual_root'
    return merged


def _make_line(text, box_polygon, confidence, units, width, height, sx, sy, engine):
    polygon = _polygon(box_polygon, width, height, sx, sy)
    box = _bounds(polygon)
    if not isinstance(text, str) or not text.strip() or box is None:
        return None
    chars = _glyphs(text, units, width, height, sx, sy)
    words = _words(text, chars, box)
    return {'text': text, 'box': box, 'polygon': polygon, 'confidence': _score(confidence),
            'chars': chars, 'words': words, 'engine': engine, 'alternatives': [],
            'geometry_complete': bool(words) and all(w['geometry_complete'] for w in words),
            'uncertain': False}


def _read_result(result, width, height, sx=1.0, sy=1.0, engine='cyrillic'):
    texts = getattr(result, 'txts', None)
    boxes = getattr(result, 'boxes', None)
    scores = getattr(result, 'scores', None)
    groups = getattr(result, 'word_results', None)
    if texts is None or boxes is None:
        return []
    groups = list(groups) if groups is not None else []
    # RapidOCR can omit a missing glyph group. Match groups to line geometry,
    # rather than shifting every subsequent line across an empty group.
    group_boxes = []
    for group in groups:
        polys = [_bounds(_polygon(unit[2], width, height, sx, sy)) for unit in (() if group is None else group)
                 if isinstance(unit, (tuple, list)) and len(unit)==3]
        group_boxes.append(_union(polys))
    used = set()
    lines = []
    for i, text in enumerate(texts):
        if i >= len(boxes):
            break
        box = _bounds(_polygon(boxes[i], width, height, sx, sy))
        if box is None:
            continue
        # Compare actual glyph locations first, use source order to break ties.
        ranked = sorted(((idx, _overlap(box, b)) for idx, b in enumerate(group_boxes)
                         if idx not in used and b is not None),
                        key=lambda pair: (pair[1], -abs(pair[0]-i)), reverse=True)
        units = []
        if ranked and ranked[0][1] >= .45:
            idx = ranked[0][0]
            units = groups[idx]
            used.add(idx)
        line = _make_line(text, boxes[i], scores[i] if scores is not None and i < len(scores) else 0.,
                          units, width, height, sx, sy, engine)
        if line is not None:
            lines.append(line)
    return lines


def _dedupe(lines):
    result = []
    for line in sorted(lines, key=lambda x: (x['confidence'], len(x['text'])), reverse=True):
        duplicate = None
        for other in result:
            overlap = _intersection(line['box'], other['box'])
            iou = overlap / max(1, _area(line['box']) + _area(other['box']) - overlap)
            similarity = SequenceMatcher(None, _key(line['text']), _key(other['text'])).ratio()
            if iou >= .8 or (_overlap(line['box'], other['box']) > .7 and similarity > .75):
                duplicate = other
                break
        if duplicate is not None:
            if _key(duplicate['text']) != _key(line['text']):
                duplicate['alternatives'].append({'text': line['text'], 'confidence': line['confidence'],
                                                  'engine': line['engine']})
                duplicate['uncertain'] = True
            continue
        result.append(line)
    return sorted(result, key=lambda x: (x['box'][1], x['box'][0]))


def _pick(primary, alternate):
    def quality(line):
        alpha = sum(c.isalpha() for c in line['text'])/max(1, len(line['text'].strip()))
        geometry = .04 if line['geometry_complete'] else 0.
        return line['confidence'] + alpha*.05 + geometry
    # If two recognizers agree on a complete spelling, preserve that full
    # geometry. Prefer a recovered full word over a short obscene fragment,
    # but do not switch on a tiny confidence difference alone.
    p_bad = any(w['profane'] for w in primary['words'])
    a_bad = any(w['profane'] for w in alternate['words'])
    p_read = max((len(w['text']) for w in primary['words'] if w['profane']), default=0)
    a_read = max((len(w['text']) for w in alternate['words'] if w['profane']), default=0)
    close = SequenceMatcher(None, _key(primary['text']), _key(alternate['text'])).ratio() >= .65
    primary_text, alternate_text = _key(primary['text']), _key(alternate['text'])
    # Missing spaces are common in outlined captions. If both detections read
    # the same glyph sequence, favor the transcription that separates words.
    if re.sub(r'\s+', '', primary_text) == re.sub(r'\s+', '', alternate_text):
        if alternate_text.count(' ') > primary_text.count(' ') and alternate['confidence'] >= primary['confidence']-.08:
            return alternate
    # When normalization recovers the same obscene word in either engine,
    # prefer the directly legible version to a visual-alias transcription.
    p_norm = [w['normalized'] for w in primary['words'] if w['profane']]
    a_norm = [w['normalized'] for w in alternate['words'] if w['profane']]
    if p_norm and p_norm == a_norm:
        p_aliases = sum(normalize_token(w['text'])!=normalize_token(w['normalized']) for w in primary['words'] if w['profane'])
        a_aliases = sum(normalize_token(w['text'])!=normalize_token(w['normalized']) for w in alternate['words'] if w['profane'])
        if a_aliases < p_aliases and alternate['confidence'] >= primary['confidence']-.09:
            return alternate
    if close and p_bad and a_bad and len(p_norm)==len(a_norm):
        p_neighbors = sum(not w['profane'] for w in primary['words'])
        a_neighbors = sum(not w['profane'] for w in alternate['words'])
        if (p_neighbors > a_neighbors or primary_text.count(' ') > alternate_text.count(' ')) and primary['confidence'] >= alternate['confidence']-.10:
            return primary
        if (a_neighbors > p_neighbors or alternate_text.count(' ') > primary_text.count(' ')) and alternate['confidence'] >= primary['confidence']-.10:
            return alternate
    if primary_text != alternate_text:
        if alternate_text in primary_text and len(primary_text) > len(alternate_text) and primary['confidence'] >= .60:
            return primary
        if primary_text in alternate_text and len(alternate_text) > len(primary_text) and alternate['confidence'] >= .60:
            return alternate
    if close and a_bad and ((not p_bad) or a_read > p_read+1) and alternate['confidence'] >= .56:
        return alternate
    if close and p_bad and not a_bad and primary['confidence'] >= .65:
        return primary
    return alternate if quality(alternate) > quality(primary)+.045 else primary


def _cursive_relabel(line, alternative):
    """Correct a one-word cursive Latin lookalike using independent glyph evidence.

    Require a complete, same-length mixed-script observation with a strong
    Cyrillic/digit cue, a matching decoded obscene inflection and no known
    lexical reading. Ordinary English and clean dictionary tokens stay intact.
    """
    source, other = line['text'], alternative['text']
    if not re.fullmatch(r'[A-Za-z]{4,24}',source) or len(source)!=len(other):
        return line
    if not re.search(r'[А-Яа-яЁё3]',other) or alternative['confidence']<.60:
        return line
    canonical=source.casefold().translate(_CURSIVE_VISUAL)
    observed=other.casefold().translate(_CURSIVE_VISUAL)
    if canonical!=observed or not _JOINED_FORMS.fullmatch(canonical) or not is_profanity(canonical):
        return line
    if _known_word(source) or _known_word(other) or not line['geometry_complete']:
        return line
    # Source geometry and character offsets are unchanged. Use the recovered
    # Cyrillic glyph identities for font matching, while retaining raw reads
    # in the diagnostic alternatives.
    corrected=''.join(c.upper() if s.isupper() else c for c,s in zip(canonical,source))
    chars=[dict(c,text=corrected[c['start']:c['end']]) for c in line['chars']]
    result=dict(line,text=corrected,chars=chars,words=_words(corrected,chars,line['box']))
    result['alternatives']=[{'text':source,'confidence':line['confidence'],'engine':line['engine']},
                            {'text':other,'confidence':alternative['confidence'],'engine':alternative['engine']}]
    result['uncertain']=True
    result['contextual_correction']='cursive_visual_consensus'
    return result


def _merge_recognizers(primary, alternate):
    merged = []
    used = set()
    for first in primary:
        candidates = [(i, line, _overlap(first['box'], line['box']))
                      for i, line in enumerate(alternate) if i not in used]
        match = max(candidates, key=lambda row: row[2], default=None)
        if match and match[2] >= .60:
            i, second, _ = match
            used.add(i)
            selected = _pick(first, second)
            rejected = first if selected is second else second
            selected = dict(selected)
            selected['alternatives'] = [{'text': rejected['text'], 'confidence': rejected['confidence'],
                                         'engine': rejected['engine']}]
            selected['words'] = _words(selected['text'], selected['chars'], selected['box'], rejected['text'])
            selected['geometry_complete'] = bool(selected['words']) and all(w['geometry_complete'] for w in selected['words'])
            # Disagreement is evidence of uncertainty, not carte blanche to
            # invent a new source word. The caller can consult the alternatives.
            selected['uncertain'] = (selected['confidence'] < .72 or not selected['geometry_complete']
                                     or (_key(selected['text']) != _key(rejected['text']) and
                                         selected['confidence'] < .88))
            selected=_cursive_relabel(selected,rejected)
            merged.append(selected)
        else:
            merged.append(first)
    merged.extend(line for i, line in enumerate(alternate) if i not in used)
    return _dedupe(merged)


def _suspicious(line):
    if re.search(r'(?i)\bв\s+рот\s+(?:(?:его|её|ее|их|тебя|меня|это|вс[её])\s+)?[её]дал(?:а|о|и)?\b',line['text']):
        return True
    if line['confidence'] < .86 or not line['geometry_complete']:
        return True
    for word in line['words']:
        value = word['text']
        if len(value) < 3:
            continue
        if word['profane'] and normalize_token(value) != normalize_token(word['normalized']):
            return True
        if not word['profane'] and _adjective_visual_candidate(value):
            return True
        # Latin-looking OCR in Russian sticker fonts can be a visual rewrite
        # of Cyrillic. Check with Slavic weights, even when CTC is confident.
        if re.search(r'[a-zA-Z0-9]', value) and any(c.isalpha() for c in value):
            return True
        if not word['profane'] and not _known_word(value) and word['confidence'] < .98:
            return True
    return False


def _needs_retry(lines):
    return not lines or any(_suspicious(line) for line in lines if any(c.isalpha() for c in line['text']))


def _enhanced_image(image, original):
    from PIL import Image, ImageOps
    transparent = original.convert('RGBA')
    if transparent.getchannel('A').getextrema()[0] < 255:
        bg = 245 if image.getpixel((0,0))[0] < 120 else 15
        image = Image.alpha_composite(Image.new('RGBA',image.size,(bg,bg,bg,255)),transparent).convert('RGB')
    return ImageOps.autocontrast(image.convert('L'), cutoff=1).convert('RGB')


def _needs_scale_retry(lines):
    # Low-confidence, apparently clean text with unknown vocabulary may hide
    # a real obscenity. Require another actual OCR read at higher resolution
    # before trusting the first detector's transcription. Known words alone
    # do not trigger this additional inference.
    return any(re.search(r'(?i)\bв\s+рот\s+(?:(?:его|её|ее|их|тебя|меня|это|вс[её])\s+)?[её]дал(?:а|о|и)?\b',line['text']) or not any(w['profane'] for w in line['words']) and
               any(len(w['text'])>=4 and not _known_word(w['text']) and
                   w['confidence']<.90 for w in line['words']) for line in lines)


def _needs_easy_retry(lines):
    if os.environ.get('CURSEWASH_EASYOCR_FALLBACK','1').casefold() in {'0','false','off'}:
        return False
    if not lines:
        return True
    for line in lines:
        if any(w['profane'] and w['geometry_complete'] for w in line['words']):
            continue
        if not any(ch.isalpha() for ch in line['text']):
            continue
        if line['confidence'] < .77 or not line['geometry_complete']:
            return True
        # A confidently read Latin-looking string may actually be Cyrillic
        # cursive. A genuinely known Russian word does not need EasyOCR.
        if any(len(w['text']) >= 3 and re.search(r'[a-zA-Z]',w['text'])
               and not _known_word(w['text']) for w in line['words']):
            return True
    return False


def _recognize_easy(image):
    # Import at inference time so image_censor can use line_ocr as its normal
    # entry point without a circular import or eager Torch initialization.
    from image_censor import easy_ocr
    from PIL import Image
    width,height=image.size
    factor=min(1.,1280/max(width,height))
    if factor<1.:
        reduced=image.resize((max(1,round(width*factor)),max(1,round(height*factor))),Image.Resampling.LANCZOS)
    else:
        reduced=image
    rx,ry=reduced.width/width,reduced.height/height
    return [dict(row,x=row['x']/rx,y=row['y']/ry,width=row['width']/rx,height=row['height']/ry)
            for row in easy_ocr(reduced)]


def _easy_line(row, original, width, height):
    text = str(row.get('text','')).strip()
    confidence = _score(row.get('confidence'))
    x,y = float(row['x']),float(row['y'])
    right,bottom = x+float(row['width']),y+float(row['height'])
    polygon = _polygon([[x,y],[right,y],[right,bottom],[x,bottom]],width,height)
    box = _bounds(polygon)
    if box is None or not text:
        return None
    chars = []
    graphemes = _graphemes(text)
    if original:
        prior_chars = original['chars']
        # Same number of visible glyphs in the same detected region: CTC
        # character geometry can transfer to the corrected transcription.
        intersection=_intersection(original['box'],box)
        iou=intersection/max(1,_area(original['box'])+_area(box)-intersection)
        if len(graphemes)==len(prior_chars) and iou>=.60:
            for (start,end,ch), prior in zip(graphemes,prior_chars):
                glyph=dict(prior)
                glyph.update(text=ch,start=start,end=end)
                chars.append(glyph)
            polygon=original['polygon']; box=original['box']
    if not chars:
        chars=_glyphs(text,[],width,height,1.,1.)
    words=_words(text,chars,box)
    if not any(w['profane'] for w in words):
        return None
    geometry=bool(words) and all(w['geometry_complete'] for w in words)
    return {'text':text,'box':box,'polygon':polygon,'confidence':confidence,'chars':chars,
            'words':words,'engine':'easyocr','alternatives':([{'text':original['text'],
            'confidence':original['confidence'],'engine':original['engine']}] if original else []),
            'geometry_complete':geometry,'uncertain':not geometry}


def _merge_easy(lines, source):
    if not _needs_easy_retry(lines):
        return lines
    try:
        rows=_recognize_easy(source)
    except Exception as exc:
        # Optional local reader. Failure preserves the RapidOCR result and
        # lets the surrounding legacy/cloud route handle remaining gaps.
        _LOG.info('Optional EasyOCR fallback failed: %s',type(exc).__name__)
        return lines
    merged=list(lines)
    width,height=source.size
    for row in rows:
        confidence=_score(row.get('confidence'))
        if confidence < .70 or not is_profanity(normalize_profanity(str(row.get('text','')))):
            continue
        try:
            x,y=float(row['x']),float(row['y'])
            box=[x,y,x+float(row['width']),y+float(row['height'])]
        except (KeyError,TypeError,ValueError):
            continue
        candidate=max(((index,line,_overlap(line['box'],box)) for index,line in enumerate(merged)),key=lambda x:x[2],default=None)
        if candidate and candidate[2] >= .60:
            index,original,_=candidate
            if any(w['profane'] and w['geometry_complete'] for w in original['words']):
                continue
            if original['confidence']>.92 and all(_known_word(w['text']) for w in original['words']):
                continue
            line=_easy_line(row,original,width,height)
            if line:
                merged[index]=line
        elif confidence >= .86:
            line=_easy_line(row,None,width,height)
            if line:
                merged.append(line)
    return _dedupe(merged)


def _rgb_image(image):
    from PIL import Image, ImageStat
    if not isinstance(image, Image.Image):
        raise TypeError('recognize_lines expects a Pillow image in source coordinates')
    source = image.convert('RGBA')
    if source.getchannel('A').getextrema()[0] == 255:
        return source.convert('RGB')
    opaque = source.getchannel('A').point(lambda x: 255 if x >= 160 else 0)
    try:
        median = sum(ImageStat.Stat(source.convert('RGB'), mask=opaque).median)/3
    except (TypeError, ZeroDivisionError):
        median = 128
    bg = 45 if median >= 170 else (225 if median <= 85 else 128)
    return Image.alpha_composite(Image.new('RGBA', source.size, (bg,bg,bg,255)), source).convert('RGB')


def _run(image, lang, width, height, *, scale=1.0):
    import numpy as np
    from PIL import Image
    size = (max(1, round(width*scale)), max(1, round(height*scale)))
    if image.size != size:
        image = image.resize(size, Image.Resampling.LANCZOS)
    # RapidOCR's ndarray input is BGR; Pillow presents RGB. Ensure contiguous
    # array because the channel reversal below otherwise gives negative strides.
    bgr = np.ascontiguousarray(np.asarray(image)[:, :, ::-1])
    result = _engine(lang)(bgr, use_det=True, use_cls=False, use_rec=True,
                           return_word_box=True, return_single_char_box=True)
    return _read_result(result, width, height, size[0]/width, size[1]/height, lang)


def _color_line_recheck(line, source):
    """Resolve uncertain neighboring letters from a chromatically isolated line.

    The localized second read must preserve the visible glyph count, target
    words and existing geometry. Require agreement of both OCR recognizers
    and independent saturation thresholds before modifying the transcript.
    """
    import numpy as np
    from PIL import Image

    # Whole-row replacement can amplify an OCR error in an innocent word.
    # Restrict the extra work to ambiguous multiword profane captions.
    words = line['words']
    if (len(words) < 2 or not line['geometry_complete']
            or not any(w['profane'] for w in words)
            or not any(not w['profane'] and (w['confidence'] < .84 or not _known_word(w['text']))
                       for w in words)
            or line['confidence'] >= .92):
        return line
    glyphs = _graphemes(line['text'])
    if len(glyphs) != len(line['chars']) or any(c['box'] is None for c in line['chars']):
        return line
    crop = source.crop(line['box'])
    if min(crop.size) < 12:
        return line
    hue, saturation, intensity = np.asarray(crop.convert('HSV'), dtype=np.int16).transpose(2, 0, 1)
    colored = (saturation >= 75) & (intensity >= 45)
    if np.count_nonzero(colored) < .10 * colored.size:
        return line
    hist = np.bincount(hue[colored], weights=saturation[colored], minlength=256)
    peak = int(np.argmax(hist))
    distance = np.minimum(abs(hue-peak), 256-abs(hue-peak))
    if hist[np.minimum(abs(np.arange(256)-peak), 256-abs(np.arange(256)-peak)) <= 18].sum() < .66 * hist.sum():
        return line
    # Comparable readings from two close contrast levels and the two installed
    # models reduce false relabeling on a saturated illustration or shadow.
    readings = []
    for threshold in (110, 120):
        mask = (distance <= 18) & (saturation >= threshold) & (intensity >= 45)
        if not .09 <= np.mean(mask) <= .55:
            continue
        image = Image.fromarray((~mask).astype(np.uint8)*255).convert('RGB')
        for lang in ('cyrillic','eslav'):
            try:
                text, confidence = recognize_crop(image, language=lang)
            except LineOCRError:
                continue
            if confidence < max(.88, line['confidence']+.045):
                continue
            compact = ''.join(c for _, _, c in _graphemes(text))
            if len(_graphemes(text)) != len(glyphs):
                continue
            original = ''.join(c for _, _, c in glyphs)
            if SequenceMatcher(None, _key(original), _key(compact)).ratio() < .87:
                continue
            reads = _graphemes(text)
            if any(_key(old[2]) != _key(new[2]) and (not old[2].isalpha() or not new[2].isalpha()
                    or char['confidence'] >= .90) for old, new, char in zip(glyphs, reads, line['chars'])):
                continue
            if text.strip() != text or not re.fullmatch(r'[А-Яа-яЁё0-9!?.,…:;() -]+', text):
                continue
            chars = [dict(char, text=ch, start=start, end=end) for (start,end,ch),char in zip(reads,line['chars'])]
            new_words = _words(text,chars,line['box'])
            # Every source profanity must stay at the same physical glyphs.
            old_targets = [(w['normalized'], tuple(w['box'])) for w in words if w['profane']]
            new_targets = [(w['normalized'], tuple(w['box'])) for w in new_words if w['profane'] and w['box']]
            if old_targets != new_targets:
                continue
            if not all(w['geometry_complete'] for w in new_words):
                continue
            readings.append((text, confidence, lang, threshold, chars, new_words))
    if not readings:
        return line
    groups = {}
    for read in readings:
        key = _key(''.join(c for _,_,c in _graphemes(read[0])))
        groups.setdefault(key, []).append(read)
    winners = [group for group in groups.values()
               if len({r[2] for r in group}) >= 2 and len({r[3] for r in group}) >= 2]
    if len(winners) != 1:
        return line
    # Prefer word boundaries attested in both recognizers; if they disagree
    # on spacing, choose the more complete read only when both attest it.
    group = winners[0]
    exact = [r for r in group if len({c[2] for c in group if c[0]==r[0]})>=2]
    if not exact:
        return line
    best = max(exact,key=lambda r:(len(r[5]),r[1]))
    text, confidence, _, _, chars, new_words = best
    if text == line['text']:
        return line
    result = dict(line,text=text,chars=chars,words=new_words,confidence=confidence,
                  uncertain=False,contextual_correction='color_mask_ocr_consensus')
    result['alternatives'] = [*line.get('alternatives',[]),
        {'text':line['text'],'confidence':line['confidence'],'engine':line['engine']}]
    return result


def _colored_seam_recheck(line, source):
    """Recover a missed target in a fused, ambiguous colored line.

    A long geometric gap locates the additional word. Both OCR engines must
    independently read the same complete profanity in that isolated span.
    No glyphs outside the confirmed target are changed.
    """
    import cv2
    import numpy as np
    from PIL import Image

    words = line['words']
    if (len(words) != 1 or words[0]['profane'] or line['confidence'] >= .78
            or not line['geometry_complete'] or _known_word(line['text'])
            or not re.search(r'[a-zA-Z0-9]', line['text'])):
        return line
    glyphs = _graphemes(line['text'])
    chars = line['chars']
    if (len(glyphs) != len(chars) or not 5 <= len(chars) <= 24
            or any(not c['box'] or c.get('approximate') for c in chars)):
        return line
    box = line['box']
    if min(box[2]-box[0],box[3]-box[1]) < 12:
        return line
    hsv = np.asarray(source.crop(box).convert('HSV'))
    if np.mean((hsv[:,:,1] >= 100) & (hsv[:,:,2] >= 45)) < .10:
        return line
    gaps = sorted(
        ((_gap_at(chars, chars[i]['start']), i) for i in range(1,len(chars)-2)),
        reverse=True,
    )
    for gap, position in gaps[:2]:
        if gap < .18 or position > 8:
            continue
        prefix=line['text'][:chars[position]['start']]
        suffix=line['text'][chars[position]['start']:]
        if _known_word(suffix) or not 3 <= len(suffix) <= 12 or not prefix.isalpha():
            continue
        left=round((chars[position-1]['box'][2]+chars[position]['box'][0])/2)
        right=box[2]
        top=min(c['box'][1] for c in chars[position:])
        bottom=max(c['box'][3] for c in chars[position:])
        # Detector boxes on a cartoon can overlap the artwork above the
        # lettering. A small inward crop and a grayscale stroke strengthening
        # isolate the handwritten word without moving its source coordinates.
        height=bottom-top
        if height < 12 or right-left < 12:
            continue
        for inset in (.11,.07):
            crop=source.crop((left,round(top+height*inset),right,bottom))
            gray=np.asarray(crop.convert('L'))
            strengthened=Image.fromarray(cv2.erode(gray,np.ones((3,3),np.uint8))).convert('RGB')
            reads=[]
            for lang in ('cyrillic','eslav'):
                try:
                    value, confidence=recognize_crop(strengthened,language=lang)
                except LineOCRError:
                    continue
                canonical=_canonical_word(value)
                original=suffix.casefold().translate(_OCR_VISUAL)
                if (confidence < .55 or not is_profanity(canonical)
                        or len(canonical) != len(chars)-position
                        or not canonical.isalpha()
                        or SequenceMatcher(None,original,canonical).ratio() < .80):
                    continue
                reads.append((canonical,confidence))
            if len(reads)!=2 or reads[0][0]!=reads[1][0] or max(r[1] for r in reads)<.65:
                continue
            target=reads[0][0]
            if sum(c.isupper() for c in suffix) >= len(suffix)*.6:
                target=target.upper()
            # Keep the original leading glyphs and insert the evidenced
            # separator. Only the newly confirmed target is transliterated.
            value=prefix+' '+target
            new_chars=[dict(char,text=ch,start=start,end=end) for (start,end,ch),char in zip(_graphemes(value),chars)]
            confidence=min(r[1] for r in reads)
            for char in new_chars[position:]:
                char['confidence']=max(char['confidence'],confidence)
            new_words=_words(value,new_chars,box)
            if (len(new_words)!=2 or new_words[0]['profane'] or not new_words[1]['profane']
                    or not all(word['geometry_complete'] for word in new_words)):
                continue
            result=dict(line,text=value,chars=new_chars,words=new_words,uncertain=True,
                        contextual_correction='colored_seam_ocr_consensus')
            result['alternatives']=[*line.get('alternatives',[]),
                {'text':line['text'],'confidence':line['confidence'],'engine':line['engine']}]
            return result
    return line


def _colored_terminal_recheck(line, source):
    """Resolve a disputed terminal glyph in a colorful profane word.

    Both detections already identify the word as profane. Only a
    same-length alternative differing in the last letter is eligible, and
    it must be confirmed by both recognizers in two nearby stroke masks.
    """
    import cv2
    import numpy as np
    from PIL import Image

    if (len(line['words'])!=1 or not line['words'][0]['profane']
            or line['confidence']>=.72 or not line['geometry_complete']
            or not re.search(r'[a-zA-Z0-9]',line['text'])
            or not line.get('alternatives')):
        return line
    old=line['words'][0]['normalized']
    if len(old)<4 or len(old)!=len(line['chars']) or _known_word(old):
        return line
    candidates={_canonical_word(row['text']) for row in line['alternatives']}
    candidates={c for c in candidates if len(c)==len(old) and c[:-1]==old[:-1]
                and c[-1]!=old[-1] and c.isalpha() and is_profanity(c)}
    if len(candidates)!=1 or line['chars'][-1].get('confidence',1)>=.80:
        return line
    target=candidates.pop()
    crop=source.crop(line['box'])
    if min(crop.size)<12:
        return line
    hsv=np.asarray(crop.convert('HSV'),dtype=np.int16)
    hue,saturation,intensity=hsv.transpose(2,0,1)
    colored=(saturation>=95)&(intensity>=45)
    if np.mean(colored)<.10:
        return line
    hist=np.bincount(hue[colored],weights=saturation[colored],minlength=256)
    peak=int(np.argmax(hist))
    distance=np.minimum(abs(hue-peak),256-abs(hue-peak))
    same=colored&(distance<=18)
    if np.mean(same)<.10 or np.count_nonzero(same)<.75*np.count_nonzero(colored):
        return line
    mask=255*(~same).astype(np.uint8)
    floor=1.
    for iterations in (1,2):
        strengthened=Image.fromarray(cv2.erode(mask,np.ones((3,3),np.uint8),iterations=iterations)).convert('RGB')
        scores=[]
        for language in ('cyrillic','eslav'):
            try:
                value,confidence=recognize_crop(strengthened,language=language)
            except LineOCRError:
                return line
            if _canonical_word(value)!=target or confidence<.45:
                return line
            scores.append(confidence)
        if max(scores)<.55:
            return line
        floor=min(floor,*scores)
    value=target.upper() if line['text'].isupper() else target
    chars=[dict(char,text=ch,start=start,end=end) for (start,end,ch),char in zip(_graphemes(value),line['chars'])]
    chars[-1]['confidence']=max(chars[-1]['confidence'],floor)
    new_words=_words(value,chars,line['box'])
    if len(new_words)!=1 or not new_words[0]['profane'] or new_words[0]['box']!=line['words'][0]['box']:
        return line
    result=dict(line,text=value,chars=chars,words=new_words,uncertain=True,
                contextual_correction='colored_terminal_ocr_consensus')
    result['alternatives']=[*line['alternatives'],
                            {'text':line['text'],'confidence':line['confidence'],'engine':line['engine']}]
    return result


def _pronoun_visual_recheck(line,source):
    """Confirm a cursive б/д confusion independently before redrawing a pronoun."""
    from PIL import Image,ImageOps
    import numpy as np
    from image_censor import tesseract_ocr
    if not line.get('uncertain') or not any(w['profane'] for w in line['words']):
        return line
    aliases={'теде':'тебе','тедя':'тебя','седе':'себе','седя':'себя'}
    for word in line['words']:
        raw=word['text'].casefold()
        target=aliases.get(raw)
        if (not target or word['profane'] or word['confidence']>=.92
                or not word['geometry_complete'] or not word.get('box')):
            continue
        l,t,r,b=word['box']
        pad=max(3,round((b-t)*.14))
        region=(max(0,l-pad),max(0,t-pad),min(source.width,r+pad),min(source.height,b+pad))
        if region[2]<=region[0] or region[3]<=region[1]:
            continue
        gray=np.asarray(source.crop(region).convert('L'))
        if gray.size==0 or gray.max()<220:
            continue
        confirmed=[]
        try:
            for threshold in (200,220):
                mask=np.where(gray>=threshold,0,255).astype(np.uint8)
                crop=ImageOps.expand(Image.fromarray(mask).convert('RGB'),border=8,fill='white')
                hits=tesseract_ocr(crop,psm='7',include_glyphs=False)
                if (len(hits)==1 and hits[0]['text'].casefold()==target
                        and hits[0].get('confidence',0)>=.78):
                    confirmed.append(hits[0]['confidence'])
        except Exception as exc:
            _LOG.info('Optional pronoun crop recheck failed: %s',type(exc).__name__)
            continue
        if len(confirmed)==2:
            word['normalized']=target
            word['contextual_correction']='pronoun_visual_consensus'
            word['correction_confidence']=min(confirmed)
    return line


def _color_recheck_lines(lines, source):
    return [_warm_caption_recheck(_cursive_caption_recheck(_pronoun_visual_recheck(_colored_terminal_recheck(
            _colored_seam_recheck(_color_line_recheck(line, source),source),source),source),source),source)
            for line in lines]


def _cursive_caption_recheck(line, source):
    """Resolve Latin-shaped Cyrillic handwriting with a second script reading."""
    if len(line['words'])!=1:
        return line
    word=line['words'][0]
    literal=word['text'].casefold()
    # Decorative capital П can be mistaken for Т/Л/Н. In that case the
    # remaining root and inflection are intact. Do not repair a dictionary
    # word or rely on a nearest-word guess; demand direct, repeated reads.
    if (not word['profane'] and word.get('box') and line['confidence']<.92
            and re.fullmatch(r'[тлн]изд[а-яё]{1,6}',literal)
            and not _known_word(literal)):
        candidate='п'+literal[1:]
        if is_profanity(candidate):
            return _initial_cursive_recheck(line,source,candidate)
    if line['confidence']>=.82:return line
    if word['profane'] or not word.get('box') or not re.fullmatch(r'[A-Za-z0-9]{5,12}',word['text']):
        return line
    candidate=word['text'].casefold().translate(_CURSIVE_VISUAL).replace('z','з')
    # In a cursive Cyrillic alphabet the terminal ц has the same bowl as и
    # and may be split into a second CTC character. Restrict recovery to a
    # complete hard profanity root confirmed by another OCR family.
    if not re.fullmatch(r'пиздеи(?:о)?',candidate):return line
    import cv2,numpy as np
    from PIL import Image,ImageOps
    from image_censor import tesseract_ocr
    l,t,r,b=line['box'];h=b-t
    if h<12 or r-l<2*h:return line
    crop=source.crop((max(0,l-round(.08*h)),max(0,t-round(.06*h)),min(source.width,r-round(.025*h)),min(source.height,b+1)))
    grey=cv2.cvtColor(np.asarray(crop),cv2.COLOR_RGB2GRAY)
    mask=Image.fromarray(np.uint8(grey<=185)*255).convert('RGB')
    try:
        def alias(raw):
            value=raw.casefold().translate(_CURSIVE_VISUAL).replace('z','з')
            return re.sub(r'^ну','пи',value)
        reads={language:[recognize_crop(ImageOps.expand(image,border=8,fill=fill),language=language)[0]
                         for image,fill in ((mask,255),(crop,0))] for language in ('cyrillic','eslav')}
        if not all(any(re.fullmatch(r'пиздеи(?:о)?',alias(raw)) for raw in variants) for variants in reads.values()):return line
        independent=[]
        for variant,fill in ((crop,0),(mask,255)):
            for psm in ('7','13'):
                independent.extend(w['text'].casefold() for w in tesseract_ocr(
                    ImageOps.expand(variant,border=10,fill=fill),psm=psm,include_glyphs=False))
        if not any(re.search(r'пизде',text) for text in independent):return line
    except (LineOCRError,OSError,RuntimeError):return line
    resolved=dict(word,normalized='пиздец',profane=True,contextual_correction='cursive_script_consensus')
    return dict(line,words=[resolved],uncertain=True,contextual_correction='cursive_script_consensus')


def _initial_cursive_recheck(line,source,target):
    """Confirm a visual first-letter alias with two contrast reads and suffix evidence."""
    import cv2,numpy as np
    from PIL import Image,ImageOps
    from image_censor import tesseract_ocr
    l,t,r,b=line['box'];h=b-t
    if h<12 or r-l<1.6*h:return line
    # Remove one pixel of detector padding, preserving the original boxes.
    x1,y1=l+1,t+max(1,round(h*.025))
    x2,y2=r,b-max(1,round(h*.015))
    if x2<=x1 or y2<=y1:return line
    crop=source.crop((x1,y1,x2,y2)).convert('RGB')
    pixels=np.asarray(crop)
    grey=cv2.cvtColor(pixels,cv2.COLOR_RGB2GRAY)
    rim=np.concatenate((pixels[0],pixels[-1],pixels[:,0],pixels[:,-1]))
    background=tuple(int(x) for x in np.median(rim,axis=0))
    # Raw fill colour, scaled glyphs and two greyscale masks complement
    # each other on outlined/lightly coloured cursive lettering.
    scale=crop.resize((crop.width*2,crop.height*2),Image.Resampling.LANCZOS)
    masks=[]
    for threshold,close in ((100,False),(170,True),(100,True)):
        ink=np.uint8(grey<threshold)*255
        if close:ink=cv2.morphologyEx(ink,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        masks.append(Image.fromarray(255-ink).convert('RGB'))
    border=max(4,round(h*.08))
    variants=[ImageOps.expand(crop,border=border,fill=background),
              ImageOps.expand(scale,border=border,fill=background)]
    variants.extend(ImageOps.expand(mask,border=border,fill=255) for mask in masks)
    # On a narrow caption the detector may include nearly the whole
    # canvas. A full-lane read with slightly wider context avoids cutting
    # the decorative initial or terminal descender on these small images.
    full=source.crop((max(0,l-2),max(0,t-1),min(source.width,r+2),min(source.height,b+1))).convert('RGB')
    variants.extend((full,full.resize((full.width*2,full.height*2),Image.Resampling.LANCZOS)))
    def key(text):
        # d is a common mixed-script reading of cursive д. The final
        # comparison still requires the entire remaining root and ending.
        return ''.join(char for char in text.casefold().translate(_CURSIVE_VISUAL).replace('d','д').replace('z','з') if char.isalnum())
    direct=[];independent=[]
    try:
        for variant in variants:
            text,confidence=recognize_crop(variant,language='cyrillic')
            if text.strip().casefold().startswith('п') and key(text)==target and confidence>=.50:
                direct.append(confidence)
            other,other_confidence=recognize_crop(variant,language='eslav')
            if other_confidence>=.35:independent.append(key(other))
            if len(direct)>=2 and max(direct)>=.56 and any(
                    value.endswith(target[1:]) and len(value)<=len(target)+1 for value in independent):break
        if len(direct)<2 or max(direct)<.56:return line
        suffix=target[1:]
        # A separate OCR recognizer must preserve the whole suffix.
        # If both recognizers disagree, try Tesseract before accepting.
        if not any(value.endswith(suffix) and len(value)<=len(target)+1 for value in independent):
            for variant in (variants[0],variants[-1]):
                pixels2=variant.resize((variant.width*2,variant.height*2),Image.Resampling.LANCZOS)
                independent.extend(key(hit['text']) for hit in tesseract_ocr(pixels2,psm='7',include_glyphs=False)
                                   if hit.get('confidence',0)>=.20)
        if not any(value.endswith(suffix) and len(value)<=len(target)+1 for value in independent):return line
    except (LineOCRError,OSError,RuntimeError):return line
    word=dict(line['words'][0],normalized=target,profane=True,contextual_correction='cursive_initial_consensus',
              correction_confidence=round(max(direct),4))
    return dict(line,words=[word],uncertain=True,contextual_correction='cursive_initial_consensus')


def _warm_caption_recheck(line, source):
    """Confirm and localize warm-colored opaque text separately from its shadows."""
    if len(line['words'])!=1 or not line['words'][0]['profane']:
        return line
    import cv2,numpy as np
    from PIL import Image,ImageOps
    l,t,r,b=line['box'];h=b-t;w=r-l
    if h<26 or w<1.6*h:return line
    word=line['words'][0];old=normalize_token(word['normalized'])
    if not re.fullmatch(r'[а-я]{3,24}',old):return line
    local=np.asarray(source.crop((l,t,r,b))).astype(np.int16)
    if local.size==0:return line
    warm=(local[:,:,0]-local[:,:,2]>23)&(local[:,:,0]>80)&(local[:,:,1]>45)
    dark=float(np.mean(local.max(axis=2)<48))
    # A thin, colored script on a dark field is a solid fill, not a hollow
    # dark glyph with a golden border. Require actual OCR support for the mask.
    if dark>.65 and .025<=warm.mean()<=.30:
        mask=Image.fromarray(np.uint8(~warm)*255).convert('RGB')
        try:
            reads=[recognize_crop(ImageOps.expand(mask,border=8,fill=255),language=lang)
                   for lang in ('cyrillic','eslav')]
        except LineOCRError:return line
        if all(normalize_token(re.sub(r'[^а-яё]','',text.casefold()))==old and confidence>=.55 for text,confidence in reads):
            return dict(line,front_ink={'kind':'script','red':80,'green':45,'chroma':23,'box':[l,t,r,b]})
    # The expensive extra reads apply only to large, bright warm foregrounds
    # with a strongly bounded source word (including extruded lettering).
    bright=(local[:,:,0]>170)&(local[:,:,1]>105)&(local[:,:,0]-local[:,:,2]>23)
    if h<65 or bright.mean()<.11:return line
    x1=max(0,l-round(.10*h));y1=max(0,t-round(.10*h))
    x2=min(source.width,r+round(.65*h));y2=min(source.height,b+round(.06*h))
    rgb=np.asarray(source.crop((x1,y1,x2,y2))).astype(np.int16)
    results={};geometry={}
    for rr,gg in ((170,105),(190,125)):
        ink=(rgb[:,:,0]>rr)&(rgb[:,:,1]>gg)&(rgb[:,:,0]-rgb[:,:,2]>23)
        _,labels,stats,_=cv2.connectedComponentsWithStats(ink.astype(np.uint8),8)
        keep=[i for i,(cx,cy,cw,ch,area) in enumerate(stats[1:],1)
              if ch>=h*.22 and cw<=rgb.shape[1]*.70 and area>=h*h*.007]
        if len(keep)<2:continue
        med=np.median(stats[keep,1]+stats[keep,3]);height=np.median(stats[keep,3])
        keep=[i for i in keep if abs(stats[i,1]+stats[i,3]-med)<=.35*height]
        if len(keep)<2:continue
        yy,xx=np.where(np.isin(labels,keep))
        box=[int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)]
        if box[2]-box[0]<w*.60 or box[3]-box[1]<h*.30:continue
        if box[0]+x1>l+w*.30 or box[2]+x1<r-w*.32:continue
        margin=round(h*.10)
        bounds=(max(0,box[0]-margin),max(0,box[1]-margin),min(rgb.shape[1],box[2]+margin),min(rgb.shape[0],box[3]+margin))
        mask=Image.fromarray(np.uint8(~ink)*255).convert('RGB')
        geometry[(rr,gg)]=[box[0]+x1,box[1]+y1,box[2]+x1,box[3]+y1]
        for layout,picture in (('tight',mask.crop(bounds)),('full',mask)):
            for lang in ('cyrillic','eslav'):
                try:text,confidence=recognize_crop(ImageOps.expand(picture,border=8,fill=255),language=lang)
                except LineOCRError:continue
                key=normalize_token(text.strip())
                if confidence<.50 or not re.fullmatch(r'[а-я]{3,24}',key):continue
                if len(key)==len(old)+1 and geometry[(rr,gg)][2]>r+h*.08:
                    changed=[{a,b} for a,b in zip(key[:-1],old) if a!=b]
                    if len(changed)<=1 and all(pair in ({'ш','п'},{'и','й'}) for pair in changed):
                        key=old+key[-1]
                if not is_profanity(key):continue
                if not (key==old or key.startswith(old) and len(key)==len(old)+1):continue
                results.setdefault(key,[]).append((lang,confidence,rr,gg,layout,text.strip()))
    winners=[(key,reads) for key,reads in results.items() if len({r[0] for r in reads})==2]
    if len(winners)!=1:return line
    key,reads=winners[0]
    # More selective face mask separates the front from the warm extrusion.
    best=max(reads,key=lambda row:(row[2],row[1]))
    rr,gg=best[2:4];front=geometry[(rr,gg)]
    text=key.upper() if best[5].isupper() or line['text'].isupper() else key
    a,u,c,v=front
    # Keep a small source margin for antialiasing and the physical side face.
    margin=max(4,round((v-u)*.055));box=[max(0,a-margin),max(0,u-margin),min(source.width,c+margin),min(source.height,v+margin)]
    x,y,xr,yb=box
    resolved=_make_line(text,[[x,y],[xr,y],[xr,yb],[x,yb]],max(line['confidence'],best[1]),[],source.width,source.height,1,1,'warm_face_consensus')
    if resolved is None:return line
    resolved['front_ink']={'kind':'display','red':rr,'green':gg,'chroma':23,'box':front}
    resolved['alternatives']=[*line.get('alternatives',[]),{'text':line['text'],'confidence':line['confidence'],'engine':line['engine']}]
    resolved['contextual_correction']='warm_face_consensus'
    return resolved


def _display_polygon(source,box,default):
    import cv2,numpy as np
    l,t,r,b=box;height=b-t
    grey=np.asarray(source.convert('L'))[t:b,l:r]
    edge=np.abs(cv2.Sobel(grey,cv2.CV_32F,1,0,ksize=3))
    rows=edge.mean(axis=1)
    active=np.flatnonzero(rows>max(float(rows.max())*.24,5.))
    if len(active) and active[-1]-active[0]>=height*.35:
        top=max(t,t+int(active[0])-2);bottom=min(b,t+int(active[-1])+3)
        columns=edge[top-t:bottom-t].mean(axis=0)
        xs=np.flatnonzero(columns>max(float(columns.max())*.18,5.))
        if len(xs):
            left=max(l,l+int(xs[0])-2);right=min(r,l+int(xs[-1])+3)
            return [[left,top],[right,top],[right,bottom],[left,bottom]]
    return default


def _display_line(text,polygon,confidence,source):
    # The stretched recognizer supplies a complete line. Partition its
    # confirmed outer bounds into individual glyph units so lexical spans
    # retain usable geometry when the original detector split the letters.
    units=[(char,confidence,_partition_polygon(polygon,i,len(text)))
           for i,char in enumerate(text)]
    return _make_line(text,polygon,confidence,units,source.width,source.height,1.,1.,'condensed_consensus')


def _condensed_recheck_lines(lines, source):
    """Re-read very narrow display lettering at a more natural aspect ratio."""
    from PIL import Image
    result=[]
    for line in lines:
        l,t,r,b=line['box'];height=b-t
        letters=sum(c.isalpha() for c in line['text'])
        if (height<45 or letters<5 or (r-l)/(height*letters)>.40
                or any(w['profane'] for w in line['words'])):
            result.append(line);continue
        pad=max(2,round(height*.025))
        crop=source.crop((max(0,l-pad),max(0,t-pad),min(source.width,r+pad),min(source.height,b+pad)))
        crop=crop.resize((round(crop.width*2.2),crop.height),Image.Resampling.LANCZOS)
        try:
            reads=[recognize_crop(crop,language=lang) for lang in ('cyrillic','eslav')]
        except LineOCRError:
            result.append(line);continue
        a,btext=(text.strip() for text,_ in reads)
        if (min(score for _,score in reads)<.85 or _key(a)!=_key(btext)
                or not any(is_profanity(normalize_profanity(w)) for w in a.split())):
            result.append(line);continue
        # Detector boxes around condensed lettering can include a large
        # vertical margin. Locate the band containing the vertical strokes.
        polygon=_display_polygon(source,line['box'],line['polygon'])
        confidence=min(score for _,score in reads)
        repaired=_display_line(a,polygon,confidence,source)
        if repaired:
            repaired['uncertain']=True
            repaired['contextual_correction']='condensed_consensus'
            result.append(repaired)
        else:result.append(line)
    return result


def _recover_condensed_display(lines,source):
    """Recover tall display text fragmented by the normal detector."""
    import numpy as np
    import cv2
    from PIL import Image
    if any(w['profane'] for l in lines for w in l['words']):return lines
    gray=np.asarray(source.convert('L'));h,w=gray.shape
    if min(h,w)<80:return lines
    edge=cv2.Canny(gray,70,150)
    length=max(12,round(h*.10))
    vertical=cv2.morphologyEx(edge,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_RECT,(1,length)))
    _,_,stats,_=cv2.connectedComponentsWithStats(vertical)
    strokes=[(int(x),int(y),int(a),int(b)) for x,y,a,b,_ in stats[1:] if b>=length and a<w*.12]
    if not any(sum(y<=row<y+b for _,y,_,b in strokes)>=6 for row in range(0,h,max(1,length//3))):return lines
    stretched=source.resize((source.width*2,source.height),Image.Resampling.LANCZOS)
    reads=[]
    try:
        for lang in ('cyrillic','eslav'):
            bgr=np.ascontiguousarray(np.asarray(stretched)[:,:,::-1])
            raw=_engine(lang)(bgr,use_det=True,use_cls=False,use_rec=True,
                             return_word_box=True,return_single_char_box=True)
            reads.append(_read_result(raw,source.width,source.height,2.,1.,lang))
    except (LineOCRError,RuntimeError,ValueError):return lines
    recovered=[]
    for a in reads[0]:
        if a['confidence']<.8 or not any(w['profane'] for w in a['words']):continue
        if not any(b['confidence']>=.8 and _key(a['text'])==_key(b['text']) and
                   _overlap(a['box'],b['box'])>=.6 for b in reads[1]):continue
        polygon=_display_polygon(source,a['box'],a['polygon'])
        row=_display_line(a['text'],polygon,a['confidence'],source)
        if row:row['uncertain']=True;recovered.append(row)
    if not recovered:return lines
    return [l for l in lines if not any(_overlap(l['box'],r['box'])>=.6 for r in recovered)]+recovered


def recognize_lines(image) -> list[dict]:
    """Read text and character boxes from a Pillow image, without network I/O.

    Each line includes original text, its polygon/box, confidence, ordered
    glyphs with source string offsets, and complete lexical word spans. The
    Multiple recognizers and contrast variants are used on suspicious lines
    or empty detections; common confident dictionary words use one pass.
    An empty list means no regions were detected, while typed errors indicate
    that the engine itself was unavailable or failed.
    """
    source = _rgb_image(image)
    width, height = source.size
    if width <= 0 or height <= 0:
        return []
    with _ENGINE_LOCK:
        try:
            primary = _run(source, 'cyrillic', width, height)
            for line in primary:
                line['uncertain'] = line['confidence'] < .72 or not line['geometry_complete']
            if not _needs_retry(primary):
                return _recover_condensed_display(_condensed_recheck_lines(_color_recheck_lines(_merge_easy(_dedupe(primary),source),source),source),source)
            try:
                # Upscale small stickers in a second detection pass when no
                # text was found, while keeping all coordinates source-relative.
                factor = min(2., 1400/max(width,height)) if not primary and max(width,height) < 1400 else 1.
                alternate = _run(source, 'eslav', width, height, scale=factor)
            except LineOCRUnavailable:
                # The primary recognizer is still usable in portable installs
                # where only the mandatory detector and Cyrillic weights exist.
                return _recover_condensed_display(_condensed_recheck_lines(_color_recheck_lines(_merge_easy(_dedupe(primary),source),source),source),source)
            for line in alternate:
                line['uncertain'] = line['confidence'] < .72 or not line['geometry_complete']
            merged = _merge_recognizers(primary, alternate)
            if not merged or any(_suspicious(line) and (line['confidence'] < .78 or not any(w['profane'] for w in line['words'])) for line in merged):
                try:
                    enhanced = _run(_enhanced_image(source,image), 'cyrillic', width, height,
                                    scale=max(1.,min(1.5,1600/max(width,height))))
                    merged = _merge_recognizers(merged,enhanced)
                except LineOCRUnavailable:
                    pass
            if _needs_scale_retry(merged) and max(width,height)<1280:
                try:
                    scaled = _run(source, 'cyrillic', width, height,
                                  scale=min(2.,1600/max(width,height)))
                    # No uncorroborated unrelated regions: the retry is for
                    # words already observed by the first detector.
                    scaled=[line for line in scaled if any(_overlap(line['box'],old['box'])>=.60 for old in merged)]
                    merged = _merge_recognizers(merged,scaled)
                except LineOCRUnavailable:
                    pass
            return _recover_condensed_display(_condensed_recheck_lines(_color_recheck_lines(_merge_easy(merged,source),source),source),source)
        except LineOCRError:
            raise
        except Exception as exc:
            raise LineOCRError('Local RapidOCR inference failed') from exc


def recognize_crop(image, *, language='cyrillic') -> tuple[str, float]:
    """Read an already-rectified single line, in local rec-only mode."""
    if language not in {'cyrillic', 'eslav'}:
        raise ValueError('Unknown local OCR recognition language')
    import numpy as np
    bgr = np.ascontiguousarray(np.asarray(_rgb_image(image))[:, :, ::-1])
    with _ENGINE_LOCK:
        try:
            result = _engine(language)(bgr, use_det=False, use_cls=False, use_rec=True,
                                       return_word_box=False, return_single_char_box=False)
            texts = getattr(result, 'txts', None)
            scores = getattr(result, 'scores', None)
            if texts is None or not len(texts):
                return '', 0.0
            return str(texts[0]), _score(scores[0] if scores is not None and len(scores) else 0)
        except LineOCRError:
            raise
        except Exception as exc:
            raise LineOCRError('Local RapidOCR crop recognition failed') from exc
