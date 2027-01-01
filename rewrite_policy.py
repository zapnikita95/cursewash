"""Conservative, explicit approvals for optional automatic rewriting.

Model drafts alone are not semantic verification. Unsupported or ambiguous
cases return None so the existing blur remains in place.
"""
from __future__ import annotations
import json,re
from pathlib import Path
from russian_profanity import profanity_spans,normalize_token,is_elongated_blya,emphatic_profanity

ROOT=Path(__file__).resolve().parent
FEEDBACK=ROOT/'approved_rewrite_feedback.json'

def _normal(value):
 value=str(value).strip().casefold().replace('ё','е')
 value=re.sub(r'\s+',' ',value)
 return re.sub(r'\s*[-–—]\s*','-',value)

def _case_like(replacement, target):
 if target.isupper():return replacement.upper()
 if target[:1].isupper() and target[1:].islower():return replacement[:1].upper()+replacement[1:]
 return replacement

def trusted_replacement(context:str,target:str,feedback_path:Path=FEEDBACK):
 """Return an independently approved replacement, else None.

 Context-free expletives are supported only in interjection position.
 Approved phrases are source-bound to the user's explicit correction and
 apply by text, never by sticker ID or file path.
 """
 if not isinstance(context,str) or not isinstance(target,str):return None
 source=_normal(context);target_norm=_normal(target)
 if not source or not target_norm or not profanity_spans(target_norm):return None
 positions=[m.start() for m in re.finditer(re.escape(target_norm),source)]
 if len(positions)!=1:return None
 start=positions[0];end=start+len(target_norm)
 if (start>0 and source[start-1].isalpha()) or (end<len(source) and source[end].isalpha()):return None
 # This is a general discourse-marker rule, not a sticker-specific mapping.
 # Do not replace the same sequence when it is embedded as a noun/insult.
 match=re.fullmatch(r'([а-яё]+)([,!.?…:;]{0,3})',target_norm)
 if match and match.group(1) in {'бля','блять','блядь'} and start==0:
  core,punctuation=match.groups();rest=source[end:]
  if punctuation or (not rest and core=='бля') or re.match(r'^\s*[,!.?…:;]',rest):
   return {'replacement':_case_like('блин',target.rstrip(',!.?…:;'))+punctuation,'basis':'interjection'}
 try:
  data=json.loads(Path(feedback_path).read_text(encoding='utf8'))
 except (OSError,ValueError,TypeError):return None
 if data.get('version')!=1 or not isinstance(data.get('entries'),list):return None
 for item in data['entries']:
  if not isinstance(item,dict) or not str(item.get('origin','')).startswith('explicit_owner_feedback_'):continue
  if _normal(item.get('source',''))!=source:continue
  display=re.sub(r'\s+',' ',str(item.get('replacement','')).strip().casefold())
  display=re.sub(r'\s*[-–—]\s*','-',display)
  rewritten=_normal(display)
  prefix,suffix=source[:start],source[end:]
  if not rewritten.startswith(prefix) or (suffix and not rewritten.endswith(suffix)):continue
  finish=len(rewritten)-len(suffix) if suffix else len(rewritten)
  repl=display[len(prefix):finish].strip()
  if not repl or profanity_spans(repl) or not re.fullmatch(r'[а-яё]+(?:[ -][а-яё]+){0,2}',repl):continue
  return {'replacement':_case_like(repl,target),'basis':'owner_approved_phrase'}
 return None

# Semantic class for insults directed at people. The local model still chooses
# the wording on the fly; the class rejects unrelated nouns and adjectives.
_INSULT_STEMS=re.compile(r'(?:пид[оа]рас|пид[оа]р|су(?:к|ч)|муд(?:ак|ил)|долб[оа][её]б)',re.I)
_INDIFFERENCE_FORMS=re.compile(r'пох(?:[уе][ий]|ую|уям)?',re.I)
_SURPRISE_STEM=re.compile(r'^(?:а|о)ху(?:ел[аио]?|ели|еть|ею|еешь|еет|еем|еете|еют|ева(?:ть|л[аио]?|ли|ю|ешь|ет|ем|ете|ют)|евш(?:ий|ая|ее|ие))$',re.I)
_SURPRISE_LEMMAS={'обалдеть','удивиться','ошалеть','обомлеть','опешить','остолбенеть','обнаглеть','спятить','очуметь'}
_INJURY_LEMMAS={'люли','люль','взбучка','трёпка','трепка','оплеуха','тумак','нагоняй','побои'}
_INSULT_LEMMAS={'дуралей','гад','гадина','подлец','подонок','мерзавец','мерзавка','негодяй','негодница','прохвост','урод','клоун','хам','злодей','грубиян','жулик','сволочь','балбес','болван','придурок'}


# The coarse lexicon intentionally recognizes roots even when the ordinary
# morphology dictionary does not know the spelling or declension. Match whole
# noun forms against real proxy paradigms before guessing word boundaries.
# stem, grammatical proxy lemma, proxy stem, neutral equivalents, class
_NOUN_FAMILIES=(
 ('(?:ебл[её]т|ебальник)','билет','билет',('лицо','морда','физиономия','фейс','лик'),'face'),
 ('ебал','зеркало','зеркал',('лицо','морда','физиономия','фейс','лик'),'face'),
 ('п[ие]зд[оа]бол','болтун','болтун',('болтун','врун','лжец','лгун','брехун','обманщик','пустослов','балабол'),'liar'),
 ('п[ие]зд[оа]больщик','сапожник','сапожник',('болтун','врун','лжец','лгун','брехун','обманщик','пустослов'),'liar'),
 ('п[ие]зд[оа]болк','болтушка','болтушк',('болтушка','лгунья','врунья','обманщица'),'liar'),
 ('(?:херо|хрено)плет','поэт','поэт',('болтун','врун','лжец','лгун','брехун','пустослов'),'liar'),
 ('хуеплет','поэт','поэт',('болтун','врун','лжец'),'liar'),
 ('п[ие]здун','болтун','болтун',('врун','болтун','лгун'),'liar'),
 ('наебщик','сапожник','сапожник',('мошенник','обманщик'),'liar'),
 ('наебщиц','работница','работниц',('обманщица','мошенница'),'liar'),
 ('(?:про|разъ)ебщик','сапожник','сапожник',('растяпа','разгильдяй'),'clumsiness'),
 ('объебщик','сапожник','сапожник',('обманщик','мошенник'),'liar'),
 ('(?:на|объ)ебалов','зеркало','зеркал',('враньё','мошенничество'),'deception'),
 ('п[ие]здюган','клоун','клоун',('сопляк','балбес'),'insult'),
 ('п[ие]здолиз','подхалим','подхалим',('подхалим','подлиза'),'flatterer'),
 ('п[ие]здорван','молодец','молод',('негодяй','мерзавец'),'insult'),
 ('блядунь','колдунья','колдунь',('ветреница','гуляка'),'insult'),
 ('мудачк','болтушка','болтушк',('дурочка','гадина'),'insult'),
 ('гандончик','клоун','клоун',('болван','мерзавец'),'insult'),
 ('муд','пень','п',('болван',),'insult'),
 ('расп[ие]здяйств','разгильдяйство','разгильдяйств',('разгильдяйство','безалаберность'),'nonsense'),
 ('п[ие]здюлин','оплеуха','оплеух',('оплеуха','пощёчина'),'injury'),
 ('блядств','бесчинство','бесчинств',('бесчинство','распутство'),'nonsense'),
 ('блядун','болтун','болтун',('гуляка','ловелас'),'insult'),
 ('блядин','гадина','гадин',('гадина','мерзавка'),'insult'),
 ('мудачь','дурачьё','дурачь',('дурачьё','хамьё'),'insult'),
 ('п[ие]здеж','нож','нож',('обман','вымысел','враньё','ложь'),'deception'),
 ('долб[оа]еб','клоун','клоун',('болван','балбес','дурак','придурок','дуралей'),'insult'),
 ('мудоеб','клоун','клоун',('болван','балбес','дурак','придурок'),'insult'),
 ('(?:долбо|мудо)ебк','болтушка','болтушк',('дурочка','глупышка','гадина'),'insult'),
 ('(?:пид[оа]рас|пид[оа]р|пидр|пид[еэ]раст)','клоун','клоун',('мерзавец','подлец','гад','негодяй'),'insult'),
 ('(?:мудак|говнюк|педик|п[ие]здюк)','дурак','дурак',('болван','дурак','гад','мерзавец'),'insult'),
 ('(?:мудозвон|еблан|г[ао]ндон|херо(?:грыз|сос)|хреногрыз)','клоун','клоун',('болван','мерзавец','гад','негодяй'),'insult'),
 ('уеб','выродок','вырод',('придурок','мерзавец','негодяй','подонок','гад'),'insult'),
 ('мудил','задира','задир',('болван','дурак','гадина','тупица'),'insult'),
 ('(?:сук|сучк|сучар|шлюх)','собака','собак',('гадина','мерзавка','негодница','подлянка'),'insult'),
 ('бляд','медаль','медал',('гадина','мерзавка','негодница'),'insult'),
 ('(?:хуйл|хуепутал)','хамло','хамл',('хамло','трепло','чучело'),'insult'),
 ('хуил','задира','задир',('грубиян','хам','гадина'),'insult'),
 ('(?:жопо|срако)лиз','подхалим','подхалим',('подхалим','льстец','лизоблюд'),'flatterer'),
 ('(?:жопо|срако)голов','клоун','клоун',('болван','дурак','балбес'),'insult'),
 ('(?:жопо|срако)рук','сапожник','сапожник',('растяпа','неумеха'),'clumsiness'),
 ('(?:дро)чегон','клоун','клоун',('бездельник','лодырь'),'insult'),
 ('(?:хуй|хер)н','земля','земл',('ерунда','чушь','фигня','дрянь'),'nonsense'),
 ('(?:херовин|залуп|манд)','малина','малин',('дрянь','ерунда','гадость'),'nonsense'),
 ('г[оа]вн','барахло','барахл',('барахло','дерьмо','дрянь'),'nonsense'),
 ('п[ие]здец','клоун','клоун',('кошмар','ужас','конец','крах'),'disaster'),
 ('похуизм','оптимизм','оптимизм',('равнодушие','безразличие'),'indifference'),
 ('похуист','оптимист','оптимист',('пофигист','равнодушный'),'indifference'),
 ('расп[ие]здя','разгильдяй','разгильдя',('разгильдяй','лентяй','балбес'),'insult'),
 ('(?:долбо|мудо)ебин','малина','малин',('тупица','гадина','дурак'),'insult'),
 ('ебланищ','чудище','чудищ',('чучело','чудище','тупица'),'insult'),
 ('п[ие]здохлюп','клоун','клоун',('болван','нытик','гад'),'insult'),
 ('п[ие]дераст','клоун','клоун',('мерзавец','подлец','негодяй'),'insult'),
 ('ху','край','кра',('фиг','черт','член'),'anatomy'),
 ('хер','клоун','клоун',('фиг','черт'),'expletive'),
 ('подъеб','клоун','клоун',('подкол','выпад'),'mockery'),
 ('(?:подъ|под)ебк','болтушка','болтушк',('подколка','насмешка'),'mockery'),
 ('заеб','клоун','клоун',('бзик','каприз'),'fixation'),
 ('заебк','болтушка','болтушк',('заморочка','прихоть'),'fixation'),
 ('выебк','болтушка','болтушк',('выходка','выкрутас'),'showing_off'),
 ('разъеб','клоун','клоун',('разнос','разгром'),'destruction'),
 ('ебк','болтушка','болтушк',('близость','возня','жесть','мощь'),'activity'),
 ('п[ие]здоблядств','барахло','барахл',('безобразие','бесчинство'),'nonsense'),
 ('залупоглази','здание','здани',('косоглазие','кривой взгляд'),'appearance'),
 ('спермобак','бак','бак',('резервуар','бак'),'container'),
 ('спермоглот','клоун','клоун',('глотатель','пошляк'),'activity'),
 ('спермоед','клоун','клоун',('едок','пошляк'),'activity'),
 ('спермослив','клоун','клоун',('слив','отстойник'),'container'),
 ('спермоприемник','сапожник','сапожник',('приемник','резервуар'),'container'),
 ('сперможор','клоун','клоун',('обжора','едок'),'activity'),
 ('спермолиз','клоун','клоун',('лизоблюд','пошляк'),'insult'),
)
_NOUN_DIMENSIONS=frozenset({'sing','plur','nomn','gent','datv','accs','ablt','loct','voct','gen2','loc2'})


from functools import lru_cache


@lru_cache(maxsize=1)
def _noun_patterns(morph):
 # Derive endings and alternatives from ordinary dictionary words. This also
 # handles fleeting vowels (уёб-ок/ка, пизд-ец/ца) and ambiguous genitive vs.
 # animate accusative, instead of treating the obscene surface as a name.
 families=[]
 for stem,proxy,prefix,lemmas,category in _NOUN_FAMILIES:
  suffixes={}
  for parsed in morph.parse(proxy):
   if parsed.tag.POS!='NOUN' or parsed.normal_form!=proxy:continue
   for form in parsed.lexeme:
    word=form.word.replace('ё','е')
    if not word.startswith(prefix):continue
    features=frozenset(form.tag.grammemes)&_NOUN_DIMENSIONS
    if not features:continue
    suffixes.setdefault(word[len(prefix):],set()).add(features)
  if suffixes:
   endings='|'.join(re.escape(x) for x in sorted(suffixes,key=len,reverse=True))
   families.append((re.compile(r'(?:'+stem+r')(?P<ending>'+endings+r')$'),suffixes,lemmas,category))
 return families


@lru_cache(maxsize=512)
def _noun_form(token,morph):
 word=token.casefold().replace('ё','е')
 for pattern,suffixes,lemmas,category in _noun_patterns(morph):
  match=pattern.fullmatch(word)
  if match:
   allowed=set(lemmas)
   if category=='insult':allowed.update(_INSULT_LEMMAS)
   return category,lemmas,frozenset(allowed),tuple(sorted(suffixes[match.group('ending')],key=lambda tags:(
    # Prefer nominative when the OCR text has no grammatical context.
    'nomn' not in tags,'gent' not in tags,'accs' not in tags,tuple(sorted(tags)))))
 return None



def _noun_intent(token,prefix,suffix,morph):
 form=_noun_form(token,morph)
 if not form:return None
 word=token.casefold().replace('ё','е')
 if form[0]=='face':
  previous=re.findall(r'[а-яё]+',prefix.casefold())
  following=re.findall(r'[а-яё]+',suffix.casefold())
  # The identical past-tense verb forms are not anatomical nouns unless
  # their context explicitly establishes that role.
  if word in {'ебал','ебала'}:
   genitive_governor={'нет','без','от','до','около','из','у','с','со','после','для',
                      'много','мало','несколько','этого','твоего','моего','своего','нашего','вашего'}
   genitive_modifier=bool(previous and any(p.tag.POS=='ADJF' and p.tag.case=='gent'
                                          for p in morph.parse(previous[-1])))
   if not (previous and previous[-1] in genitive_governor or genitive_modifier):return None
  if word=='ебало' and previous and previous[-1] in {'оно','оно-то'} and following:
   return None
  # A stand-alone nominal predicate/direct address can denote the person.
  # Otherwise the word retains its anatomical role, even beside pronouns.
  if previous and previous[-1] in {'ты','вы','он','она','эй','слышь'} and (
      not following or suffix.lstrip().startswith(',')):
   return ('insult',('наглец','болван','дурак'),frozenset(_INSULT_LEMMAS|{'наглец','дурак'}),form[3])
  if previous and any(w in {'завали','закрой','запаяй','заткни'} for w in previous[-2:]):
   return ('face',('рот',),frozenset({'рот'}),form[3])
  return form
 # These whole words often serve as interjections rather than nouns. The
 # existing contextual rules for them retain priority over declension.
 if word=='блядь' and _is_blya_interjection(word,prefix,suffix,morph):return None
 if word in {'блядь','сука'}:
  if (not re.search(r'[а-яё]',prefix+suffix,re.I) or suffix.lstrip().startswith((',', '!', '?')) or
      re.search(r'\b(?:ч[её]|что|ну|да)\W*$',prefix,re.I)):return None
 if form[0]=='disaster' and word in {'пиздец','пездец'}:
  previous=re.search(r'([а-яё]+)\W*$',prefix,re.I)
  if not previous or not any(p.tag.POS=='ADJF' for p in morph.parse(previous.group(1))):return None
 return form


def _noun_matching(replacement,form,morph):
 if not form or not re.fullmatch(r'[а-яё]+',replacement,re.I):return False
 _,_,allowed,features=form
 return any(parsed.tag.POS=='NOUN' and parsed.normal_form.replace('ё','е') in {w.replace('ё','е') for w in allowed} and
            any(set(f)<=set(parsed.tag.grammemes) for f in features)
            for parsed in morph.parse(replacement))


def _noun_inflected(form,prefix,suffix,morph,preferred=()):
 """Keep the grammatical role and inflect a valid semantic alternative."""
 from censor_rewrite import _agreement_mismatch,_contextual_syntax_mismatch,_known_checker
 checker=_known_checker()
 _,lemmas,allowed,features=form
 previous=re.search(r'([а-яё]+)\W*$',prefix,re.I)
 # Only unambiguous prepositions constrain an otherwise ambiguous ending.
 gov={'к':'datv','ко':'datv','без':'gent','для':'gent','из':'gent','от':'gent',
      'до':'gent','у':'gent','после':'gent','против':'gent','около':'gent',
      'над':'ablt','перед':'ablt','при':'loct','о':'loct','об':'loct'}
 required=gov.get(previous.group(1).casefold()) if previous else None
 selected=tuple(f for f in features if required in f) if required else features
 if not selected:selected=features
 for lemma in dict.fromkeys((*preferred,*lemmas)):
  if lemma.replace('ё','е') not in {word.replace('ё','е') for word in allowed}:continue
  for parsed in morph.parse(lemma):
   if parsed.tag.POS!='NOUN' or parsed.normal_form.replace('ё','е')!=lemma.replace('ё','е'):continue
   for f in selected:
    inflected=parsed.inflect(set(f))
    if not inflected:continue
    candidate=inflected.word
    if ((checker is None or checker(candidate)) and not profanity_spans(candidate) and _noun_matching(candidate,form,morph) and
        not _agreement_mismatch(prefix,candidate) and
        not _contextual_syntax_mismatch(candidate,suffix)):
     return candidate
 return None


def _repair_noun_candidate(replacement,form,prefix,suffix,morph):
 # The model often proposes the right lemma in nominative instead of the
 # required genitive/accusative. Repair only a dictionary synonym of the
 # source noun's semantic family; leave format/profanity errors rejected.
 if not form or not re.fullmatch(r'[а-яё]+',replacement,re.I):return None
 preferred=[p.normal_form for p in morph.parse(replacement)
            if p.tag.POS=='NOUN' and p.normal_form.replace('ё','е') in {word.replace('ё','е') for word in form[2]}]
 if not preferred:return None
 return _noun_inflected(form,prefix,suffix,morph,preferred=preferred)


def _correct_ocr_adjective_tail(token):
 """Repair common OCR split of й and a terminal punctuation digit."""
 token=re.sub(r'(?<=[а-яё])\d{1,2}$','',token,flags=re.I)
 return re.sub(r'([ыи])ь[иы]$',lambda m:m.group(1)+'й',token,flags=re.I)

def _correct_noisy_surprise(token):
 """Repair at most two inserted OCR characters in known inflected stems."""
 endings=('ел','ела','ело','ели','еть','ею','еешь','еет','еем','еете','еют',
          'евать','евал','евала','евало','евали','еваю','еваешь','евает',
          'еваем','еваете','евают','евший','евшая','евшее','евшие')
 if 'ху' not in token or len(token)<4 or _INDIFFERENCE_FORMS.fullmatch(token):return token
 candidates=[lead+'ху'+ending for lead in ('а','о') for ending in endings]
 def distance(a,b):
  prev=list(range(len(b)+1))
  for i,x in enumerate(a,1):
   row=[i]
   for j,y in enumerate(b,1):row.append(min(row[-1]+1,prev[j]+1,prev[j-1]+(0 if x==y else 2)))
   prev=row
  return prev[-1]
 scores=[(distance(token,c),c) for c in candidates]
 best=min(x[0] for x in scores);winners=[c for d,c in scores if d==best]
 return winners[0] if best<=2 and len(winners)==1 else token


_ADJECTIVE_ROOTS=(
 (r'(?:хуев|херов)',('паршивый','плохой')),
 (r'охуенн',('отличный','потрясающий')),
 (r'(?:ебанут|п[ие]зданут)',('чокнутый','сумасшедший')),
 (r'(?:ебан|ебуч|блядск|мудацк|долбоебск)',('дурацкий','глупый')),
 (r'выебист',('дерзкий','заносчивый')),
 (r'(?:жопо|срако)рук',('неумелый','неловкий')),
 (r'хуекрыл',('чудной','странный')),
 (r'уебищн',('уродливый','страшный')),
 (r'(?:сук|суч)ин',('гадский','негодяйский')),
 (r'п[ие]зжен(?:н)?',('краденый','ворованный')),
)
_ADJECTIVE_ENDING=r'(?:ый|ий|ая|ое|ее|ые|ие|ого|его|ой|ей|ому|ему|ым|им|ыми|ими|ых|их|ую|юю|ом|ем)'

def _adjective_fallback(token,prefix,suffix,morph):
 from censor_rewrite import _agreement_mismatch
 word=token.casefold().replace('ё','е')
 for stem,choices in _ADJECTIVE_ROOTS:
  if not re.fullmatch(stem+_ADJECTIVE_ENDING,word):continue
  # The source analyser normally identifies inflected endings even for
  # unregistered words. Preserve the grammatical dimensions, then validate
  # with the actual adjacent noun when the source has one.
  right=re.match(r'^\s+([а-яё]+)',suffix,re.I)
  for lemma in choices:
   candidate=_inflected_like(morph,token,lemma,'ADJF')
   if (candidate and not _agreement_mismatch(prefix,candidate) and
       (not right or not _agreement_mismatch(candidate+' ',right.group(1)))):
    return candidate
 return None


def _compact_intensified_impersonal(prefix,replacement):
 """Avoid inserting a dative pronoun after an intensifier."""
 if not re.search(r'(?:абсолютно|совсем|совершенно|полностью|крайне)\s+$',prefix,re.I):return replacement
 match=re.fullmatch(r'мне\s+(вс[её]\s+равно|безразлично|плевать)',replacement,re.I)
 return match.group(1) if match else replacement



def _emit_diagnostic(callback,reason,**fields):
 """Emit bounded metadata only; never let a diagnostic sink break censorship."""
 if callback is not None:
  try:callback(dict(stage='semantic',reason=reason,**fields))
  except Exception:pass


def _safe_reason(value):
 # validate_draft's unknown-word reason includes literal content; omit it.
 code=str(value).split(':',1)[0]
 return code if re.fullmatch(r'[a-z_]{1,60}',code) else 'unknown_reason'


_TRANSLITERATION = {
 'shch':'щ','sch':'щ','zh':'ж','kh':'х','ch':'ч','sh':'ш','yo':'ё','yu':'ю','ya':'я',
 'ts':'ц','ye':'е','a':'а','b':'б','c':'ц','d':'д','e':'е','f':'ф','g':'г',
 'h':'х','i':'и','j':'й','k':'к','l':'л','m':'м','n':'н','o':'о','p':'п','q':'к',
 'r':'р','s':'с','t':'т','u':'у','v':'в','w':'в','x':'кс','y':'й','z':'з'
}
_TRANSLITERATE = re.compile('|'.join(sorted(_TRANSLITERATION,key=len,reverse=True)))


def _clean_context_part(match):
 part=match.group()
 if re.search(r'[А-Яа-яЁё]',part):
  return normalize_token(part) if re.search(r'[A-Za-z0-9]',part) else part.casefold()
 if profanity_spans(part) and re.fullmatch(r'[A-Za-z]+',part):
  return _TRANSLITERATE.sub(lambda m:_TRANSLITERATION[m.group()],part.casefold())
 return part.casefold()


def _inflected_like(morph,source,lemma,pos):
 """Use only the source's grammatical form, never guess a new situation."""
 dimensions={'sing','plur','nomn','gent','datv','accs','ablt','loct','masc','femn','neut'}
 for original in morph.parse(source):
  if original.tag.POS!=pos:continue
  grammemes=set(original.tag.grammemes)&dimensions
  if not grammemes:continue
  for base in morph.parse(lemma):
   if base.tag.POS!=pos:continue
   inflected=base.inflect(grammemes)
   if inflected:return inflected.word
 return None



_SINGLE_HIT_LEMMAS={'ударить','врезать','огреть','двинуть','шарахнуть','стукнуть','треснуть',
                    'шлепнуть','шлёпнуть','вмазать','влепить','садануть','вдарить','приложить'}
_BEATING_LEMMAS={'побить','избить','отлупить','отдубасить','отколошматить','взгреть','всыпать'}
_MOTION_DESTINATIONS={'домой','отсюда','оттуда','туда','сюда','назад','прочь','подальше','наверх','вниз','вперед','вперёд'}
_DRINK_OBJECTS={'кофе','кофейку','чаю','чай','пива','водки','стопку','рюмку'}
_SPEECH_OBJECTS={'слово','фразу','шутку','правду','лишнего'}
_FUTURE_ENDINGS={
 'у':{'sing','1per'},'ешь':{'sing','2per'},'ет':{'sing','3per'},
 'ем':{'plur','1per'},'ете':{'plur','2per'},'ут':{'plur','3per'},
 'ишь':{'sing','2per'},'ит':{'sing','3per'},'им':{'plur','1per'},
 'ите':{'plur','2per'},'ят':{'plur','3per'}
}
_PAST_GENDERS={'':{'sing','masc'},'а':{'sing','femn'},'о':{'sing','neut'},'и':{'plur'}}
_ATTACK_STEMS=(
 ('direct',r'(?:у|въ)еб'),
 ('single',r'(?:уебн|ебан|п[ие]здан|п[ие]здякн)'),
 ('beating',r'отп[ие]зд'),
)


def _attack_form(token):
 """Recognize the verb morphology of physical-aggression expressions.

 Obscene colloquialisms are often tagged as names/nouns by pymorphy, so
 derive the regular conjugation from the source ending before checking the
 standard Russian replacement against the morphological analyser.
 """
 word=token.casefold().replace('ё','е')
 for family,stem in _ATTACK_STEMS:
  if family=='beating' and word==r'отпизжу':
   return family,'VERB',{'futr','indc','sing','1per'}
  match=re.fullmatch(stem+r'(.*)',word)
  if not match:continue
  ending=match.group(1)
  if ending in _FUTURE_ENDINGS:
   return family,'VERB',{'futr','indc'}|_FUTURE_ENDINGS[ending]
  past=re.fullmatch(r'(?:ал|ул|ил)([аои]?)',ending)
  if past:return family,'VERB',{'past','indc'}|_PAST_GENDERS[past.group(1)]
  if ending in ('ать','нуть','уть','ить'):
   return family,'INFN',set()
  if ending in ('и','ни','ите','ните'):
   return family,'VERB',{'impr','excl','plur' if ending.endswith('те') else 'sing'}
 return None


def _attack_intent(source,token,start,morph):
 """Identify a strike, avoiding ambiguous motion, speech and consumption."""
 form=_attack_form(token)
 if not form:return None
 family,_,features=form
 prefix=source[:start];suffix=source[start+len(token):]
 before=re.findall(r'[а-яё]+',prefix,re.I)
 after=re.findall(r'[а-яё]+',suffix,re.I)
 lower=[w.casefold() for w in after]
 # A destination changes the sense of a verb such as уебать/уебал.
 if lower and lower[0] in _MOTION_DESTINATIONS:return None
 if family=='beating':return ('beating',form)
 if lower and lower[0]=='по' and len(lower)>1 and any(p.tag.POS=='NOUN' and p.tag.case=='datv' for p in morph.parse(lower[1])):
  return ('object_hit',form)
 if lower and lower[0] in _DRINK_OBJECTS|_SPEECH_OBJECTS:return None
 instruments={'метла','палка','кулак','рука','нога','ботинок','бутылка','кирпич','дубинка','ремень','прут','лопата','сковородка','молоток','камень','стул'}
 instrument=False
 for word in lower[:3]:
  if any(p.normal_form in instruments and p.tag.case=='ablt' for p in morph.parse(word)):
   instrument=True;break
 # A direct target, or the immediate-threat construction, establishes the
 # object's role even if OCR loses the following word or reads «как» poorly.
 person_targets={'тебя','его','ее','её','вас','их','ему','ей','тебе','вам','им','меня','мне'}
 human_target=bool(set(lower[:2]+[w.casefold() for w in before[-2:]])&person_targets)
 imminent=bool(set(w.casefold() for w in before[-3:])&{'ща','щас','сейчас','как','щаз'})
 if instrument:return ('instrument_hit',form)
 if human_target or imminent:return ('hit',form)
 # A tangible, directly affected object also establishes a strike without
 # an animate recipient; leave the ambiguous abstract uses for the model.
 physical={'дверь','стена','окно','стекло','стол','пол','потолок','камень','шкаф','кресло','стул','машина','зеркало','доска','забор','ворота','коробка','кровать'}
 if lower and any(p.tag.POS=='NOUN' and p.tag.case=='accs' and p.normal_form in physical for p in morph.parse(lower[0])):
  return ('object_hit',form)
 # Non-reflexive future уебу/уебёт etc. normally denotes a strike when
 # no explicit destination occurs. This is safe even in short captions.
 if family=='direct' and 'futr' in features:return ('hit',form)
 return None


def _attack_matching(replacement,intent,morph):
 if not intent or not re.fullmatch(r'[а-яё]+',replacement,re.I):return False
 kind,(_,pos,features)=intent
 lemmas=_BEATING_LEMMAS if kind=='beating' else _SINGLE_HIT_LEMMAS
 return any(p.normal_form in lemmas and p.tag.POS==pos and features<=set(p.tag.grammemes)
            for p in morph.parse(replacement))


def _non_attack_verb_intent(token,suffix,morph):
 """The same conjugation can describe leaving, drinking or speaking."""
 form=_attack_form(token)
 after=re.findall(r'[а-яё]+',suffix.casefold())
 if not form or not after or form[0]=='beating':return None
 if form[0]=='direct' and after[0] in _MOTION_DESTINATIONS:
  return 'motion_semantic_class',form,('уйти','уехать','свалить','удалиться')
 if after[0] in _DRINK_OBJECTS:
  return 'consumption_semantic_class',form,('выпить','глотнуть','попить')
 if after[0] in _SPEECH_OBJECTS:
  return 'speech_semantic_class',form,('сказать','ляпнуть','выдать')
 return None


def _non_attack_matching(replacement,intent,morph):
 _,(_,pos,features),lemmas=intent
 return any(p.normal_form in lemmas and p.tag.POS==pos and features<=set(p.tag.grammemes)
            for p in morph.parse(replacement))


def _non_attack_fallback(intent,morph):
 _,(_,pos,features),lemmas=intent
 if pos=='INFN':return lemmas[0]
 for lemma in lemmas:
  for parsed in morph.parse(lemma):
   if parsed.tag.POS!='INFN':continue
   inflected=parsed.inflect(features)
   if inflected and _non_attack_matching(inflected.word,intent,morph):return inflected.word
 return None


def _attack_fallback(intent,morph):
 kind,(_,pos,features)=intent
 choices={
  'instrument_hit':('огреть','ударить','стукнуть'),
  'hit':('врезать','ударить','стукнуть'),
  'object_hit':('ударить','стукнуть'),
  'beating':('побить','избить','отлупить')
 }[kind]
 for lemma in choices:
  if pos=='INFN':
   if _attack_matching(lemma,intent,morph):return lemma
   continue
  for parsed in morph.parse(lemma):
   if parsed.tag.POS!='INFN' or parsed.tag.aspect!='perf':continue
   inflected=parsed.inflect(features)
   if inflected and _attack_matching(inflected.word,intent,morph):return inflected.word
 return None



_PRAISE_LEMMAS={'крутой','отличный','прекрасный','замечательный','классный','шикарный',
                'великолепный','потрясающий','хороший','славный','чудесный','красивый','обалденный'}
_PRAISE_SHORT={'':{'masc','sing'},'а':{'femn','sing'},'о':{'neut','sing'},'ы':{'plur'}}
_PRAISE_STEM=re.compile(r'^п[ие]здат(?:еньк)?',re.I)



def _vyeb_replacement(word,suffix):
 """Regular prefixed verb families, retaining tense, person and reflexivity."""
 if not word.startswith('выеб'):return None
 if re.match(r'^\s*(?:меня|нас|его|ее|её|их|тебя|вас)\b',suffix,re.I):
  if word in {'выеби','выебни'}:return 'обними'
  if word in {'выебите','выебните'}:return 'обнимите'
 # Habitual reflexive actions describe showing off; the non-reflexive
 # family describes an ongoing action directed at someone else.
 adj=r'(?:'+_ADJECTIVE_ENDING+r'|ею|ою)'
 participle=r'(?:ющ|вш)'+adj
 habitual=re.fullmatch(r'выебыва(ться|юсь|ешься|ется|емся|етесь|ются|йся|йтесь|лся|лась|лось|лись|ясь|вшись|'+participle+r'ся)',word)
 if habitual:return 'выпендрива'+habitual.group(1)
 habitual=re.fullmatch(r'выебыва(ть|ю|ешь|ет|ем|ете|ют|л[аио]?|й|йте|я|в|вши|'+participle+r')',word)
 if habitual:return 'унижа'+habitual.group(1)
 reflexive=re.fullmatch(r'выеб(аться|усь|ешься|ется|емся|етесь|утся|ись|итесь|ался|алась|алось|ались)',word)
 if reflexive:
  return 'покрас'+{'аться':'оваться','усь':'уюсь','ешься':'уешься','ется':'уется',
          'емся':'уемся','етесь':'уетесь','утся':'уются','ись':'уйся','итесь':'уйтесь',
          'ался':'овался','алась':'овалась','алось':'овалось','ались':'овались'}[reflexive.group(1)]
 reflexive=re.fullmatch(r'выебн(уться|усь|ешься|ется|емся|етесь|утся|ись|итесь|улся|улась|улось|улись|увшись|увш'+adj+r'ся)',word)
 if reflexive:
  tail=reflexive.group(1)
  replacements={'уться':'оваться','усь':'уюсь','ешься':'уешься','ется':'уется','емся':'уемся',
                'етесь':'уетесь','утся':'уются','ись':'уйся','итесь':'уйтесь'}
  return 'покрас'+replacements.get(tail,'ова'+tail[1:] if tail.startswith('у') else tail)
 # Some OCR and colloquial spellings conjugate it as if it were a regular
 # -ать verb. Handle those endings too, without relaxing the lexical gate.
 colloquial=re.fullmatch(r'выеба(ю|ешь|ет|ем|ете|ют|й|йте)',word)
 if colloquial:return 'удела'+colloquial.group(1)
 colloquial=re.fullmatch(r'выеба(я|ющ'+adj+r'|ем(?:а|о|ы|'+adj+r')?)',word)
 if colloquial:return 'унижа'+colloquial.group(1)
 colloquial=re.fullmatch(r'выеба(юсь|ешься|ется|емся|етесь|ются|йся|йтесь|ясь|ющ'+adj+r'ся)',word)
 if colloquial:return 'выпендрива'+colloquial.group(1)
 colloquial=re.fullmatch(r'выеба(вшись|вш'+adj+r'ся)',word)
 if colloquial:return 'покрасова'+colloquial.group(1)
 if word=='выебнемте':return 'давайте уделаем'
 if word=='выебнемтесь':return 'давайте покрасуемся'
 if word=='выеб':return 'уделал'
 if word=='выебши':return 'уделав'
 direct=re.fullmatch(r'выеб(ать|нуть|н?(?:у|ешь|ет|ем|ете|ут|и|ите)|а?л[аио]?|нул[аио]?|[а]?в(?:ши)?|нув(?:ши)?|(?:авш|нувш|ш)'+adj+r'|ан(?:а|о|ы|н'+adj+r')?|нут(?:а|о|ы|'+adj+r')?)',word)
 if direct:
  ending=direct.group(1)
  future={'у':'аю','ешь':'аешь','ет':'ает','ем':'аем','ете':'аете','ут':'ают','и':'ай','ите':'айте'}
  if ending.startswith('н') and ending[1:] in future:ending=ending[1:]
  if ending in future:return 'удел'+future[ending]
  if ending=='нуть':return 'уделать'
  if ending.startswith('л'):ending='а'+ending
  if ending.startswith('ш'):ending='ав'+ending
  if ending.startswith('нул'):ending='ал'+ending[3:]
  elif ending.startswith('нув'):ending='ав'+ending[3:]
  elif ending.startswith('нут'):ending='ан'+('н'+ending[3:] if len(ending)>4 else ending[3:])
  return 'удел'+ending
 noun=re.fullmatch(r'выеб(?:он)?(а|у|ом|е|ы|ов|ам|ами|ах)?',word)
 if noun:return 'выкрутас'+(noun.group(1) or '')
 return None


def _ordinary_verb_fallback(token,morph):
 """Recover meaning and regular verbal endings for frequent vulgar actions."""
 word=token.casefold().replace('ё','е')
 vyeb=_vyeb_replacement(word,'')
 if vyeb:return vyeb
 for stem,forms in (
     (r'отъ?еб',{'ись':'отстань','итесь':'отстаньте','аться':'отстать'}),
     (r'съ?еб',{'ался':'смылся','алась':'смылась','ались':'смылись','аться':'смыться','ись':'смойся'}),
     (r'уеб',{'ался':'грохнулся','алась':'грохнулась','ались':'грохнулись','аться':'грохнуться'}),
     (r'разъ?еб',{'ать':'разбить','ал':'разбил','ала':'разбила','ало':'разбило','али':'разбили',
                  'ался':'разбился','алась':'разбилась','ались':'разбились','аться':'разбиться',
                  'у':'разобью','ешь':'разобьёшь','ет':'разобьёт','ут':'разобьют','и':'разбей','ите':'разбейте'}),
     (r'доп[ие]зд',{'ится':'договорится','ишься':'договоришься','ятся':'договорятся',
                    'еться':'договориться','елся':'договорился','елась':'договорилась','елись':'договорились'}),
     (r'п[ие]зд',{'еть':'болтать','и':'болтай','ите':'болтайте','ит':'болтает',
                  'ишь':'болтаешь','ят':'болтают','ел':'болтал','ела':'болтала','ели':'болтали'}),
     (r'поп[ие]зд',{'еть':'поболтать','и':'поболтай','ите':'поболтайте',
                    'ел':'поболтал','ела':'поболтала','ели':'поболтали'}),
     (r'нап[ие]зд',{'еть':'наврать','и':'наври','ите':'наврите',
                    'ел':'наврал','ела':'наврала','ели':'наврали'}),
     (r'ебаш',{'ить':'работать','ит':'работает','ишь':'работаешь','ат':'работают',
               'у':'работаю','ил':'работал','ила':'работала','или':'работали'}),
 ):
  match=re.fullmatch(stem+r'(.*)',word)
  if match and match.group(1) in forms:return forms[match.group(1)]
 habitual=re.fullmatch(r'наебыва(ть|ю|ешь|ет|ем|ете|ют|л|ла|ло|ли|й|йте)',word)
 if habitual:return 'обманыва'+habitual.group(1)
 exhausted=re.fullmatch(r'заеб(усь|ешься|ется|емся|етесь|утся|аться|ался|алась|алось|ались)',word)
 if exhausted:
  return {'усь':'устану','ешься':'устанешь','ется':'устанет','емся':'устанем','етесь':'устанете','утся':'устанут',
          'аться':'устать','ался':'устал','алась':'устала','алось':'устало','ались':'устали'}[exhausted.group(1)]
 if word=='съебнется':return 'смоется'
 if word=='спизжу':return 'украду'
 if word=='ебошит':return 'работает'
 for stem,lemma in ((r'спизд','украсть'),(r'наеб','обмануть'),(r'проеб','потерять'),
                    (r'(?:у|за|от)ебош','ударить'),(r'ебн','ударить')):
  match=re.fullmatch(stem+r'(.*)',word)
  if not match:continue
  ending=match.group(1)
  if ending in ('ать','нуть','ить'):return lemma
  past=re.fullmatch(r'(?:ал|ул|ил)([аои]?)',ending)
  features={'past','indc'}|_PAST_GENDERS[past.group(1)] if past else None
  if ending in _FUTURE_ENDINGS:features={'futr','indc'}|_FUTURE_ENDINGS[ending]
  if ending in ('и','ни','ите','ните'):features={'impr','excl','plur' if ending.endswith('те') else 'sing'}
  if not features:continue
  for parsed in morph.parse(lemma):
   if parsed.tag.POS!='INFN':continue
   inflected=parsed.inflect(features)
   if inflected:return inflected.word
 return None


def _inflect_action(morph, lemma, ending):
 """Map a productive vulgar conjugation onto the same grammatical form."""
 if ending in ('ать','аться','ывать','ываться'):return lemma
 reflexive=ending.endswith(('ся','сь'))
 if reflexive:ending=ending[:-2]
 habitual=ending.startswith('ыва')
 if habitual:ending=ending[3:]
 past=re.fullmatch(r'ал([аио]?)',ending) if not habitual else re.fullmatch(r'л([аио]?)',ending)
 if past:features={'past','indc'}|_PAST_GENDERS[past.group(1)]
 elif ending in ('и','ите','й','йте'):features={'impr','excl','plur' if ending.endswith('те') else 'sing'}
 else:
  present={'ю':'у','ют':'ут'}
  form=_FUTURE_ENDINGS.get(present.get(ending,ending))
  if not form:return None
  features={'pres','indc'}|form
 for parsed in morph.parse(lemma):
  if parsed.tag.POS!='INFN':continue
  if 'pres' in features or 'futr' in features:
   features=features-{'pres','futr'}|({'futr'} if parsed.tag.aspect=='perf' else {'pres'})
  inflected=parsed.inflect(features)
  if inflected and features<=set(inflected.tag.grammemes):return inflected.word
 return None


def _participial_action(morph,token,lemma):
 """Inflect the replacement as a participle or gerund, including reflexives."""
 word=token.casefold().replace('ё','е')
 gerund=re.search(r'(?:авшись|ываясь|ывая|авши|ав)$',word)
 participle=re.search(r'(авш|ывавш|ущ|ывающ|анн)('+_ADJECTIVE_ENDING+r'|ею|ою)(?:ся)?$',word)
 if not gerund and not participle:return None
 for base in morph.parse(lemma):
  if base.tag.POS!='INFN':continue
  if gerund:
   forms=[p for p in base.lexeme if p.tag.POS=='GRND']
   if forms:
    return next((p.word for p in forms if p.tag.tense==('pres' if 'ывая' in word else 'past')),forms[0].word)
  else:
   tense='pres' if participle[1] in {'ущ','ывающ'} else 'past'
   voice='pssv' if participle[1]=='анн' else 'actv'
   dimensions={'sing','plur','nomn','gent','datv','accs','ablt','loct','masc','femn','neut','anim','inan'}
   for source in morph.parse(token):
    if source.tag.POS not in {'PRTF','ADJF'}:continue
    features=set(source.tag.grammemes)&dimensions
    for p in base.lexeme:
     if p.tag.POS=='PRTF' and p.tag.tense==tense and p.tag.voice==voice and features<=set(p.tag.grammemes):return p.word
 return None


def _slang_action(word,prefix,suffix,morph):
 """Resolve a verb before the matching noun stem or generic action."""
 match=re.fullmatch(r'(еблан|хуяр|хуяч|ебаш)(ить|ю|у|ишь|ит|им|ите|ят|ат|ил[аои]?|ь|ьте)',word)
 if not match:return None
 stem,ending=match.groups()
 # «вы ...ите» is indicative here. The imperative ends in -ь(те).
 ending={'ить':'ать','ите':'ете','ат':'ут','ь':'и','ьте':'ите'}.get(ending,ending)
 if ending.startswith('ил'):ending='ал'+ending[2:]
 if stem=='еблан':
  return _inflect_action(morph,'филонить',ending)
 left=re.split(r'[.!?;…:,\n]',prefix.casefold())[-1]
 right=re.split(r'[.!?;…:,\n]',suffix.casefold())[0]
 # Stay beside the object. A drink in another sentence is not evidence.
 for stem_group,lemma in (
    (r'кофе|какао|латте|капучино|матч[ау]|эспрессо|чай|воду|пиво|сок|лимонад|компот|водку','попивать'),
    (r'музыку|музон|треки|песни','гонять')):
  obj=re.search(r'\b(?:'+stem_group+r')\s*$',left)
  if obj:
   # «после кофе», «под музыку» are not direct objects.
   preceding=re.findall(r'[а-яё]+',left[:obj.start()])
   if preceding and any(p.tag.POS=='PREP' for p in morph.parse(preceding[-1])):
    obj=None
  if obj or re.match(r'\s*(?:'+stem_group+r')\b',right):
   return _inflect_action(morph,lemma,ending)
 return None


def _near_subject(prefix,suffix,morph,subjects):
 """Only consider a nearby nominative in the same clause, in either word order."""
 left=re.split(r'[.!?;…:,\n]',prefix.casefold())[-1]
 right=re.split(r'[.!?;…:,\n]',suffix.casefold())[0]
 for words in (re.findall(r'[а-яё]+',left)[::-1],re.findall(r'[а-яё]+',right)):
  for w in words[:3]:
   if w in {'опять','снова','уже','вдруг','тоже','теперь','вчера','сегодня','сейчас'}:continue
   forms=morph.parse(w)
   for p in forms:
    if p.normal_form in subjects and p.tag.POS=='NOUN' and p.tag.case=='nomn':
     return subjects[p.normal_form]
   if not any(p.tag.POS=='ADJF' and p.tag.case=='nomn' for p in forms):break
 return None


def _short_reflexive_action(ending,prefix,suffix,morph):
 """Distinguish a physical fall, equipment failure and a startled reaction."""
 left=re.split(r'[.!?;…:,\n]',prefix.casefold())[-1]
 right=re.split(r'[.!?;…:,\n]',suffix.casefold())[0]
 clause=(left+' '+right).replace('ё','е')
 if re.search(r'\b(?:на (?:\w+ ){0,2}(?:льду|гололеде|лестнице|катке|ступеньках|повороте|самокате|велосипеде)|'
              r'с (?:\w+ ){0,2}(?:велосипеда|лестницы|самоката|крыши|дерева|мотоцикла|дивана))\b',clause):
  lemma='упасть'
 elif re.search(r'\b(?:от|с) (?:\w+ ){0,2}(?:цен|цены|удивления|шока|новости|новостей|восторга|ужаса)\b',clause):
  lemma='обалдеть'
 else:
  devices={'ноутбук','телефон','смартфон','компьютер','сервер','сайт','интернет','роутер','машина','программа',
           'принтер','монитор','планшет','телевизор','холодильник','двигатель','приложение'}
  lemma=_near_subject(prefix,suffix,morph,dict.fromkeys(devices,'сломаться'))
 if not lemma:return None
 # Reuse the existing agreement mapper for -нулся/-нулась/-нусь/-нёшься…
 regular=re.sub(r'^у(?=л|ться)','а',ending[1:])
 return _inflect_action(morph,lemma,regular)


def _reflexive_action(token,prefix,suffix,morph):
 """Resolve common contextual verb families before the generic model gate."""
 word=token.casefold().replace('ё','е')
 if word=='заебись':return None  # conventional positive exclamation
 match=re.fullmatch(r'(?P<prefix>подза|отъ?|до|подъ?|за|на|про|разъ?|съ?|у|по|въ|пере)?еб(?P<ending>.*)',word)
 if not match:return None
 stem=match['prefix'] or ''; ending=match['ending']
 reflexive=ending.endswith(('ся','сь'))
 habitual=ending.startswith('ыва')
 if stem in ('','на') and re.fullmatch(r'н(?:уться|улся|ул[аои]сь|усь|ешься|ется|емся|етесь|утся)',ending):
  return _short_reflexive_action(ending,prefix,suffix,morph)
 # "с задачей" and "над проектом" denote effort; an animate partner
 # or a standalone reflexive denotes the colloquial intimate action.
 if stem in ('','по') and reflexive:
  after=re.findall(r'[а-яё]+',suffix.casefold())
  task=False
  governed=next((i for i,w in enumerate(after[:4]) if w in {'с','со','над'}),None)
  if governed is not None:
   noun_found=False
   for following in after[governed+1:governed+5]:
    forms=morph.parse(following)
    # The first noun after the governed preposition determines the sense.
    nouns=[p for p in forms if p.tag.POS=='NOUN' and p.tag.case=='ablt']
    if nouns:
     task=all(p.tag.animacy=='inan' for p in nouns)
     noun_found=True
     break
   if after[governed]=='над' or (not noun_found and after[governed+1:governed+2] in (['этим'],['этой'])):task=True
  if task:
   lemma='повозиться' if stem else 'возиться'
   return _participial_action(morph,token,lemma) or _inflect_action(morph,lemma,ending)
  return _colloquial_contact_form(ending,completed=bool(stem),reflexive=True)
 if not stem and not reflexive:
  # Standalone infinitives and exclamations have already been classified.
  nominal=_noun_intent(token,prefix,suffix,morph)
  if nominal and nominal[0]=='face':return None
  # The figurative phrase «ебать мозги» is about bothering someone.
  if re.match(r'\s*(?:(?:мне|тебе|ему|ей|нам|вам|им)\s+)?мозг(?:и)?\b',suffix,re.I):
   return _participial_action(morph,token,'морочить') or _inflect_action(morph,'морочить',ending)
  # An impersonal construction with «это» and an affected person means
  # concern, including the negative «меня это не ебёт».
  if ending=='ет' and re.search(r'\b(?:меня|тебя|его|её|ее|нас|вас|их)\b',prefix,re.I) and re.search(r'\bэто\b',prefix+' '+suffix,re.I):
   return 'волнует'
  return _colloquial_contact_form(ending,completed=False,reflexive=False)
 if stem in ('от','отъ') and reflexive:lemma='отставать' if habitual else 'отстать'
 elif stem=='до' and reflexive:lemma='докапываться' if habitual else 'докопаться'
 elif stem in ('под','подъ') and not reflexive:lemma='подкалывать' if habitual else 'подколоть'
 elif stem in ('за','подза') and not reflexive:lemma='доставать' if habitual else 'достать'
 elif stem=='на' and reflexive:lemma='ошибаться' if habitual else 'ошибиться'
 elif stem=='на' and not reflexive:lemma='обманывать' if habitual else 'обмануть'
 elif stem=='про' and reflexive:lemma='ошибаться' if habitual else 'оплошать'
 elif stem=='про' and not reflexive:
  objects={p.normal_form for w in re.findall(r'[а-яё]+',suffix.casefold())[:3] for p in morph.parse(w) if p.tag.POS=='NOUN' and p.tag.case=='accs'}
  if objects&{'поезд','автобус','рейс','электричка','урок','лекция','занятие','встреча','экзамен','концерт','дедлайн'}:
   lemma='пропускать' if habitual else 'пропустить'
  elif objects&{'шанс','возможность','момент'}:lemma='упускать' if habitual else 'упустить'
  else:lemma='терять' if habitual else 'потерять'
 elif stem=='за' and reflexive:lemma='уставать' if habitual else 'устать'
 elif stem in ('раз','разъ') and reflexive:lemma='разбиваться' if habitual else 'разбиться'
 elif stem in ('раз','разъ') and not reflexive:
  lemma='разбивать' if habitual else 'разбить'
 elif stem in ('с','съ'):lemma='смываться' if habitual else 'смыться'
 elif stem=='у' and reflexive:lemma='грохнуться'
 elif stem=='въ' and habitual and not reflexive and re.match(
     r'\s*(?:за\s+(?:еду|копейки|зарплату|деньги|двоих|троих)|на\s+(?:заводе|стройке|работе|смене)|'
     r'по\s+(?:выходным|ночам|\d+\s+часов)|с\s+утра|весь\s+день|без\s+выходных)\b',suffix,re.I):
  lemma='пахать'
 elif stem=='въ' and re.match(r'\s*в\s+',suffix):lemma='врезаться'
 elif stem in ('у','въ') and not reflexive and re.match(r'\s*по\s+',suffix,re.I):
  lemma='ударить'
 else:return None
 if habitual and ending in ('ывать','ываться'):return lemma
 return _participial_action(morph,token,lemma) or _inflect_action(morph,lemma,ending)


def _colloquial_contact_form(ending, *, completed, reflexive):
 """Keep the person, tense and grammatical endings of the contact verb."""
 stem='пошпёх' if completed else 'шпёх'
 participle=re.fullmatch(r'(авш|ущ)('+_ADJECTIVE_ENDING+r'|ею|ою)(ся)?',ending)
 if participle and bool(participle[3])==reflexive:
  return stem+('авш' if participle[1]=='авш' else 'ающ')+participle[2]+(participle[3] or '')
 if reflexive:
  forms={'аться':'аться','усь':'аюсь','ешься':'аешься','ется':'ается','емся':'аемся',
         'етесь':'аетесь','утся':'аются','ался':'ался','алась':'алась','алось':'алось',
         'ались':'ались','ись':'айся','итесь':'айтесь','авшись':'авшись'}
 else:
  forms={'ать':'ать','у':'аю','ешь':'аешь','ет':'ает','ем':'аем','ете':'аете','ут':'ают',
         'ал':'ал','ала':'ала','ало':'ало','али':'али','и':'ай','ите':'айте','я':'ая','ав':'ав','авши':'авши'}
 tail=forms.get(ending)
 return stem+tail if tail else None


def _praise_form(token,prefix,morph):
 """Identify positive evaluative predicates without relying on rude lexemes
 in the morphology dictionary (which often tags them as proper nouns).
 """
 word=token.casefold().replace('ё','е')
 short=re.fullmatch(r'п[ие]здат([аоы]?)',word)
 if short:
  ending=short.group(1)
  if ending=='о':
   previous=re.search(r'([а-яё]+)\W*$',prefix,re.I)
   if previous and previous.group(1).casefold() not in {'оно','это','всё','все'}:
    forms=morph.parse(previous.group(1))
    neuter=any(p.tag.gender=='neut' and p.tag.case=='nomn' for p in forms)
    if not neuter:return ('ADVB',())
  return ('ADJS',(frozenset(_PRAISE_SHORT[ending]),))
 if not re.fullmatch(r'п[ие]здат(?:еньк)?(?:ый|ий|ая|ое|ее|ые|ие|ого|его|ой|ей|ому|ему|ым|им|ыми|ими|ых|их|ую|юю|ом|ем)',word):
  return None
 dimensions={'sing','plur','nomn','gent','datv','accs','ablt','loct','masc','femn','neut'}
 forms=tuple(frozenset(set(p.tag.grammemes)&dimensions) for p in morph.parse(word) if p.tag.POS=='ADJF')
 return ('ADJF',forms) if forms else None


def _praise_matching(replacement,form,morph):
 if not form or not re.fullmatch(r'[а-яё]+',replacement,re.I):return False
 pos,features=form
 if pos=='ADVB':
  return replacement.casefold() in {'отлично','здорово','классно','прекрасно','шикарно','замечательно','круто'}
 return any(p.normal_form in _PRAISE_LEMMAS and p.tag.POS==pos and
            any(feature<=set(p.tag.grammemes) for feature in features)
            for p in morph.parse(replacement))


def _praise_fallback(form,morph):
 pos,features=form
 if pos=='ADVB':return 'отлично'
 for lemma in ('крутой','хороший','прекрасный','шикарный'):
  for parsed in morph.parse(lemma):
   if parsed.tag.POS!='ADJF':continue
   for feature in features:
    inflected=parsed.inflect(set(feature)|{pos})
    if inflected and _praise_matching(inflected.word,form,morph):return inflected.word
 return None


_TOKEN_WORD=re.compile(r'[А-Яа-яЁёA-Za-z0-9]+')
_SHORT_CLEAN={'я','мы','ты','вы','он','она','оно','и','а','но','не','ни','в','на','к','ко','с','со','о','об','у','от','до','за','по','из','ль','ли','бы','же','как','что','где','кто','чем'}


def _recognized_profane_word(word,morph):
 """Only a complete lexical/morphological form can anchor a merged split."""
 if not profanity_spans(word):return False
 if re.fullmatch(r'ебуч(?:'+_ADJECTIVE_ENDING+r')',word.replace('ё','е'),re.I):return True
 if re.fullmatch(r'(?:подза|отъ?|до|подъ?|за|на|про|разъ?|съ?|у|по|въ|пере|вы|объ?|при|изъ?)?еб(?:ать|ал[аио]?|али|у|ешь|ет|ем|ете|ут|и|ите|ыва(?:ть|ю|ешь|ет|ем|ете|ют|л[аио]?|ли|й|йте))(?:ся|сь)?',word.replace('ё','е'),re.I):
  return True
 return (bool(_INDIFFERENCE_FORMS.fullmatch(word)) or word in {'дохуя','нихуя','нехуя','блеать'} or
         bool(_QUESTION_MARKER.fullmatch(word)) or word.replace('ё','е') in _EXCLAMATION_VARIANTS or
         bool(_noun_form(word,morph)) or bool(_ordinary_verb_fallback(word,morph)) or
         bool(re.fullmatch(r'заебал(?:[аио]?|ся|ась|ось|ись)|заебывал[аио]?|[её]бн(?:ешься|ется|емся|етесь|утся)',word,re.I)) or
         morph.word_is_known(word) or bool(_praise_form(word,'',morph)) or bool(_attack_form(word)) or
         bool(_SURPRISE_STEM.fullmatch(word)) or
         bool(re.fullmatch(r'п[ие]здюл(?:я|ей|и|ям|ями|ях)|(?:на|по)?ху[ий]|бля(?:ть|дь)?|епт|ёпт|долбо[её]б(?:ы|а|у|ом|ов|ам|ами|ах)?',word,re.I)))


def _split_merged_token(token,morph):
 """Restore uniquely identifiable word boundaries in a run of OCR letters.

 The detector operates on the original token; this step only identifies
 lexical boundaries for semantics. It cannot invent absent source words.
 One stray character between established words is recoverable only when
 an exact split failed and the adjacent known word is a connector.
 """
 from functools import lru_cache
 if not re.fullmatch(r'[А-Яа-яЁё]{6,80}',token):return None
 lower=token.casefold()
 if _recognized_profane_word(lower,morph):return None
 n=len(token)
 @lru_cache(None)
 def kind(start,end):
  word=lower[start:end]
  if profanity_spans(word):return 'profane' if _recognized_profane_word(word,morph) else None
  if len(word)<3:return 'clean' if word in _SHORT_CLEAN else None
  if not morph.word_is_known(word):
   # Reuse the OCR vocabulary for reviewed, dictionary-unknown colloquial
   # nouns. This is a lexical split, not a license to rewrite the prefix.
   from line_ocr import _SLANG_NOUN
   return 'clean' if _SLANG_NOUN.fullmatch(word) else None
  # Names/abbreviations frequently create false partitions of OCR runs
  # (e.g. a name inflection and a profanity, or stray abbreviation).
  disallowed={'Abbr','Name','Surn','Patr','Orgn','Geox'}
  return 'clean' if any(not (set(p.tag.grammemes)&disallowed) for p in morph.parse(word)) else None
 @lru_cache(None)
 def solve(index,noise_left):
  if index==n:return [((),False)]
  results=[]
  for end in range(index+1,min(n,index+40)+1):
   category=kind(index,end)
   if not category:continue
   for tail,noise in solve(end,noise_left):
    if len(tail)<13:results.append((((index,end,category),)+tail,noise))
   if noise_left and end+1<n:
    # A misplaced punctuation OCR fragment between recognized words can
    # create one stray letter. Only allow it before a known connector.
    for tail,noise in solve(end+1,False):
     if tail and len(tail)<13 and lower[tail[0][0]:tail[0][1]] in {'как','что','или','не','но','и','а'}:
      results.append((((index,end,category),)+tail,True))
  # Bound ambiguity and rank by the fewest restored tokens, then fewer
  # very short fragments. Do not select arbitrarily between ties.
  if not results:return []
  def rank(item):return (len(item[0]),sum(end-start<=2 and lower[start:end] not in {'я','мы','ты','вы','он'} for start,end,_ in item[0]))
  best=min(rank(r) for r in results)
  return [r for r in results if rank(r)==best][:12]
 for noise_allowed in (False,True):
  candidates=[]
  for parts,noise in solve(0,noise_allowed):
   if len(parts)<2 or not {'profane','clean'}<={p[2] for p in parts}:continue
   candidates.append((tuple(token[a:b] for a,b,_ in parts),noise))
  candidates=list(dict.fromkeys(candidates))
  if len(candidates)==1:return candidates[0]
  if len(candidates)>1:return None
 return None


def _partial_final_blya(token):
 """The observed obscenity occupies only the end of a larger OCR token."""
 if not re.fullmatch(r'[а-яё]{6,80}',token,re.I):return False
 marker=re.search(r'бля(?:ть|дь)?$',token,re.I)
 return bool(marker and marker.start() and profanity_spans(token)==[(marker.start(),marker.end())])


def _phrase_group(context,target,*,proposer,diagnostic,allow_fallback):
 """Rewrite individual obscenities and preserve every already-readable word."""
 words=list(_TOKEN_WORD.finditer(target))
 if not (2<=len(words)<=14) or len(target)>100:return None
 spans=profanity_spans(target)
 if not spans:return None
 pieces=[];position=0
 for match in words:
  pieces.append(target[position:match.start()])
  original=match.group()
  if any(a<match.end() and b>match.start() for a,b in spans):
   choice=guarded_model_replacement(context,original,proposer=proposer,diagnostic=diagnostic,allow_fallback=allow_fallback)
   if not choice:return None
   pieces.append(choice['replacement'])
  else:pieces.append(original)
  position=match.end()
 pieces.append(target[position:])
 combined=''.join(pieces).strip()
 if not re.fullmatch(r'[А-Яа-яЁё]+(?:[ ,.!?…:;—–-]+[А-Яа-яЁё]+){0,13}[!?.,…:;]{0,3}',combined) or len(combined)>100:
  return None
 if profanity_spans(combined):return None
 return combined


def _is_blya_interjection(word,prefix,suffix,morph):
 """Distinguish a conversational filler from the noun used as an insult."""
 if word in {'бля','блять','блеать'} or is_elongated_blya(word):return True
 if word!='блядь':return False
 left=re.findall(r'[а-яё]+',prefix.casefold())
 right=re.findall(r'[а-яё]+',suffix.casefold())
 if not left and not right:return True
 if re.search(r'[,!?…]\s*$',prefix) or suffix.lstrip().startswith((',', '!', '?')):return True
 if (left and left[-1] in {'чё','че','что','ну','да','блядь'}) or (right and right[0]=='блядь'):return True
 # In requests for an inanimate object followed by a destination or purpose,
 # an intervening marker is a discourse filler: воды ... в чайник.
 # An animate noun or an adjective modifying a person does not establish this.
 if left and len(right)>=2 and right[0] in {'в','во','на','к','ко','по','за','из','для','под','перед','с','со','у'}:
  readings=morph.parse(left[-1])
  if readings:
   tag=readings[0].tag
   if tag.POS=='NOUN' and tag.animacy=='inan' and tag.case in {'gent','gen2','accs'}:return True
 # A completed nominal predicate followed by the marker is common in
 # colloquial captions, including dictionary-unknown slang such as флексер.
 if not right and len(left)>=2 and left[-2] in {'я','мы','ты','вы','он','она','оно','они'}:
  return any(p.tag.POS in {'NOUN','ADJF','ADJS'} for p in morph.parse(left[-1]))
 return False


_QUESTION_MARKER=re.compile(r'хул{1,2}[ие]|хуль|хуля')
_EXCLAMATION_VARIANTS={'епт','епта','йопт','йопта','иопт','иопта','ептыть'}
_INDIFFERENCE_EQUIVALENTS={'все равно','пофиг','безразлично','наплевать','плевать','неважно','не важно',
                         'мне все равно','мне безразлично','мне пофиг','по барабану','пофигу','начихать',
                         'не принципиально','мне плевать','мне наплевать','без разницы'}
_OBJECT_QUESTION_VERBS={'делать','сделать','хотеть','захотеть','сказать','говорить',
                       'предлагать','предложить','спрашивать','спросить','дать','давать',
                       'брать','взять','покупать','купить','искать','найти','выбрать','выбирать'}


def _indifference_intent(word,prefix,suffix):
 if _INDIFFERENCE_FORMS.fullmatch(word):return True
 if word in {'срать','насрать'}:
  if re.search(r'\b(?:в туалет|в туалете|на горшок|живот|понос|в кустах)\b',prefix+' '+suffix,re.I):return False
  if re.match(r'^\s+(?:надо|нужно|хочется)\b',suffix,re.I):return False
  return bool(re.search(r'\b(?:мне|тебе|ему|ей|нам|вам|им|всем)\s+(?:(?:вообще|просто|абсолютно)\s+)?$',prefix,re.I)
              or re.match(r'^\s+(?:на|вечно|всегда)\b',suffix,re.I) or not re.search(r'[а-яё]',prefix+suffix,re.I))
 if word!='поебать':return False
 left=re.findall(r'[а-яё]+',prefix.casefold())
 right=re.findall(r'[а-яё]+',suffix.casefold())
 return bool(left and left[-1] in {'мне','тебе','ему','ей','нам','вам','им'} and (not right or right[0]=='на'))


_DIRECTIONAL_PARTICLES={'нахуй','нахуи','нахер','нахрен'}
_MOTION_LEMMAS={'идти','пойти','уйти','уходить','шагать','отправляться','отправиться',
                'ехать','поехать','уехать','катиться','валить','послать','посылать'}
_INTERROGATIVE_LEADS={'кто','что','чего','кого','где','куда','откуда','зачем','почему','когда','как','смысле'}


def _clause_words(prefix):
 return re.findall(r'[а-яё]+',re.split(r'[.!?;…:\n]',prefix.casefold())[-1])


def _dismissal_intent(word,prefix,morph):
 if word not in {'нахуй','нахуи','нахер','нахрен'}:return False
 modifiers={'ты','вы','он','она','они','оно','мы','все','всё','его','ее','её','их','меня',
            'тебя','нас','вас','ка','бы','же','уже','теперь','лучше','просто','вообще',
            'сразу','давай','пожалуйста','туда','отсюда','оттуда'}
 # Skip only grammatical particles and pronouns in the same clause.
 # A noun such as «магазин» may be a real destination, so stop there.
 for part in reversed(_clause_words(prefix)[-8:]):
  if part in modifiers:continue
  return any(p.normal_form in _MOTION_LEMMAS for p in morph.parse(part))
 return False


def _noisy_dismissal_intent(prefix,morph):
 """Reuse one-glyph motion recovery only in an evidently noisy utterance."""
 left=_clause_words(prefix)
 if (len(left)<3 or left[-2] not in {'я','ты','он','она','мы','вы','они'}
     or not any(len(part)>=4 and not morph.word_is_known(part) for part in left[:-2])):return False
 observed=left[-1].replace('ё','е')
 for lemma in _MOTION_LEMMAS:
  for form in morph.parse(lemma)[0].lexeme:
   other=form.word.replace('ё','е')
   if form.tag.POS=='VERB' and len(other)==len(observed) and sum(a!=b for a,b in zip(other,observed))==1:
    return True
 return False


def _question_replacement(word,suffix,morph,prefix=''):
 """Recover the unexpressed object of the colloquial question where present."""
 after=re.findall(r'[а-яё]+',suffix.casefold())
 pronouns={'я','мы','ты','вы','он','она','оно','они'}
 if word in _DIRECTIONAL_PARTICLES|{'нахуя','нахера'} and after in (['надо'],['нужно']):
  return 'зачем это'
 if word in {'нахуя','нахера'}:return 'зачем'
 # Postposed colloquial emphasis follows an interrogative, while the
 # same root after a movement/imperative verb is a directional insult.
 left=_clause_words(prefix)
 if (word in _DIRECTIONAL_PARTICLES and any(part in _INTERROGATIVE_LEADS for part in left[:4])
     and (left[-1] in _INTERROGATIVE_LEADS or not _dismissal_intent(word,prefix,morph) or '?' in suffix)
     and (len(left)<=1 or left[-1] in _INTERROGATIVE_LEADS or after or '?' in suffix)):
  return 'вообще'
 if (word in _DIRECTIONAL_PARTICLES and all(part in {'да','ну','а','и'} for part in left)
     and after and after[0] in pronouns|{'мне','тебе','ему','ей','нам','вам','им','это','надо','нужно','нужен','нужна','нужны'}):
  return 'зачем'
 if not _QUESTION_MARKER.fullmatch(word):return None
 for i,part in enumerate(after[:7]):
  forms=morph.parse(part)
  object_predicate=(part in {'нужно','надо','нужен','нужна','нужны'} or
      any(p.tag.POS in {'VERB','INFN'} and p.normal_form in _OBJECT_QUESTION_VERBS for p in forms))
  if not object_predicate:
   if forms and forms[0].tag.POS=='VERB':break
   continue
  # With an overt object the question asks about the reason or purpose.
  # Stop at the next subject/predicate rather than taking an object from a
  # separate sentence printed on the next line of a sticker.
  explicit=any(part in {'это','так','то'} for part in after[:i])
  for rest in after[i+1:i+5]:
   if rest in pronouns:break
   readings=morph.parse(rest)
   if readings and readings[0].tag.POS=='VERB':break
   if any(p.tag.POS in {'NOUN','NPRO'} and p.tag.case=='accs' for p in readings):
    explicit=True;break
  if not explicit:return 'что'
  break
 return 'зачем' if after and after[0] in {'ты','вы','мне','тебе','нам','вам'} else 'почему'


def _quantity_replacement(word,suffix,morph):
 """Choose a quantity or negative particle from the following predicate."""
 after=re.findall(r'[а-яё]+',suffix.casefold())
 if word=='дохуя':
  forms=morph.parse(after[0]) if after else []
  return 'очень' if forms and forms[0].tag.POS in {'ADJF','ADJS','ADVB','COMP'} else 'много'
 if word=='нихуя':
  if not after or after[0] in {'себе','нет'}:return 'ничего'
  if after[0]=='не' and len(after)>1:
   forms=morph.parse(after[1])
   if forms and forms[0].tag.POS in {'ADJF','ADJS','ADVB','COMP','PRED'}:return 'совсем'
   if forms and forms[0].tag.POS in {'VERB','INFN'}:
    return 'ничего' if 'tran' in forms[0].tag else 'совсем'
 if word=='нехуя' and after and morph.parse(after[0])[0].tag.POS=='INFN':return 'нечего'
 return None


_QUANTITY_EQUIVALENTS={
 'много':{'много','немало','уйма','куча','полно'},
 'очень':{'очень','крайне','слишком'},
 'ничего':{'ничего','нисколько','ни капли'},
 'совсем':{'совсем','вовсе','нисколько','совершенно'},
 'нечего':{'нечего','незачем'},
}


def _discourse_contract(word,prefix,suffix,morph):
 """A contextual role, its allowed equivalents, and a conservative default."""
 word=emphatic_profanity(word) or word
 before=_clause_words(prefix)
 after=re.findall(r'[а-яё]+',suffix.casefold())
 question=_question_replacement(word,suffix,morph,prefix)
 if question:
  options=({'что','чего'} if question=='что' else {'вообще','же','собственно'} if question=='вообще'
           else {'зачем это','для чего это'} if question=='зачем это' else {'почему','зачем','с чего'})
  return 'question_semantic_class',options,question
 if word in _DIRECTIONAL_PARTICLES:
  if before[-2:]==['да','ну'] and after:
   return 'dismissal_semantic_class',{'к черту','к чёрту'},'к чёрту'
  if (_dismissal_intent(word,prefix,morph) or (after and after[0] in {'отсюда','оттуда','подальше'})
      or (not after and _noisy_dismissal_intent(prefix,morph))):
   return 'dismissal_semantic_class',{'прочь','лесом','вон','к черту','подальше'},'прочь'
  if not before and not after:
   return 'dismissal_semantic_class',{'прочь','к черту','вон','подальше'},'к чёрту'
  if (not after and len(before)>=3 and before[-2:]==['мой','рот'] and
      re.fullmatch(r'[её]+б+а+т+ь+',before[-3])):
   return 'interjection_semantic_class',{'блин','чёрт','ё-моё'},'блин'
  if re.search(r',\s*$',prefix) and re.match(r'^\s*,',suffix):
   return 'interjection_semantic_class',{'блин','чёрт','ё-моё'},'блин'
  # With another imperative action the expletive is an intensifier:
  # «закрой ... дверь», «отправь этот файл ...». It adds no destination.
  imperative=any(any(p.tag.POS=='VERB' and p.tag.mood=='impr' for p in morph.parse(part))
                 for part in before[-6:])
  if imperative:
   return 'emphasis_semantic_class',{'уже','же'},'уже'
  if before and after and before[-1] in {'щас','сейчас','я','мы','ты','вы','он','она','они','да','ну'}:
   return 'emphasis_semantic_class',{'вообще','же','просто'},'вообще'
  return 'directional_context_unresolved',set(),None
 if _indifference_intent(word,prefix,suffix):
  return 'indifference_semantic_class',_INDIFFERENCE_EQUIVALENTS,'плевать' if word in {'срать','насрать'} or (after and after[0]=='на') else 'всё равно'
 if word in {'срать','насрать'}:
  explicit_toilet=re.match(r'^\s+в\s+туалет\b',suffix,re.I)
  preferred=('ходить' if word=='срать' else 'сходить')
  if explicit_toilet:return 'literal_action_semantic_class',{preferred},preferred
  return 'literal_action_semantic_class',{preferred+' в туалет','справлять нужду','справить нужду'},preferred+' в туалет'
 quantity=_quantity_replacement(word,suffix,morph)
 if quantity:return 'quantity_semantic_class',_QUANTITY_EQUIVALENTS[quantity],quantity
 if _is_blya_interjection(word,prefix,suffix,morph) or word in _EXCLAMATION_VARIANTS:
  preferred='ё-моё' if word in _EXCLAMATION_VARIANTS else 'же' if after and before[-2:]==['вот','это'] else 'блин'
  return 'interjection_semantic_class',{'блин','капец','боже','е-мое','елки-палки','черт','вот же','ох','ай','ой','же'},preferred
 if word in {'пизде','жопе','заднице'} and before and before[-1] in {'в','во'}:
  return 'trouble_semantic_class',{'беде','затруднении','бедственном положении','тупике'},'беде'
 if word=='пизда' and before and not after:
  # Bare dative phrase as the affected party. Genitive/locative readings
  # after a preposition must not trigger the catastrophic sense.
  if (any(p.tag.POS=='NOUN' and p.tag.case=='datv' for p in morph.parse(before[-1]))
      and all(any(p.tag.POS=='ADJF' and p.tag.case=='datv' for p in morph.parse(w)) for w in before[:-1])):
   return 'catastrophe_semantic_class',{'конец','капец'},'конец'
 if word in {'пиздец','пездец'} or (word=='пизда' and not before and not after):
  default=('капец' if not before or (after and after[0]=='как') else
           'конец' if before[-1] in {'мне','тебе','ему','ей','нам','вам','им','всем'} else 'кошмар')
  return 'catastrophe_semantic_class',{'капец','жесть','ужас','кошмар','конец','беда','катастрофа'},default
 if re.fullmatch(r'еба+ть',word) and ((after and after[0] in {'как','сколько','что','какой','какая','какое','какие'})
      or (not before and (not after or after[0] in {'я','мы','ты','вы','он','она','они'}))):
  return 'surprise_interjection_semantic_class',{'ого','офигеть','обалдеть','ничего себе'},'ого' if after else 'офигеть'
 return None


def _transitive_action(word,prefix,suffix,morph):
 """Resolve theft or a blow only when the direct object supports that reading."""
 right=re.split(r'[.!?;…:,\n]',suffix.casefold())[0]
 words=re.findall(r'[а-яё]+',right)
 ending=re.sub(r'^и(?=ть|л)','а',word[4:])
 if ending=='ите' and re.search(r'\bвы\s*$',prefix,re.I):ending='ете'
 if re.match(r'\s*(?:(?:мне|нам|ему|ей|им|тебе|вам)\s+)?(?:про|о|об|обо)\s+',right):
  # A topic can mention an item without making it an object of theft.
  return _inflect_action(morph,'врать',ending)
 # An accusative pronoun can itself be the object or a possessive modifier.
 # Do not read «её сумку» as a person being hit.
 possessive={'его','ее','её','их'}
 stolen={'товар','кошелёк','сумка','деньга','кошелек','ключ','вещь','телефон','еда','продукт','зарплата'}
 for i,w in enumerate(words[:4]):
  forms=[p for p in morph.parse(w) if p.tag.case=='accs']
  if w in possessive and i+1<len(words) and any(
      p.tag.case=='accs' and p.tag.POS in {'ADJF','NOUN'} for p in morph.parse(words[i+1])):
   continue
  if any(p.tag.POS=='NPRO' or (p.tag.POS=='NOUN' and p.tag.animacy=='anim') for p in forms):
   return _inflect_action(morph,'бить',ending)
  if any(p.tag.POS=='NOUN' and p.normal_form in stolen for p in forms):
   return _inflect_action(morph,'красть',ending)
  if not any(p.tag.POS=='ADJF' for p in forms):break
 if re.search(r'\b(?:из магазина|из кармана|из кассы|чуж[а-яё]+|товар|кошел[её]к)\b',right):
  return _inflect_action(morph,'красть',ending)
 if re.fullmatch(r'\s*(?:меня|тебя|нас|вас)\s*',prefix,re.I) and words and any(
     p.tag.POS=='NOUN' and p.tag.case=='nomn' and p.tag.animacy=='anim' for p in morph.parse(words[0])):
  return _inflect_action(morph,'бить',ending)
 return None


def _contextual_fallback(source,token,start,morph):
 """Conservative grammatical equivalents for common discourse functions.

 Used only after a model cannot produce a vetted option. Unlike a file/phrase
 lookup, these rules apply to word classes, inflections and nearby syntax.
 """
 prefix=source[:start];suffix=source[start+len(token):]
 previous=re.search(r'([а-яё]+)\W*$',prefix,re.I)
 following=re.match(r'^\W*([а-яё]+)',suffix,re.I)
 before=previous.group(1).casefold() if previous else ''
 after=following.group(1).casefold() if following else ''
 bare=not re.search(r'[а-яёa-z0-9]',prefix+suffix,re.I)
 word=emphatic_profanity(token) or token.casefold().replace('ё','е')
 slang=_slang_action(word,prefix,suffix,morph)
 if slang:return slang
 if word=='сука' and not prefix.strip() and re.match(r'\s*[,!]\s*(?:я|мы|опять|снова|ну|как же)\b',suffix,re.I):
  return 'блин'
 if word=='пиздеть' and before in {'хватит','перестань','прекрати'} and re.match(r'\W*(?:пора|давай(?:те)?|за работу|дело)\b',suffix,re.I):
  return 'болтать'
 contract=_discourse_contract(word,prefix,suffix,morph)
 if contract:return contract[2]
 vyeb=_vyeb_replacement(word,suffix)
 if vyeb:return vyeb
 action=_reflexive_action(token,prefix,suffix,morph)
 if action:return action
 if re.fullmatch(r'залуп(?:аться|аюсь|аешься|ается|аемся|аетесь|аются|айся|айтесь|ался|алась|ались)',word):
  return 'возмущ'+word[5:]
 if re.fullmatch(r'зап[ие]зд(?:елся|елась|елось|елись)',word):
  return 'заболтал'+word[8:]
 if word=='хуевенько':return 'плоховато'
 if word in {'хуевее','хуевей'}:return 'хуже'
 if word=='пиздос':return 'кошмар'
 if word=='пиздюля':return 'затрещина'
 if re.fullmatch(r'п[ие]здюшк(?:а|и|е|у|ой|ою|ам|ами|ах)',word):
  if re.search(r'\b(?:ты|эта|маленькая|мелкая|девочка)\b',prefix+' '+suffix,re.I):
   return _inflected_like(morph,token,'малявка','NOUN')
 if re.fullmatch(r'п[ие]здюка(?:ть|ю|ешь|ет|ем|ете|ют|л[аио]?|ли|й|йте)',word):
  tail=word[7:]
  if re.match(r'\s*(?:домой|туда|сюда|обратно|по дороге)\b',suffix,re.I):lemma='топать'
  elif re.match(r'\s*(?:матом|бранью)\b',suffix,re.I):lemma='ругаться'
  elif re.match(r'\s*по\s+(?:стол|мяч|двер|стен)',suffix,re.I):lemma='стучать'
  else:lemma=None
  if lemma:
   endings={'ть':'ать','ю':'у','ешь':'ешь','ет':'ет','ем':'ем','ете':'ете','ют':'ут','л':'ал','ла':'ала','ло':'ало','ли':'али','й':'и','йте':'ите'}
   if tail in endings:return _inflect_action(morph,lemma,endings[tail])
 if word=='охуительнейший':return 'великолепнейший'
 if re.fullmatch(r'похуист(?:а|у|ом|е|ы|ов|ам|ами|ах)?',word):return 'пофигист'+word[7:]
 if word=='долбоебизм':return 'глупость'
 if word=='херотень':return 'ерунда'
 if re.fullmatch(r'хреновин(?:а|ы|е|у|ой|ам|ами|ах)',word):return 'штуковин'+word[8:]
 if re.fullmatch(r'похер(?:ить|ил[аио]?|или|ю|ишь|ит|им|ите|ят)',word):
  form={'ить':'ать','ил':'ал','ила':'ала','ило':'ало','или':'али','ю':'у','ишь':'ешь','ит':'ет','им':'ем','ите':'ете','ят':'ут'}[word[5:]]
  return _inflect_action(morph,'загубить',form)
 if word=='хуяк':return 'бах'
 if word.startswith('хуякн') or word.startswith('хуйн'):
  tail=word[5:] if word.startswith('хуякн') else word[4:]
  forms={'уть':'ать','ул':'ал','ула':'ала','уло':'ало','ули':'али','у':'у','ешь':'ешь','ет':'ет','ем':'ем','ете':'ете','ут':'ут','и':'и','ите':'ите'}
  if tail in forms:return _inflect_action(morph,'шарахнуть',forms[tail])
 if word.startswith('заебательск'):
  return _inflected_like(morph,token,'замечательный','ADJF')
 promiscuous=re.fullmatch(r'бляд(?:овать|у(ю|ешь|ет|ем|ете|ют)|ова(л[аио]?|ли)|уй(те)?)',word)
 if promiscuous:
  if word=='блядовать':return 'гулять'
  if promiscuous[1]:return 'гуля'+promiscuous[1]
  if promiscuous[2]:return 'гуля'+promiscuous[2]
  return 'гуляй'+(promiscuous[3] or '')
 if re.fullmatch(r'п[ие]зданул(?:ся|ась|ось|ись)|п[ие]здануться',word):
  tail=re.search(r'(?:нуться|нулся|нулась|нулось|нулись)$',word).group()
  forms={'нуться':'аться','нулся':'ался','нулась':'алась','нулось':'алось','нулись':'ались'}
  lemma='свихнуться' if '?' in suffix or re.search(r'\b(?:ты|вы)\s*$',prefix,re.I) else 'грохнуться'
  return _inflect_action(morph,lemma,forms[tail])
 if re.fullmatch(r'х[уе]яр(?:ит|ят|ил[аио]?|или)',word) and re.search(r'\bдожд[ьяюе]\b',prefix+' '+suffix,re.I):
  return {'хуярит':'льёт','хуярят':'льют','хуярил':'лил','хуярила':'лила','хуярило':'лило','хуярили':'лили'}.get(word)
 broad_action=re.fullmatch(r'(?:хуяр|хуяч|п[ие]здяч)(ить|ю|у|ишь|ит|им|ите|ят|ат|ил[аио]?|или|ь|ьте)',word)
 if broad_action:
  ending=broad_action[1]
  return 'фигач'+{'ю':'у','ят':'ат'}.get(ending,ending)
 if word.startswith('ебаш') and re.match(r'\s*по\s+(?:враг|противник|мишен)',suffix,re.I):
  return _inflect_action(morph,'бить',{'ить':'ать','ит':'ет','ишь':'ешь','им':'ем','ите':'ете','ат':'ут','у':'у','ил':'ал','ила':'ала','или':'али'}.get(word[4:],''))
 if re.fullmatch(r'ебаш(?:ит|ат|ил[аио]?)',word):
  lemma=_near_subject(prefix,suffix,morph,{'снег':'валить','дождь':'лить','ливень':'лить','град':'сыпать',
             'музыка':'греметь','бас':'греметь','колонка':'греметь','динамик':'греметь'})
  if lemma:
   ending={'ит':'ет','ат':'ут'}.get(word[4:],'ал'+word[6:])
   return _inflect_action(morph,lemma,ending)
 if re.fullmatch(r'п[ие]зд(?:ить|и|ите|ит|ишь|им|ят|ил[аои]?)',word):
  transitive=_transitive_action(word,prefix,suffix,morph)
  if transitive:return transitive
 non_attack=_non_attack_verb_intent(word,suffix,morph)
 if non_attack:return _non_attack_fallback(non_attack,morph)
 if word in {'срать','насрать'}:
  if _indifference_intent(word,prefix,suffix):return 'плевать'
  if re.match(r'^\s+в\s+туалет\b',suffix,re.I):
   return 'ходить' if word=='срать' else 'сходить'
  return 'ходить в туалет' if word=='срать' else 'сходить в туалет'
 if word in {'пизде','жопе','заднице'} and before=='в':return 'беде'
 if word in {'жопа','задница','жопу','задницу','жопы','задницы','жопой','задницей','жопе','заднице'}:
  inflection={'жопа':'зад','задница':'зад','жопу':'зад','задницу':'зад','жопы':'зада','задницы':'зада',
              'жопой':'задом','задницей':'задом','жопе':'заду','заднице':'заду'}
  return inflection[word]
 if re.fullmatch(r'дерьм(?:о|а|у|е|ом)',word):
  return {'дерьмо':'мусор','дерьма':'мусора','дерьму':'мусору','дерьме':'мусоре','дерьмом':'мусором'}[word]
 if word=='срань':return 'ерунда'
 if word=='срач':return 'бардак'
 if re.fullmatch(r'сран(?:ый|ая|ое|ые|ого|ой|ому|ым|ыми|ых|ую|ом)',word):
  return 'дурацк'+{'ый':'ий','ая':'ая','ое':'ое','ые':'ие','ого':'ого','ой':'ой','ому':'ому',
                  'ым':'им','ыми':'ими','ых':'их','ую':'ую','ом':'ом'}[word[4:]]
 if re.fullmatch(r'еба{2,}ть',word):return 'офигеть'
 praise=_praise_form(token,prefix,morph)
 if praise:
  replacement=_praise_fallback(praise,morph)
  if replacement:return replacement
 attack=_attack_intent(source,token,start,morph)
 if attack:
  replacement=_attack_fallback(attack,morph)
  if replacement:return replacement
 # Directional and interrogative particles use the same semantic class
 # across softened and original spellings of the detected root.
 question=_question_replacement(word,suffix,morph,prefix)
 if question:return question
 if _indifference_intent(word,prefix,suffix):return 'плевать' if after=='на' else 'всё равно'
 quantity=_quantity_replacement(word,suffix,morph)
 if quantity:return quantity
 if word in {'нихера','нифига'}:return 'ничего'
 if word in {'нахер','нахрен'}:return 'прочь' if before else 'к чёрту'
 if word in {'похер','похрен'}:return 'плевать' if after=='на' else 'всё равно'
 if word in {'хера','хуя'} and before in {'какого','каких'}:return 'чёрта'
 if word in {'хуй','хер','хрен'} and after=='с':return 'фиг'
 if word=='еб' and bare:return 'блин'
 if word=='ебись':return 'разбирайся'
 if word=='заебись':return 'отлично'
 if word in _EXCLAMATION_VARIANTS:return 'ё-моё'
 if word=='ебнуться' and bare:return 'офигеть'
 if word=='пиздить' and before in {'надо','хватит','прекрати','перестань'}:return 'врать'
 if word=='нахуя':return 'зачем'
 if word=='нехуй':return 'нечего'
 if word in {'хуею','хуеем'} and before in {'я','мы'}:
  return 'в шоке'
 if word=='ебать' and after in {'как','сколько','что','какой','какая','какое','какие'}:
  return 'ого'
 if word in {'охуенно','ахуенно'}:
  return 'круто'
 if word in {'бля','блять','блядь'} and re.search(r'\bвот\s+это\s*$',prefix,re.I) and after:
  return 'же'
 # A coarse sexual-action verb has a transitive replacement so object case
 # remains grammatical. Reflexive variants preserve their own verbal form.
 sexual=re.fullmatch(r'(?:по|от|за|вы|пере)?трах(нуть|нул[аио]?|ну|нешь|нет|нем|нете|нут|ни|ните)',word)
 if sexual:
  return {'нуть':'соблазнить','нул':'соблазнил','нула':'соблазнила','нуло':'соблазнило','нули':'соблазнили',
          'ну':'соблазню','нешь':'соблазнишь','нет':'соблазнит','нем':'соблазним','нете':'соблазните',
          'нут':'соблазнят','ни':'соблазни','ните':'соблазните'}.get(sexual.group(1))
 # The root can express an ongoing reaction as well as an unexpected
 # completed event. Match the regular conjugation and retain person/tense.
 surprise=re.fullmatch(r'(?P<prefix>[ао]?)хуе(?P<ending>ю|ешь|ет|ем|ете|ют|л[аио]?|ть|ва(?:ть|л[аио]?|ли|ю|ешь|ет|ем|ете|ют)|вш(?:ий|ая|ее|ие|его|ей|ему|им|ими|их|ую))',word)
 if surprise:
  ending=surprise.group('ending')
  if ending.startswith('вш'):return 'обалде'+ending
  if surprise.group('prefix') and not ending.startswith('ва'):
   return 'офиге'+ending
  if ending in {'ю','ешь','ет','ем','ете','ют'} or ending.startswith('ва'):
   active=ending[2:] if ending.startswith('ва') else ending
   if active in {'ю','ешь','ет','ем','ете','ют','ть','л','ла','ло','ли'}:
    return 'обалдева'+active
  if ending.startswith('л') or ending=='ть':return 'обалде'+ending

 if word=='ебка' and after in {'нереальная','жесткая','жёсткая','лютая','сумасшедшая'}:return 'жесть'
 if word=='ебка' and before in {'будет','будут','начнется','начнётся','ожидается'}:
  if not re.search(r'\b(?:секс|постель|интим|партнер|партнёр)\w*\b',source,re.I):return 'жара'
 if word=='херовенько':return 'плоховато'
 original_noun=_noun_form(token,morph)
 if original_noun and original_noun[0]=='face':
  face=_noun_intent(token,prefix,suffix,morph)
  if face:
   replacement=_noun_inflected(face,prefix,suffix,morph)
   if replacement:return replacement
 if before in {'не','хватит','перестань','прекрати'} and re.fullmatch(r'п[ие]зд(?:и|ите|еть|ишь|ит)',word):
  return {'и':'ври','ите':'врите','еть':'врать','ишь':'врёшь','ит':'врёт'}[word[4:]]
 if word=='попизди' and (before=='ну' or after in {'мне','нам','тут'}):return 'рассказывай'
 missed=re.fullmatch(r'проебал([аои]?)',word)
 if missed and after in {'будильник','звонок','урок','пару','встречу','поезд','рейс','экзамен'}:
  if after=='будильник' or re.search(r'\b(?:уснул|уснула|спал|спала)\b',prefix,re.I):
   return 'проспал'+missed.group(1)
  return 'пропустил'+missed.group(1)
 if word.startswith('ебаш') and re.match(r'^\W*по\s+',suffix,re.I):
  suffix_forms={'ить':'стучать','ит':'стучит','ишь':'стучишь','ат':'стучат','у':'стучу',
                'ил':'стучал','ила':'стучала','или':'стучали','и':'стучи','ите':'стучите'}
  if word[4:] in suffix_forms:return suffix_forms[word[4:]]
 if word=='ебобо':return 'чокнутый'
 if word=='пиздохлоп':return 'балабол'
 if word=='объебос':return 'провал'
 if word=='обосрака':return 'растяпа'
 if word=='ебанашка':return 'чудачка'
 if word=='ебанат':return 'чудак'
 if word=='мудачила':return 'болван'
 if word=='трепездон':return 'болтун'
 if word=='однохуйственно':return 'одинаково'
 if word=='похуе':return 'пофиге' if before else 'пофиг'
 if word=='ахуе' and before=='в':return 'шоке'
 if word=='разъебанность':return 'разбитость'
 if word=='хуевина' and re.search(r'\b(?:лежит|лежала|стоит|стояла|висит|упала|валяется)\b',suffix,re.I):return 'штука'
 if word=='хуйня' or word=='херня' or word=='хуевина':return 'ерунда'
 if word=='лять' and (not before or prefix.endswith(',')):return 'блин'
 if re.fullmatch(r'ебанул(?:ся|ась|ось|ись)',word):
  return 'свихнул'+word[6:]
 if word.startswith('хуесос'):
  noun=_inflected_like(morph,token,'мерзавец','NOUN')
  if noun:return noun
  if word=='хуесос':return 'мерзавец'
 adjective=re.fullmatch(r'[ао]хуительн(ый|ая|ое|ые|ого|ой|ому|ым|ыми|ых|ую|ом)',word)
 if adjective:
  suffix={'ый':'ий','ая':'ая','ое':'ее','ые':'ие','ого':'его','ой':'ей','ому':'ему',
          'ым':'им','ыми':'ими','ых':'их','ую':'ую','ом':'ем'}[adjective.group(1)]
  return 'потрясающ'+suffix
 for stem,lemma in (('хуев','паршивый'),('охуенн','отличный'),('ахуенн','отличный'),
                    ('охуител','потрясающий'),('ахуител','потрясающий'),
                    ('пиздоблядск','кошмарный')):
  if word.startswith(stem):
   if stem in {'охуенн','ахуенн'} and before in {'беспредельно','невероятно','нереально','безумно','очень'}:
    lemma='крутой'
   candidate=_inflected_like(morph,token,lemma,'ADJF')
   if candidate:return candidate
 if word.startswith('охрен'):
  surprise=re.fullmatch(r'охрен(ел[аио]?|ели|еть|ею|еешь|еет|еем|еете|еют|евший|евшая|евшее|евшие|евшего|евшей|евшим|евших)',word)
  if surprise:return 'обалд'+surprise.group(1)
 if word=='сукин':return 'поганый'
 # An exclamatory infinitive followed by a nominative personal pronoun
 # expresses surprise or emphasis. Object pronouns keep the literal reading.
 if word=='ебать' and not before and after in {'я','ты','он','она','оно','мы','вы','они'}:
  return 'ого'
 if bare:
  # Isolated exclamatory captions use ordinary Russian reactions.
  if re.fullmatch(r'п[ие]зд(?:а|ец)',word):return 'капец'
  if word in {'бля','блять','блядь','епт'}:return 'блин'
  if word in {'ебать','еба'}:return 'офигеть'
  if re.fullmatch(r'(?:на|по|от|за)?ху[ий]',word):
   return {'нахуй':'к чёрту','нахуи':'к чёрту','похуй':'всё равно','похуи':'всё равно',
           'хуй':'фиг','хуи':'фиг'}.get(word)
 if _is_blya_interjection(word,prefix,suffix,morph):return 'блин'
 if re.fullmatch(r'п[ие]зд(?:а|ец)',word):
  if after=='как':return 'капец'
  if before in {'мне','тебе','ему','ей','нам','вам','им','всем'}:return 'конец'
  if word.endswith('дец') and before in {'это','просто','полный','полностью','совсем','такой'}:return 'кошмар'
  if word.endswith('дец') and re.search(r'[—–-]\s*$',prefix):return 'конец'
 if re.fullmatch(r'нах[уе][ий]',word):
  motion={'идти','пойти','уйти','уходить','шагать','отправляться','ехать','поехать','уехать','катиться','валить','послать','посылать'}
  if after in {'отсюда','оттуда','подальше'} or before and any(p.normal_form in motion for p in morph.parse(before)):return 'прочь'
  # A noisy OCR context can misread a single glyph in a motion verb.
  # Recover only a sentence-final direction, with an explicit subject and
  # other evidence of OCR corruption. Ordinary well-read verbs stay intact.
  left_words=re.findall(r'[а-яё]+',prefix.casefold())
  if not after and len(left_words)>=3 and left_words[-2] in {'я','ты','он','она','мы','вы','они'}:
   noisy=any(len(part)>=4 and not morph.word_is_known(part) for part in left_words[:-2])
   if noisy:
    normalized=before.replace('ё','е')
    for lemma in motion:
     for form in morph.parse(lemma)[0].lexeme:
      other=form.word.replace('ё','е')
      if form.tag.POS=='VERB' and len(other)==len(normalized) and sum(a!=b for a,b in zip(other,normalized))==1:
       return 'прочь'
  if before in {'кто','что','где','куда','какой','какая','какие','какое','чего','почему','когда','как','зачем'}:return 'вообще'
  if after in {'это','нужно','надо','зачем','тебе','вам','нам','мне','ему','ей'}:return 'зачем'
  if after and before and any(p.tag.POS in {'ADVB','PRCL','VERB'} for p in morph.parse(after)):
   if before in {'щас','сейчас','я','ты','он','она','мы','вы','они','да','ну'}:return 'вообще'
 if _SURPRISE_STEM.fullmatch(word):
  return 'офиг'+word[3:]
 if re.fullmatch(r'ебн(?:ешься|ется|емся|етесь|утся)',word):
  agreement={'ешься':'офигеешь','ется':'офигеет','емся':'офигеем','етесь':'офигеете','утся':'офигеют'}
  return agreement.get(word[3:])
 if re.fullmatch(r'п[ие]здюл(?:ей|и|ям|ями|ях)',word):return 'люл'+word[6:]
 if word.startswith(('заебал','заебывал')):
  tired=re.fullmatch(r'заебал(ся|ась|ось|ись)',word)
  if tired:return {'ся':'устал','ась':'устала','ось':'устало','ись':'устали'}[tired.group(1)]
  fed_up=re.fullmatch(r'заебал([аио]?)',word)
  if fed_up:return 'достал'+fed_up.group(1)
 verb=_ordinary_verb_fallback(token,morph)
 if verb:return verb
 stolen=re.fullmatch(r'п[ие]зжен(?:н)?('+_ADJECTIVE_ENDING+r')',word)
 if stolen:
  replacement='краден'+stolen.group(1)
  if morph.word_is_known(replacement):return replacement
 adjective=_adjective_fallback(token,prefix,suffix,morph)
 if adjective:return adjective
 for stem,lemma in (('ебанут','чокнутый'),('ебуч','дурацкий'),('ебан','дурацкий'),('выебист','дерзкий')):
  if word.startswith(stem):
   adjective=_inflected_like(morph,token,lemma,'ADJF')
   if adjective:return adjective
 noun=_noun_intent(token,prefix,suffix,morph)
 if noun:
  preferred=('дуралей',) if re.fullmatch(r'долб[оа]еб(?:ы|ов|ам|ами|ах)',word) else ()
  replacement=_noun_inflected(noun,prefix,suffix,morph,preferred=preferred)
  if replacement:return replacement
 for stem,lemma in (('долбоеб','болван'),('пидар','мерзавец'),('пидор','мерзавец'),
                    ('су','гадина'),('мудак','болван'),('мудил','болван')):
  if word.startswith(stem) and _INSULT_STEMS.search(word):
   noun=_inflected_like(morph,token,lemma,'NOUN')
   if noun:return noun
 return None


def _approved_fallback(source,token,start,morph):
 """The fallback is subject to the same lexical and local syntax checks."""
 from censor_rewrite import validate_draft,_known_checker,_agreement_mismatch,_adjacent_finite_verbs,_contextual_syntax_mismatch,_rhymed_pair
 candidate=_contextual_fallback(source,token,start,morph)
 if not candidate:return None
 checker=_known_checker()
 if checker is None or validate_draft(token,candidate,word_is_known=checker):return None
 if not re.fullmatch(r'[А-Яа-яЁё]+(?:[ -][А-Яа-яЁё]+){0,2}',candidate):return None
 prefix,suffix=source[:start],source[start+len(token):]
 if _agreement_mismatch(prefix,candidate.split()[0]) or _adjacent_finite_verbs(prefix,candidate) or _contextual_syntax_mismatch(candidate,suffix):return None
 result=prefix+candidate+suffix
 if _rhymed_pair(source) and not _rhymed_pair(result):return None
 return candidate


def _semantic_evidence(source,token,start,morph):
 prefix,suffix=source[:start],source[start+len(token):]
 word=token.casefold().replace('ё','е')
 return (
  _discourse_contract(word,prefix,suffix,morph),
  _non_attack_verb_intent(word,suffix,morph),
  _attack_intent(source,token,start,morph),
  _praise_form(token,prefix,morph),
  _noun_intent(token,prefix,suffix,morph),
  bool(_SURPRISE_STEM.fullmatch(token)),
  bool(re.search(r'пиздюл',word,re.I)),
  bool(_INSULT_STEMS.search(word)),
 )


def model_semantic_supported(source,token,start,morph):
 """Avoid model calls when no candidate could pass the production gate."""
 corrected=_correct_ocr_adjective_tail(_correct_noisy_surprise(token))
 if re.fullmatch(r'(?:на|по|от|за)?хуи',corrected,re.I):corrected=corrected[:-1]+'й'
 context=source[:start]+corrected+source[start+len(token):]
 evidence=_semantic_evidence(context,corrected,start,morph)
 if evidence[0] and not evidence[0][1]:return False
 return bool(any(evidence) or _approved_fallback(context,corrected,start,morph) or _split_merged_token(token,morph))



def guarded_model_replacement(context:str,target:str,*,proposer=None,diagnostic=None,allow_fallback=None):
 """Choose an adjustable, validated replacement with contextual recovery.

 Custom proposers are evaluated without fallback by default; a production
 call recovers using the linguistic rules when the local model cannot help.
 """
 import time
 started=time.monotonic()
 if allow_fallback is None:allow_fallback=proposer is None
 def report(reason,**fields):
  _emit_diagnostic(diagnostic,reason,elapsed_s=round(time.monotonic()-started,3),**fields)
 def stopped(reason,**fields):
  report(reason,**fields)
  return None
 if not isinstance(context,str) or not isinstance(target,str):return stopped('invalid_input')
 bits=re.findall(r'[А-Яа-яЁёA-Za-z0-9]+',target)
 if not bits:return stopped('invalid_target_format')
 if len(bits)>1:
  combined=_phrase_group(context,target,proposer=proposer,diagnostic=diagnostic,allow_fallback=allow_fallback)
  if not combined:return stopped('group_member_unresolved',tokens=len(bits))
  report('group_accepted',tokens=len(bits))
  return {'replacement':combined,'basis':'contextual_group'}
 original_token=bits[0]
 try:
  from censor_rewrite import _morph
  restored=_split_merged_token(original_token,_morph())
 except (ImportError,RuntimeError,OSError):restored=None
 if restored:
  parts,noise=restored
  # Replace only the recognized lexical run in the semantic context.
  # The renderer receives the whole restored caption for the whole OCR box.
  expanded=' '.join(parts)
  expanded=re.sub(r'(?i)\b(п[ие]здат[аоы]?)\s+(как)\b',lambda m:m.group(1)+', '+m.group(2),expanded)
  expanded_context=re.sub(re.escape(original_token),lambda _:expanded,context,count=1,flags=re.I)
  if expanded_context==context and original_token.casefold() not in context.casefold():expanded_context=expanded
  combined=_phrase_group(expanded_context,expanded,proposer=proposer,diagnostic=diagnostic,allow_fallback=allow_fallback)
  report('merged_words_recovered',tokens=len(parts),ocr_noise_removed=bool(noise))
  if combined:
   suffix=re.search(r'[!?.,…:;]{1,3}$',target.strip())
   if suffix and not re.search(r'[!?.,…:;]$',combined):combined+=suffix.group()
   report('group_accepted',tokens=len(parts))
   return {'replacement':combined,'basis':'contextual_group'}
  return stopped('group_member_unresolved',tokens=len(parts))
 if _partial_final_blya(original_token):
  # A merged unknown prefix may be a perfectly valid word. A model must
  # never silently replace the whole string if its boundary is unresolved.
  return stopped('merged_interjection_boundary_unresolved')
 token=_clean_context_part(re.match(r'.+',original_token))
 clean_context=re.sub(r'[А-Яа-яЁёA-Za-z0-9]+',_clean_context_part,context)
 if not profanity_spans(token):return stopped('target_not_profane')
 # Do not match the same sequence inside another word. Recognized context
 # may contain OCR artefacts around the target, but they are not its letters.
 positions=list(re.finditer(r'(?<![А-Яа-яЁёA-Za-z0-9])'+re.escape(token)+r'(?![А-Яа-яЁёA-Za-z0-9])',clean_context,re.I))
 if not positions and not re.search(r'[А-Яа-яЁёA-Za-z0-9]',clean_context):
  clean_context=token
  positions=[re.match(re.escape(token),clean_context)]
 if not positions:return stopped('target_missing_in_context')
 model_token=_correct_ocr_adjective_tail(_correct_noisy_surprise(token))
 if re.fullmatch(r'(?:на|по|от|за)?хуи',token,re.I):model_token=token[:-1]+'й'
 punctuation=re.search(r'[!?.,…:;]{1,3}$',target.strip())
 def finish(choice,basis):
  report('accepted',basis=basis)
  return {'replacement':_case_like(choice,original_token)+(punctuation.group() if punctuation else ''),'basis':basis}
 try:
  from censor_rewrite import propose_word,run_local_model,_morph,_agreement_mismatch,_adjacent_finite_verbs
  morph=_morph()
  # The common spelling variants share the same morphology and meaning.
  # Use a dictionary-recognized lexical form for the model when available.
  canonical=re.sub(r'^п[ие]зд[оа]бол', 'пиздобол',model_token,re.I)
  if canonical!=model_token and morph.word_is_known(canonical):model_token=canonical
  if len(positions)!=1:
   # When the same word appears more than once, geometry cannot identify its
   # grammatical role here. Allow identical contextual alternatives only.
   if allow_fallback:
    alternatives=[]
    for match in positions:
     source=clean_context[:match.start()]+model_token+clean_context[match.end():]
     alternatives.append(_approved_fallback(source,model_token,match.start(),morph))
    if alternatives and alternatives[0] and len(set(alternatives))==1:
     return finish(alternatives[0],'contextual_fallback')
   return stopped('ambiguous_target_occurrence',occurrences=len(positions))
  found=positions[0];prefix=clean_context[:found.start()]
  if token in {'хуле','хуля'} and not any(a<=found.start() and found.end()<=b for a,b in profanity_spans(clean_context)):
   return stopped('target_not_profane_in_context')
  suffix=clean_context[found.end():]
  source=prefix+model_token+suffix
  # OCR sometimes treats decorative fragments on either side of a single
  # exclamation as one-letter prepositions and short interjections. Such
  # scraps do not specify an actor, action or grammatical relation.
  # For clearly exclamatory forms, interpret the target as a standalone
  # reaction when the entire surrounding context is of this kind.
  left_fragments=re.findall(r'[а-яё]+',prefix,re.I)
  right_fragments=re.findall(r'[а-яё]+',suffix,re.I)
  if (re.fullmatch(r'(?:п[ие]зд(?:а|ец)|бля(?:ть|дь)?|ебать)',model_token,re.I) and
      left_fragments and right_fragments and
      all(part.casefold() in {'у','о','э','а','и'} for part in left_fragments) and
      all(part.casefold() in {'ох','ах','ух','эх','ой'} for part in right_fragments)):
   report('fragmentary_context',before_count=len(left_fragments),after_count=len(right_fragments))
   prefix='';suffix='';source=model_token;fallback_start=0
  else:fallback_start=found.start()
  if proposer is None:
   approved=trusted_replacement(source,model_token)
   if approved:return finish(approved['replacement'],approved['basis'])
  contract,non_attack,attack,praise,noun,surprise,injury,insult=_semantic_evidence(source,model_token,fallback_start,morph)
  has_class=bool(contract or non_attack or attack or praise or noun or surprise or injury or insult)
  verified_fallback=None if has_class else _approved_fallback(source,model_token,fallback_start,morph)
  if contract and not contract[1]:return stopped(contract[0])
  if not has_class and not verified_fallback:return stopped('unverified_semantics')
  options=[]
  for attempt in range(2):
   if attempt==0:
    try:proposal=(proposer or propose_word)(source,model_token)
    except Exception as exc:
     report('model_exception',attempt=attempt+1,error_type=type(exc).__name__)
     break
   elif proposer is not None:
    break
   else:
    def retry_runner(prompt,timeout):
     return run_local_model(prompt+' Учитывай падеж и число соседних слов. Если надпись короткая, используй общеупотребительную эмоциональную замену. Ответ должен состоять только из вариантов замены; не повторяй исходное слово и не переписывай всю фразу.',timeout)
    try:proposal=propose_word(source,model_token,runner=retry_runner)
    except Exception as exc:
     report('model_exception',attempt=attempt+1,error_type=type(exc).__name__)
     break
   if not isinstance(proposal,dict):
    report('model_invalid_response',attempt=attempt+1)
    continue
   rejections=[]
   for item in proposal.get('candidates',[]):
    replacement=_compact_intensified_impersonal(prefix,str(item.get('replacement','')).strip())
    if item.get('reasons'):
     reasons=[_safe_reason(r) for r in item['reasons']]
     repaired=_repair_noun_candidate(replacement,noun,prefix,suffix,morph) if set(reasons)=={'agreement_mismatch'} else None
     if not repaired:
      rejections.extend(reasons)
      continue
     replacement=repaired
     report('noun_agreement_repaired',attempt=attempt+1)
    if not re.fullmatch(r'[А-Яа-яЁё]+(?:[ -][А-Яа-яЁё]+){0,2}',replacement) or profanity_spans(replacement):
     rejections.append('format_or_profanity')
     continue
    normalized_choice=_normal(replacement)
    if contract and normalized_choice not in contract[1]:
     rejections.append(contract[0])
     continue
    if non_attack and not _non_attack_matching(replacement,non_attack,morph):
     rejections.append(non_attack[0])
     continue
    if not has_class and (not verified_fallback or normalized_choice!=_normal(verified_fallback)):
     rejections.append('unverified_semantics')
     continue
    if noun and (not _noun_matching(replacement,noun,morph) or _agreement_mismatch(prefix,replacement)):
     repaired=_repair_noun_candidate(replacement,noun,prefix,suffix,morph)
     if not repaired:
      rejections.append('noun_semantic_class_or_form')
      continue
     replacement=repaired
     report('noun_agreement_repaired',attempt=attempt+1)
    first=re.match(r'[А-Яа-яЁё]+',replacement).group()
    if _agreement_mismatch(prefix,first) or _adjacent_finite_verbs(prefix,replacement):
     rejections.append('agreement_or_adjacency')
     continue
    if praise and not _praise_matching(replacement,praise,morph):
     rejections.append('praise_semantic_class_or_form')
     continue
    if attack and not _attack_matching(replacement,attack,morph):
     rejections.append('attack_semantic_class_or_form')
     continue
    if surprise:
     normalized=replacement.casefold().replace('ё','е')
     colloquial=bool(re.fullmatch(r'офиг(?:ел[аио]?|ели|еть|ею|еешь|еет|еем|еете|еют|евал[аио]?|евали)',normalized))
     if not colloquial and normalized not in {'в шоке','в изумлении'} and not any(x.normal_form in _SURPRISE_LEMMAS for x in morph.parse(first)):
      rejections.append('surprise_semantic_class')
      continue
     if colloquial:
      src_end=re.search(r'(ел[аои]?|ели)$',model_token,re.I);dst_end=re.search(r'(ел[аои]?|ели)$',normalized,re.I)
      if src_end and dst_end and src_end.group().casefold()!=dst_end.group().casefold():
       rejections.append('surprise_inflection')
       continue
    if injury:
     if not re.fullmatch(r'люл(?:ей|и|ям|ями|ях)',first,re.I) and not any(x.normal_form in _INJURY_LEMMAS for x in morph.parse(first)):
      rejections.append('injury_semantic_class')
      continue
    if not noun and insult:
     src=[x for x in morph.parse(token) if x.tag.POS=='NOUN']
     forms=[x for x in morph.parse(replacement) if x.tag.POS=='NOUN' and x.normal_form in _INSULT_LEMMAS] if ' ' not in replacement else []
     if not any((not a.tag.number or not b.tag.number or a.tag.number==b.tag.number) and
                (not a.tag.case or not b.tag.case or a.tag.case==b.tag.case) for a in src for b in forms):
      rejections.append('insult_semantic_class')
      continue
    options.append(replacement)
   reasons=sorted(set(rejections+[_safe_reason(r) for r in proposal.get('reasons',[])]))
   report('model_attempt',attempt=attempt+1,proposed_count=len(proposal.get('candidates',[])),
          accepted_count=len(options),rejection_codes=reasons,model_elapsed_s=proposal.get('seconds') if isinstance(proposal.get('seconds'),(int,float)) else None)
   if options or 'model_unavailable' in reasons:break
   # For an identified strike the regular, validated alternative is more
   # reliable than repeating a neutral model prompt after a semantic miss.
   if allow_fallback and (attack or praise or noun) and not options:
    fallback=_approved_fallback(source,model_token,fallback_start,morph)
    if fallback:return finish(fallback,'contextual_fallback')
  if not options:
   if allow_fallback:
    choice=_approved_fallback(source,model_token,fallback_start,morph)
    if choice:return finish(choice,'contextual_fallback')
    report('contextual_fallback_unavailable')
   return stopped('no_model_candidate')
  choice=options[0]
  previous=re.search(r'([А-Яа-яЁё]+)\s+$',prefix)
  motion={'идти','пойти','уйти','уходить','шагать','отправляться'}
  if previous and any(x.normal_form in motion for x in morph.parse(previous.group(1))):
   preferred=[v for v in options if v.casefold() in {'прочь','домой','лесом','вон','отсюда'}]
   if preferred:choice=preferred[0]
   elif allow_fallback and re.fullmatch(r'нах[уе][ий]',model_token,re.I):
    fallback=_approved_fallback(source,model_token,fallback_start,morph)
    if fallback:return finish(fallback,'contextual_fallback')
  elif re.match(r'^\s+как\b',suffix,re.I):
   preferred=[v for v in options if v.casefold() in {'капец','жесть','ужас','кошмар'}]
   if preferred:choice=preferred[0]
  if re.fullmatch(r'пох[уе][ий]',model_token,re.I) and previous and previous.group(1).casefold() in {'мне','тебе','ему','ей','нам','вам','им'}:
   compact=[v for v in options if v.casefold() in {'пофиг','плевать'}]
   if compact:choice=min(compact,key=len)
  if allow_fallback and re.fullmatch(r'нах[уе][ий]',model_token,re.I) and previous and previous.group(1).casefold() in {'кто','что','где','куда','какой','какая','какие','какое','чего','почему','когда','как','зачем'}:
   preferred=[v for v in options if v.casefold() in {'вообще','правда','в самом деле'}]
   if preferred:choice=preferred[0]
   else:
    fallback=_approved_fallback(source,model_token,fallback_start,morph)
    if fallback:return finish(fallback,'contextual_fallback')
  if allow_fallback and re.fullmatch(r'п[ие]зд(?:а|ец)',model_token,re.I) and not re.search(r'[а-яёa-z0-9]',prefix+suffix,re.I):
   preferred=[v for v in options if v.casefold() in {'капец','жесть','ужас','кошмар','конец','беда','катастрофа'}]
   if preferred:choice=preferred[0]
   else:
    fallback=_approved_fallback(source,model_token,fallback_start,morph)
    if fallback:return finish(fallback,'contextual_fallback')
  return finish(choice,'local_model_contextual')
 except Exception as exc:
  return stopped('semantic_exception',error_type=type(exc).__name__)
