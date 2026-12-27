"""Local, conservative draft generation for profane sticker captions.

A passing draft is not proof of semantic equivalence: callers must use a
separate semantic/presentation gate or retain the existing blur.
"""
from __future__ import annotations
import json,os,re,subprocess,tempfile,time
from pathlib import Path
from russian_profanity import profanity_spans

ROOT=Path(__file__).resolve().parent
EXE=Path('C:/Users/1/AppData/Local/llama.cpp/llama-cli.exe')
MODEL=Path('D:/OllamaData/blobs/sha256-1278394b693672ac2799eadc9a83fd98259a6a88a40acfb1dcaa6c6fc895a606')
WORD=re.compile(r'[А-Яа-яЁё]+')

def _has_bad(text):
 return any(profanity_spans(w) for w in WORD.findall(text))

def _rhyme_tail(word):
 return word.casefold().replace('ё','е')[-4:]

def _rhymed_pair(text):
 # Only a strong exact ending is inferred; a missing rhyme is not evidence
 # that a phrase should be rewritten without one.
 m=re.fullmatch(r'\s*([А-Яа-яЁё]{4,})\s*[-–—]\s*([А-Яа-яЁё]{4,})[.!?]*\s*',text)
 return bool(m and _rhyme_tail(m[1])==_rhyme_tail(m[2]))

def validate_draft(source, candidate, *, word_is_known=None):
 """Return typed reasons; unknown colloquialisms are held, not rejected as errors."""
 if not isinstance(source,str) or not isinstance(candidate,str):return ['invalid_type']
 if not source.strip() or not candidate.strip():return ['empty']
 if len(source)>600 or len(candidate)>600:return ['too_long']
 if '\n' in candidate or '\r' in candidate:return ['multiple_lines']
 candidate=candidate.strip()
 reasons=[]
 if _has_bad(candidate):reasons.append('profanity_remaining')
 if _has_bad(source) and source.casefold().strip()==candidate.casefold().strip():reasons.append('unchanged')
 if len(candidate)>max(80,len(source)*2):reasons.append('expansion')
 if re.search(r'[А-Яа-яЁё][A-Za-z]|[A-Za-z][А-Яа-яЁё]',candidate):reasons.append('mixed_alphabet')
 if _rhymed_pair(source) and not _rhymed_pair(candidate):reasons.append('rhyme_lost')
 if word_is_known is not None:
  original={w.casefold().replace('ё','е') for w in WORD.findall(source)}
  for w in WORD.findall(candidate):
   if len(w)>=4 and w.casefold().replace('ё','е') not in original and not word_is_known(w):
    reasons.append('unknown_word:'+w);break
 return reasons


_SUBJECT_PRONOUNS={'я','мы','ты','вы','он','она','оно','они'}



def validate_phrase_preservation(source,candidate):
 """Check that a full-phrase rewrite retains its independently clean words.

 This is a conservative structural check, not a claim of semantic proof.
 In particular a visible subject, negation, comparison and object cannot
 silently disappear because the model drafts a more generic caption.
 """
 if not isinstance(source,str) or not isinstance(candidate,str):return ['invalid_type']
 word_pattern=re.compile(r'[А-Яа-яЁёA-Za-z0-9]+')
 source_words=list(word_pattern.finditer(source))
 destination_words=[w.group() for w in word_pattern.finditer(candidate)]
 normalized=lambda word:word.casefold().replace('ё','е')
 original=[normalized(w.group()) for w in source_words]
 rewritten=[normalized(w) for w in destination_words]
 clean=[(i,word) for i,word in enumerate(original) if not profanity_spans(word)]
 cursor=0;alignment={}
 for index,word in clean:
  try:destination_index=rewritten.index(word,cursor)
  except ValueError:return ['clean_words_changed']
  alignment[index]=destination_index;cursor=destination_index+1
 subjects=[word for _,word in clean if word in _SUBJECT_PRONOUNS]
 if subjects and [word for word in rewritten if word in _SUBJECT_PRONOUNS]!=subjects:
  return ['subject_changed']
 # Check a single offensive span between preserved anchors using the same
 # semantic classes used by the production word-level path. This prevents
 # a full-sentence draft from passing merely because surrounding words match.
 try:
  from rewrite_policy import guarded_model_replacement,_normal
 except (ImportError,RuntimeError,OSError):
  return ['semantic_unavailable']
 def checked_replacement(match,replacement):
  token=match.group().casefold()
  events=[]
  selected=guarded_model_replacement(source,token,
     proposer=lambda *args: {'candidates':[{'replacement':replacement,'reasons':[]}]},
     allow_fallback=False,diagnostic=events.append)
  if not selected or _normal(selected['replacement'])!=_normal(replacement):
   reasons=[reason for event in events for reason in event.get('rejection_codes',[])]
   return reasons or ['unverified_semantics']
  return []

 anchors=[(-1,-1)]+[(index,destination_index) for index,destination_index in alignment.items()]+[(len(source_words),len(destination_words))]
 for (source_left,destination_left),(source_right,destination_right) in zip(anchors,anchors[1:]):
  source_count=source_right-source_left-1
  destination_count=destination_right-destination_left-1
  if source_count==0:
   if destination_count:return ['invented_clean_context']
   continue
  if source_count>1:
   # Find a unique monotone alignment with up to three candidate words per
   # target. All individual substitutions must pass the same semantic gate.
   # Memoization bounds the search; this never calls the model.
   from functools import lru_cache
   @lru_cache(maxsize=None)
   def align(i,j):
    if i==source_right:return int(j==destination_right)
    remaining=source_right-i
    available=destination_right-j
    if not remaining<=available<=3*remaining:return 0
    count=0
    for end in range(j+1,min(destination_right,j+3)+1):
     if not checked_replacement(source_words[i],' '.join(destination_words[j:end])):
      count+=align(i+1,end)
      if count>1:return 2
    return count
   if align(source_left+1,destination_left+1)!=1:return ['unverified_adjacent_targets']
   continue
  reasons=checked_replacement(source_words[source_left+1],' '.join(destination_words[destination_left+1:destination_right]))
  if reasons:return reasons
 return []


def _known_checker():
 try:
  from functools import lru_cache
  known=_morph().word_is_known
  common={'капец','ёпта','треш','трэш','фигня','движуха','люлей','люли','пофиг','пофиге'}
  return lambda word: (word.casefold() in common
   or bool(re.fullmatch(r'офиг(?:ел[аио]?|ели|еть|ею|еешь|еет|еем|еете|еют|евал[аио]?|евали)',word,re.I))
   or bool(re.fullmatch(r'(?:по)?шп[её]ха(?:ть|ю|ешь|ет|ем|ете|ют|л[аио]?|й|йте)(?:ся|сь)?',word,re.I))
   or bool(re.fullmatch(r'пофигист(?:а|у|ом|е|ы|ов|ам|ами|ах)?',word,re.I))
   or bool(re.fullmatch(r'фигач(?:ить|у|ишь|ит|им|ите|ат|ил[аио]?|или|ь|ьте)',word,re.I))
   or bool(re.fullmatch(r'(?:по)?шп[её]ха(?:ющ|вш)(?:ий|ая|ее|ие|его|ей|ему|им|ими|их|ую|ем|ею)(?:ся)?',word,re.I))
   or bool(re.fullmatch(r'(?:по)?шп[её]ха(?:я|в|вши|ясь|вшись)',word,re.I))
   or known(word))
 except (ImportError,RuntimeError,OSError):return None

from functools import lru_cache
@lru_cache(maxsize=1)
def _morph():
 import pymorphy3
 return pymorphy3.MorphAnalyzer()

def build_prompt(source,scene=''):
 data=json.dumps({'caption':source,'scene_description':scene},ensure_ascii=False)
 return ('Ты редактор коротких надписей для стикеров. Замени мат естественными словами, '
 'сохрани действие, адресата, эмоцию и игру слов. Если исходник рифмуется, сохрани рифму. '
 'Не придумывай подробности. Используй существующие русские слова; всё равно пишется раздельно. '
 'Если нельзя уверенно сохранить смысл, верни СОМНЕВАЮСЬ. Не повторяй мат. '
 'Дай только одну итоговую надпись без кавычек, объяснений и исходника. Данные: '+data)

def parse_cli_output(raw):
 text=raw.replace('\r\n','\n')
 # Boundaries distinguish the echoed input from the completed answer.
 match=re.search(r'(?s)\n> [^\n]*\n\s*\n(.*?)\n\s*\n\[ Prompt:',text)
 if not match:raise RuntimeError('model_output_unparseable')
 result=match.group(1).strip().strip('«»\"').strip()
 if not result:raise RuntimeError('model_output_empty')
 return result

def run_local_model(prompt,timeout=90):
 """Run already installed local Gemma; prompt via UTF-8 file; no shell/network."""
 if not EXE.is_file() or not MODEL.is_file():raise RuntimeError('local_model_unavailable')
 with tempfile.TemporaryDirectory(prefix='rewrite-',dir=ROOT) as folder:
  path=Path(folder)/'prompt.txt';path.write_text(prompt,encoding='utf8',newline='\n')
  args=[str(EXE),'-m',str(MODEL),'-f',str(path),'-n','128','--reasoning','off','--temp','0','--no-display-prompt','--single-turn','--no-warmup','-ngl','0','-t','4','-tb','4','-c','2048']
  env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=''
  start=time.monotonic()
  p=subprocess.run(args,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=env,timeout=timeout,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)|getattr(subprocess,'BELOW_NORMAL_PRIORITY_CLASS',0))
  raw=p.stdout.decode('utf8','replace')
  if p.returncode:raise RuntimeError('local_model_failed')
  # The CLI echoes the input prompt even with --no-display-prompt. Extract
  # only the actual final answer, never the echo or performance footer.
  answer=parse_cli_output(raw)
  return {'text':answer,'raw':raw,'seconds':round(time.monotonic()-start,3)}

def propose_rewrite(source, scene='', *, runner=run_local_model, timeout=90):
 """Generate and validate. A passing candidate STILL needs semantic review."""
 if not isinstance(source,str) or not source.strip() or len(source)>600:return {'status':'hold','reasons':['invalid_source']}
 if not _has_bad(source):return {'status':'unchanged','text':source,'reasons':[],'semantic_verified':False}
 try:result=runner(build_prompt(source,scene),timeout=timeout)
 except (OSError,RuntimeError,subprocess.TimeoutExpired) as e:return {'status':'hold','reasons':['model_unavailable'],'error_type':type(e).__name__}
 candidate=result.get('text','')
 checker=_known_checker()
 reasons=validate_draft(source,candidate,word_is_known=checker)
 reasons.extend(validate_phrase_preservation(source,candidate))
 if checker is None:reasons.append('lexicon_unavailable')
 if 'сомневаюсь' in candidate.casefold():reasons.append('model_uncertain')
 return {'status':'hold' if reasons else 'candidate','text':candidate,'reasons':reasons,'semantic_verified':False,'raw':result.get('raw',''),'seconds':result.get('seconds')}


def _agreement_mismatch(prefix, replacement):
 """Detect obvious adjective agreement conflicts; not a grammar proof."""
 m=re.search(r'([А-Яа-яЁё]+(?:[-‑–][А-Яа-яЁё]+)*)\s+$',prefix)
 if not m:return False
 # Russian «это» can stand alone as a predicative demonstrative before
 # a noun or adjective phrase (Это хороший план). Do not require neuter
 # agreement in that syntactically ambiguous position. Other demonstrative
 # forms (этот, эта, эти, этого) still constrain their following noun.
 if m.group(1).casefold()=='это':return False
 morph=_morph();previous=morph.parse(re.sub(r'[‑–]','-',m.group(1)));parsed=morph.parse(replacement)
 adjectives=[p for p in previous if p.tag.POS=='ADJF']
 nouns=[p for p in parsed if p.tag.POS=='NOUN']
 candidates=nouns or [p for p in parsed if p.tag.POS in ('ADJF','PRTF')]
 if not adjectives or not candidates:return False
 for adjective in adjectives:
  for candidate in candidates:
   if adjective.tag.number and candidate.tag.number and adjective.tag.number!=candidate.tag.number:continue
   if adjective.tag.case and candidate.tag.case and adjective.tag.case!=candidate.tag.case:continue
   if adjective.tag.number=='sing' and candidate.tag.number=='sing' and adjective.tag.gender and candidate.tag.gender and adjective.tag.gender!=candidate.tag.gender:continue
   if adjective.tag.case=='accs' and adjective.tag.animacy and candidate.tag.animacy and adjective.tag.animacy!=candidate.tag.animacy:continue
   return False
 return True

def _adjacent_finite_verbs(prefix,replacement):
 m=re.search(r'([А-Яа-яЁё]+)\s+$',prefix)
 first=WORD.match(replacement)
 if not m or not first:return False
 left=_morph().parse(m.group(1))
 if not left or left[0].tag.POS!='VERB':return False
 # A filler adverb does not make two adjacent finite verbs grammatical.
 # Allow a coordinating conjunction, because it can legitimately add a verb.
 for word in WORD.findall(replacement):
  parsed=_morph().parse(word)
  if not parsed:return False
  if parsed[0].tag.POS=='CONJ':return False
  if parsed[0].tag.POS=='VERB':return True
  if parsed[0].tag.POS not in ('ADVB','PRCL'):return False
 return False

def _contextual_syntax_mismatch(replacement,suffix):
 """Reject observed invalid government patterns, without claiming full parsing."""
 following=WORD.search(suffix)
 if not following:return False
 if replacement.casefold()=='неважно' and following.group().casefold()=='на':return True
 first=WORD.match(replacement)
 if not first:return False
 forms=_morph().parse(first.group())
 if any(item.normal_form=='надоесть' and item.tag.POS=='VERB' for item in forms):
  next_forms=_morph().parse(following.group())
  if next_forms and next_forms[0].tag.POS=='INFN':return True
 return False

def build_word_prompt(source, target, scene=''):
 data=json.dumps({'caption':source,'replace_only':target,'scene_description':scene},ensure_ascii=False)
 isolated=source.strip(' \t\n!?.,:;…').casefold()==target.strip(' \t\n!?.,:;…').casefold()
 guidance=('Для отдельного матерного слова на стикере учитывай обычное эмоциональное значение: предложи естественную короткую разговорную реакцию. '
 'Не добавляй ситуации и подробности. Если никакой близкий по смыслу вариант подобрать нельзя, напиши СОМНЕВАЮСЬ. ') if isolated else 'Не придумывай ситуацию по неполному тексту. Если смысл или рифма неясны, напиши СОМНЕВАЮСЬ. '
 return ('Ты редактор стикеров. Замени только указанное грубое слово естественным русским выражением без мата. '
 'Сохрани смысл, эмоцию и рифму с окружающими словами, если она есть. Не меняй остальные слова. '
 +guidance+
 'Дай до трёх разных вариантов через знак |, каждый — одно слово или короткая фраза. Без кавычек и пояснений. Данные: '+data)

def propose_word(source, target, scene='', *, offset=None, runner=run_local_model, timeout=90):
 """Return a candidate for precisely one input span, never a semantic guarantee.

 Status candidate means only structural checks passed. Caller must independently
 verify semantic faithfulness and accurate image geometry, otherwise use blur.
"""
 if not isinstance(source,str) or not isinstance(target,str) or not isinstance(scene,str) or not source or not target or len(source)>600 or len(target)>100 or len(scene)>600:
  return {'status':'hold','reasons':['invalid_input'],'semantic_verified':False}
 positions=[m.start() for m in re.finditer(re.escape(target),source,re.IGNORECASE)]
 if offset is None:
  if len(positions)!=1:return {'status':'hold','reasons':['ambiguous_target'],'semantic_verified':False}
  start=positions[0]
 elif type(offset)!=int or offset not in positions:
  return {'status':'hold','reasons':['invalid_offset'],'semantic_verified':False}
 else:start=offset
 end=start+len(target)
 if not _has_bad(target):return {'status':'hold','reasons':['target_not_profane'],'semantic_verified':False}
 if (start>0 and source[start-1].isalpha()) or (end<len(source) and source[end].isalpha()):
  return {'status':'hold','reasons':['partial_word_target'],'semantic_verified':False}
 try:res=runner(build_word_prompt(source,target,scene),timeout=timeout)
 except (OSError,RuntimeError,subprocess.TimeoutExpired) as e:
  return {'status':'hold','reasons':['model_unavailable'],'error_type':type(e).__name__,'semantic_verified':False}
 raw_text=res.get('text','').strip()
 # Split only the expected compact format; never parse the input echo.
 options=[part.strip().strip('«»\"').strip() for part in raw_text.split('|') if part.strip()]
 if not options or len(options)>3:
  return {'status':'hold','reasons':['invalid_candidates'],'semantic_verified':False,'raw':res.get('raw',''),'seconds':res.get('seconds')}
 checker=_known_checker();evaluated=[]
 for replacement in options:
  # Some models return the full hyphenated compound instead of its second
  # word. Remove only an exact already-present neighbour, never novel text.
  neighbour=re.search(r'([А-Яа-яЁё]+[-–—])$',source[:start])
  if neighbour and replacement.casefold().startswith(neighbour.group(1).casefold()):
   replacement=replacement[len(neighbour.group(1)):]
  # Trim exact neighbouring words repeated by the model.
  previous=re.search(r'([А-Яа-яЁё]+)\s+$',source[:start])
  if previous and replacement.casefold().startswith(previous.group(1).casefold()+' '):
   replacement=replacement[len(previous.group(1)):].lstrip()
  following=re.match(r'^\s+([А-Яа-яЁё]+)',source[end:])
  if following and replacement.casefold().endswith(' '+following.group(1).casefold()):
   replacement=replacement[:-(len(following.group(1))+1)].rstrip()
  replacement=re.sub(r'(?i)\bвс[её]равно\b',lambda m:'ВСЁ РАВНО' if m.group().isupper() else 'всё равно',replacement)
  reasons=validate_draft(target,replacement,word_is_known=checker)
  if checker is None:reasons.append('lexicon_unavailable')
  if not re.fullmatch(r'[А-Яа-яЁё]+(?:[ -][А-Яа-яЁё]+){0,2}',replacement):reasons.append('invalid_replacement_format')
  if 'сомневаюсь' in replacement.casefold():reasons.append('model_uncertain')
  rewritten=source[:start]+replacement+source[end:]
  if _rhymed_pair(source) and not _rhymed_pair(rewritten):reasons.append('rhyme_lost')
  first_word=WORD.match(replacement)
  if checker is not None and first_word and _agreement_mismatch(source[:start],first_word.group()):reasons.append('agreement_mismatch')
  if checker is not None and _adjacent_finite_verbs(source[:start],replacement):reasons.append('adjacent_finite_verbs')
  if checker is not None and _contextual_syntax_mismatch(replacement,source[end:]):reasons.append('context_syntax_mismatch')
  evaluated.append({'replacement':replacement,'text':rewritten,'reasons':list(dict.fromkeys(reasons))})
 selected=next((x for x in evaluated if not x['reasons']),evaluated[0])
 return {'status':'hold' if selected['reasons'] else 'candidate','replacement':selected['replacement'],'span':[start,end],
         'text':selected['text'],'reasons':selected['reasons'],'candidates':evaluated,'semantic_verified':False,
         'raw':res.get('raw',''),'seconds':res.get('seconds')}
