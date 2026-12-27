import unittest
from rewrite_policy import guarded_model_replacement,_correct_noisy_surprise,_correct_ocr_adjective_tail

def sample(*items):
 return lambda source,target:{'candidates':[{'replacement':text,'reasons':reasons} for text,reasons in items]}

class GuardedModelTests(unittest.TestCase):
 def test_different_syntax_preserves_the_discourse_role(self):
  from russian_profanity import use_profanity_level
  cases=(
   ('иди ты уже нахуй','нахуй','в траву','прочь'),
   ('пошёл бы ты нахуй','нахуй','в поле','прочь'),
   ('да пошлите его уже нахуй','нахуй','в аптеку','прочь'),
   ('как я послал тебя нахуй вчера','нахуй','в траву','прочь'),
   ('куда ты пошел нахуй?','нахуй','в траву','вообще'),
   ('идите вы все нахер','нахер','в огород','прочь'),
   ('что ты нахуй делаешь','нахуй','прочь','вообще'),
   ('куда ты нахуй едешь','нахуй','в сад','вообще'),
   ('нахер мне эта штука нужна','нахер','прочь','зачем'),
   ('закрой нахуй дверь','нахуй','в огород','уже'),
   ('мы в пизде','пизде','шкафу','беде'),
   ('он оказался в жопе','жопе','шкафу','беде'),
   ('мне надо срать в туалет','срать','танцевать','ходить'),
   ('пиздец как холодно','пиздец','банан','капец'),
   ('это просто пиздец','пиздец','праздник','кошмар'),
   ('ебать как красиво','ебать','побежать','ого'),
   ('он уебал домой','уебал','ударил','ушел'),
   ('я ебану кофе','ебану','ударю','выпью'))
  with use_profanity_level('extended'):
   for context,target,bad,good in cases:
    with self.subTest(context=context):
     self.assertIsNone(guarded_model_replacement(context,target,proposer=sample((bad,[]))))
     selected=guarded_model_replacement(context,target,proposer=sample((bad,[]),(good,[])))
     self.assertIsNotNone(selected)
     self.assertEqual(selected['replacement'].replace('ё','е'),good.replace('ё','е'))

 def test_unclassified_model_only_words_are_held_without_calling_model(self):
  from unittest.mock import Mock
  proposer=Mock(return_value={'candidates':[{'replacement':'обнять','reasons':[]}]})
  result=guarded_model_replacement('он переебал всех','переебал',proposer=proposer,allow_fallback=True)
  self.assertIsNone(result)
  proposer.assert_not_called()

 def test_full_line_cannot_bypass_word_semantics(self):
  from censor_rewrite import validate_phrase_preservation
  from russian_profanity import use_profanity_level
  cases=(
   ('иди ты нахуй и не пизди','иди ты в траву и не ври'),
   ('мы в пизде, блядь','мы в шкафу, блин'),
   ('нахуй ты пришёл, блядь','в траву ты пришёл, блин'),
   ('мне срать, блядь','мне плясать, блин'),
   ('ебать блядь','погода прекрасная'),
   ('иди нахуй и вернись','иди прочь и вернись завтра'))
  with use_profanity_level('extended'):
   for source,candidate in cases:
    with self.subTest(source=source):
     self.assertTrue(validate_phrase_preservation(source,candidate))
   self.assertEqual(validate_phrase_preservation('иди нахуй, блядь','иди прочь, блин'),[])
   self.assertEqual(validate_phrase_preservation('мне похуй, блядь','мне всё равно, блин'),[])

 def test_dismissal_rejects_unrelated_destinations_even_after_pronoun(self):
  for context in ('иди ты нахуй','пошёл он нахуй','пошлите его нахуй','уходи-ка ты нахуй'):
   with self.subTest(context=context):
    self.assertIsNone(guarded_model_replacement(context,'нахуй',proposer=sample(('в траву',[]))))
    choice=guarded_model_replacement(context,'нахуй',proposer=sample(('в траву',[])),allow_fallback=True)
    self.assertEqual(choice['replacement'],'прочь')
 def test_elliptical_question_supplies_the_missing_object_in_legacy_word_route(self):
  self.assertIsNone(guarded_model_replacement('нахуй надо','нахуй',proposer=sample(('зачем',[]))))
  choice=guarded_model_replacement('нахуй надо','нахуй',proposer=sample(('зачем',[])),allow_fallback=True)
  self.assertEqual(choice['replacement'],'зачем это')
 def test_person_insult_cannot_replace_face_or_question_object(self):
  for context,target,wrong,correct in (
   ('Но еблет тебе разгрызу','еблет','дурак','лицо'),
   ('По еблету','еблету','дураку','лицу'),
   ('хуле ты мне сделаешь','хуле','запутаюсь','что'),
   ('я флексер блядь','блядь','запутаюсь','блин')):
   with self.subTest(context=context):
    self.assertIsNone(guarded_model_replacement(context,target,proposer=sample((wrong,[]))))
    selected=guarded_model_replacement(context,target,proposer=sample((wrong,[])),allow_fallback=True)
    self.assertEqual(selected['replacement'],correct)
 def test_colloquial_variants_preserve_discourse_function(self):
  for context,target,wrong,correct in (
   ('хули ты так сделал?','хули','что','зачем'),
   ('хуля ты смеёшься?','хуля','запутаюсь','зачем'),
   ('нахуй ты пришёл?','нахуй','прочь','зачем'),
   ('смысле нахуй','нахуй','прочь','вообще'),
   ('Что нахуй ты делаешь?','нахуй','к чёрту','вообще'),
   ('мне пох на них','пох','офигею','плевать'),
   ('мне похую','похую','офигею','всё равно'),
   ('мне похуям','похуям','по чертям','всё равно'),
   ('у меня дохуя дел','дохуя','ничего','много'),
   ('я нихуя не понял','нихуя','много','ничего'),
   ('я нихуя не спал','нихуя','ничего','совсем'),
   ('нехуя делать','нехуя','много','нечего'),
   ('йопт, опять','йопт','запутаюсь','ё-моё'),
   ('блеать, опять','блеать','запутаюсь','блин')):
   with self.subTest(context=context):
    self.assertIsNone(guarded_model_replacement(context,target,proposer=sample((wrong,[]))))
    result=guarded_model_replacement(context,target,proposer=sample((wrong,[])),allow_fallback=True)
    self.assertEqual(result['replacement'],correct)
  self.assertIsNone(guarded_model_replacement('хуля судьбу','хуля',proposer=sample(('зачем',[])),allow_fallback=True))
 def test_merged_slang_cannot_disappear_in_model_draft(self):
  result=guarded_model_replacement('яфлексерблять','яфлексерблять',
   proposer=sample(('запутаюсь',[])),allow_fallback=True)
  self.assertEqual(result['replacement'],'я флексер блин')
 def test_model_selects_natural_insult_not_adjective(self):
  p=sample(('мерзкие',[]),('гадины',[]))
  self.assertEqual(guarded_model_replacement('пидарасы вы суки','суки',proposer=p)['replacement'],'гадины')
  self.assertEqual(guarded_model_replacement('пидарасы вы суки','пидарасы',proposer=sample(('гады',[])))['replacement'],'гады')
 def test_unknown_or_wrong_class_is_held(self):
  self.assertIsNone(guarded_model_replacement('ох таких пиздюлей получишь','пиздюлей',proposer=sample(('накаток',[]))))
  self.assertEqual(guarded_model_replacement('ох таких пиздюлей получишь','пиздюлей',proposer=sample(('люлей',[])))['replacement'],'люлей')
  self.assertIsNone(guarded_model_replacement('пидарасы вы суки','суки',proposer=sample(('мерзкие',[]),('яблоки',[]))))
  self.assertIsNone(guarded_model_replacement('суки суки','суки',proposer=sample(('гадины',[]))))
 def test_contextual_model_is_not_limited_to_insults(self):
  for context,target,options,expected in [
   ('ты идёшь нахуй','нахуй',[('в топку',[]),('прочь',[])],'прочь'),
   ('на этой ноте ты идешь нахуи','нахуи_',[('прочь',[])],'прочь'),
   ('пиздец как обидно','пиздец',[('капец',[])],'капец'),
   ('ебка нереальная','ебка',[('жесть',[]),('мощь',[])],'жесть')]:
   with self.subTest(context=context):
    self.assertEqual(guarded_model_replacement(context,target,proposer=sample(*options))['replacement'],expected)
 def test_surprise_preserves_meaning_across_inflections(self):
  for context,target,bad,good in [('Папочка ахуел','ахуел','поехал','офигел'),('она охуела','охуела','уехала','офигела'),('они охуели','охуели','уехали','офигели')]:
   with self.subTest(context=context):
    result=guarded_model_replacement(context,target,proposer=sample((bad,[]),(good,[])))
    self.assertEqual(result['replacement'],good)
 def test_surprise_rejects_mismatched_gender_before_selecting(self):
  choice=guarded_model_replacement('она охуела','охуела',proposer=sample(('офигел',[]),('офигела',[])))
  self.assertEqual(choice['replacement'],'офигела')
 def test_ocr_insertions_are_corrected_only_for_unambiguous_forms(self):
  self.assertEqual(_correct_noisy_surprise('ажхуелт'),'ахуел')
  self.assertEqual(_correct_noisy_surprise('ахуел'),'ахуел')
  self.assertEqual(_correct_noisy_surprise('похуист'),'похуист')
  received=[]
  def proposer(context,target):
   received.append((context,target));return {'candidates':[{'replacement':'офигел','reasons':[]}]}
  result=guarded_model_replacement('Папочка ажхуелт','ажхуелт',proposer=proposer)
  self.assertEqual(result['replacement'],'офигел');self.assertEqual(received[0],('папочка ахуел','ахуел'))
 def test_adjective_ocr_tail_and_agreement(self):
  self.assertEqual(_correct_ocr_adjective_tail('выебистыьи2'),'выебистый')
  seen=[]
  def proposer(context,target):
   seen.append((context,target));return {'candidates':[{'replacement':'дерзкие','reasons':[]},{'replacement':'дерзкий','reasons':[]}]}
  result=guarded_model_replacement('ТАКОЙ выебистыьи2','ВЫЕБИСТЫЬИ2_',proposer=proposer)
  self.assertEqual(result['replacement'],'ДЕРЗКИЙ');self.assertEqual(seen[0],('такой выебистый','выебистый'))
 def test_mixed_script_letters_are_normalized_before_model(self):
  received=[]
  def proposer(context,target):
   received.append((context,target));return {'candidates':[{'replacement':'офигел','reasons':[]}]}
  result=guarded_model_replacement('Папочка ахyел','ахyел',proposer=proposer)
  self.assertEqual(result['replacement'],'офигел')
  self.assertEqual(received[0],('папочка ахуел','ахуел'))
 def test_intensifier_compacts_impersonal_phrase_without_changing_other_contexts(self):
  for adverb,answer,expected in [('абсолютно','мне всё равно','всё равно'),('совсем','мне плевать','плевать'),('совершенно','мне безразлично','безразлично')]:
   with self.subTest(adverb=adverb):
    result=guarded_model_replacement(adverb+' похуй','похуй',proposer=sample((answer,[])))
    self.assertEqual(result['replacement'],expected)
  self.assertEqual(guarded_model_replacement('похуй','похуй',proposer=sample(('мне всё равно',[])))['replacement'],'мне всё равно')
 def test_uppercase_and_terminal_punctuation_are_preserved(self):
  choice=guarded_model_replacement('ЕБНЕШЬСЯ','ЕБНЕШЬСЯ!',proposer=sample(('офигеешь',[])))
  self.assertEqual(choice['replacement'],'ОФИГЕЕШЬ!')
 def test_model_failure_leaves_blur(self):
  self.assertIsNone(guarded_model_replacement('суки','суки',proposer=lambda *a: (_ for _ in ()).throw(RuntimeError())))


class ContextualFallbackTests(unittest.TestCase):
 def test_unreadable_context_does_not_invent_a_semantic_replacement(self):
  from rewrite_pipeline import _unreadable_ocr_context
  self.assertTrue(_unreadable_ocr_context({'text':'Ебалиь.','context':'Ебалиь или был пл цливвллль','source_confidence':0.0}))
  self.assertFalse(_unreadable_ocr_context({'text':'Ёбать','context':'Ёбать ты молодец','source_confidence':0.0}))
  self.assertFalse(_unreadable_ocr_context({'text':'пиздабола','context':'рассказ бывалого пиздабола','source_confidence':0.0}))
  self.assertFalse(_unreadable_ocr_context({'text':'Ебалиь','context':'Ебалиь или был пл цливвллль','source_confidence':.8}))
 def _blocked(self,phrase,term):
  events=[]
  def unavailable(*a,**k):
   return {'status':'hold','reasons':['model_unavailable'],'error_type':'RuntimeError'}
  r=guarded_model_replacement(phrase,term,proposer=unavailable,allow_fallback=True,diagnostic=events.append)
  self.assertIsNotNone(r,phrase)
  self.assertEqual(r['basis'],'contextual_fallback')
  self.assertIn('model_attempt',[e['reason'] for e in events])
  self.assertEqual(events[-1]['reason'],'accepted')
  return r['replacement'],events
 def test_isolated_and_in_context(self):
  for phrase,term,expected in [
   ('Пизда','Пизда','Капец'),('ПИЗДЕЦ!','ПИЗДЕЦ!','КАПЕЦ!'),
   ('На этой ноте ты идешь нахуй','нахуй','прочь'),
   ('КТО НАХУЙ','НАХУЙ','ВООБЩЕ'),('мне похуй на это','похуй','плевать'),
   ('абсолютно похуй','похуй','всё равно'),('она охуела','охуела','офигела'),
   ('ох таких пиздюлей получишь','пиздюлей','люлей'),
   ('я заебался ждать','заебался','устал'),('ЕБУЧАЯ БАНАНЬЯ','ЕБУЧАЯ','ДУРАЦКАЯ'),
   ('бля опять дождь','бля','блин'),('PIZDA','PIZDA','КАПЕЦ'),
   ('Ёбать ты молодец','Ёбать','Ого'),('ЕБАТЬ ВЫ БЫСТРЫЕ','ЕБАТЬ','ОГО')
  ]:
   with self.subTest(phrase=phrase):self.assertEqual(self._blocked(phrase,term)[0],expected)
 def test_fragmentary_ocr_and_misspelled_terminal_are_supported(self):
  received=[]
  def unknown(source,target):
   received.append((source,target))
   return {'status':'hold','reasons':['model_unavailable']}
  cases=[('у Пизда ох','Пизда','Капец',('пизда','пизда')),('ноте ты идешь нахуи','нахуи_','прочь',('ноте ты идешь нахуй','нахуй'))]
  for phrase,term,expected,model_input in cases:
   events=[]
   result=guarded_model_replacement(phrase,term,proposer=unknown,allow_fallback=True,diagnostic=events.append)
   self.assertEqual(result['replacement'],expected)
   self.assertEqual(received[-1],model_input)
   self.assertEqual(result['basis'],'contextual_fallback')
 def test_motion_rejects_an_extra_finite_verb_after_filler(self):
  choice=guarded_model_replacement('ты идешь нахуй','нахуй',proposer=sample(('просто гуляй',[])),allow_fallback=True)
  self.assertEqual(choice['replacement'],'прочь')
  self.assertEqual(choice['basis'],'contextual_fallback')
 def test_diagnostics_do_not_reveal_user_text_or_model_output(self):
  events=[]
  def proposer(*a,**k):
   return {'status':'hold','reasons':['unknown_word:личная_строка'],'raw':'приватный ответ','candidates':[{'replacement':'несуществующееслово','reasons':['unknown_word:несуществующееслово']}]}
  result=guarded_model_replacement('Пизда','Пизда',proposer=proposer,allow_fallback=True,diagnostic=events.append)
  self.assertEqual(result['replacement'],'Капец')
  self.assertIn('unknown_word',events[0]['rejection_codes'])
  serialized=str(events)
  for forbidden in ('Пизда','приватный ответ','личная_строка','несуществующееслово'):
   self.assertNotIn(forbidden,serialized)
 def test_ambiguous_context_does_not_make_up_replacement(self):
  events=[]
  result=guarded_model_replacement('непонятный контекст','пизда',proposer=sample(('небо',[])),allow_fallback=True,diagnostic=events.append)
  self.assertIsNone(result)
  self.assertEqual(events[-1]['reason'],'target_missing_in_context')
 def test_joined_profane_tokens_are_individually_rewritten(self):
  result=guarded_model_replacement('бля пиздец','бля пиздец',proposer=sample(('капец',[])))
  self.assertEqual(result['replacement'],'капец капец')
  self.assertEqual(result['basis'],'contextual_group')


class AttackSemanticsTests(unittest.TestCase):
 def test_physical_threat_rejects_self_fall_and_wrong_inflection(self):
  events=[]
  result=guarded_model_replacement('Ща кок уебу','уебу',
   proposer=sample(('упаду',[]),('ударишь',[]),('врежу',[])),diagnostic=events.append)
  self.assertEqual(result['replacement'],'врежу')
  self.assertIn('attack_semantic_class_or_form',events[0]['rejection_codes'])
 def test_instrument_and_past_gender(self):
  result=guarded_model_replacement('она уебала палкой','уебала',proposer=sample(('ударил',[]),('огрела',[])))
  self.assertEqual(result['replacement'],'огрела')
  result=guarded_model_replacement('ща как пиздану метлой','пиздану',proposer=sample(('упаду',[]),('огрею',[])))
  self.assertEqual(result['replacement'],'огрею')
 def test_future_number_and_person(self):
  result=guarded_model_replacement('щас мы уебём','уебём',proposer=sample(('врежу',[]),('врежем',[])))
  self.assertEqual(result['replacement'],'врежем')
 def test_multiple_hits_keep_aggressive_action(self):
  result=guarded_model_replacement('он отпиздил его','отпиздил',proposer=sample(('толкнул',[]),('избил',[])))
  self.assertEqual(result['replacement'],'избил')
 def test_motion_and_consumption_are_not_mistaken_for_a_strike(self):
  result=guarded_model_replacement('он уебал домой','уебал',proposer=sample(('ушел',[])))
  self.assertEqual(result['replacement'],'ушел')
  result=guarded_model_replacement('я ебану кофе','ебану',proposer=sample(('выпью',[])))
  self.assertEqual(result['replacement'],'выпью')
 def test_recover_after_model_rejects_physical_action(self):
  p=sample(('упаду',[]),('сломаюсь',[]))
  for phrase,target,allowed in [
   ('Ща кок уебу','уебу',{'врежу','ударю','стукну'}),
   ('тебе уебу метлой','уебу',{'огрею','ударю','стукну'}),
   ('он отпиздил его','отпиздил',{'побил','избил','отлупил'})
  ]:
   with self.subTest(phrase=phrase):
    result=guarded_model_replacement(phrase,target,proposer=p,allow_fallback=True)
    self.assertIn(result['replacement'],allowed)
    self.assertEqual(result['basis'],'contextual_fallback')
 def test_compact_equivalent_after_dative_subject(self):
  result=guarded_model_replacement('мне похуй я в каске','похуй',proposer=sample(('всё равно',[]),('пофиг',[])))
  self.assertEqual(result['replacement'],'пофиг')


class PraiseAndMergedPhraseTests(unittest.TestCase):
 def _rejected(self,*args,**kwargs):
  return {'status':'hold','reasons':['model_unavailable']}
 def test_short_positive_predicate_preserves_person_and_role(self):
  p=sample(('красиво',[]),('крутая',[]),('плох',[]),('крут',[]))
  result=guarded_model_replacement('Я пиздат, как закат','пиздат',proposer=p)
  self.assertEqual(result['replacement'],'крут')
  for source,target,wrong,correct in [
   ('она пиздата','пиздата','крут','крута'),
   ('мы пиздаты','пиздаты','крут','круты'),
   ('это пиздато','пиздато','крут','круто'),
   ('пиздатая песня','пиздатая','крутой','крутая')
  ]:
   with self.subTest(source=source):
    self.assertEqual(guarded_model_replacement(source,target,proposer=sample((wrong,[]),(correct,[])))['replacement'],correct)
 def test_merged_and_full_phrase_keep_original_clean_words(self):
  for source,target,expected in [
   ('ЯПИЗДАТКАКЗАКАТ','ЯПИЗДАТКАКЗАКАТ','Я КРУТ, КАК ЗАКАТ'),
   ('Япиздаткакзакат','Япиздаткакзакат','Я крут, как закат'),
   ('Я пиздат, как закат','Я пиздат, как закат','Я крут, как закат'),
   ('пиздатчкак КОКОКО','пиздатчкак','крут, как')
  ]:
   with self.subTest(source=source):
    r=guarded_model_replacement(source,target,proposer=self._rejected,allow_fallback=True)
    self.assertIsNotNone(r)
    self.assertEqual(r['replacement'],expected)
 def test_general_merged_phrase_retains_directional_word(self):
  result=guarded_model_replacement('ИДИНАХУЙ','ИДИНАХУЙ',proposer=self._rejected,allow_fallback=True)
  self.assertEqual(result['replacement'],'ИДИ ПРОЧЬ')
 def test_merged_group_is_not_assumed_for_valid_compound(self):
  received=[]
  def proposer(source,target):received.append((source,target));return sample(('дурацкий',[]))(source,target)
  guarded_model_replacement('ебаный','ебаный',proposer=proposer)
  self.assertEqual(received,[('ебаный','ебаный')])


class DeclensionRecoveryTests(unittest.TestCase):
 def test_dative_indifference_with_poebat(self):
  for source,expected in [('лично мне поебать','всё равно'),('нам поебать на это','плевать')]:
   with self.subTest(source=source):
    result=guarded_model_replacement(source,'поебать',proposer=self._blocked,allow_fallback=True)
    self.assertEqual(result['replacement'],expected)
 def test_interjection_between_inanimate_object_and_destination(self):
  for source in ('пива блядь в горшок мне','воды блядь в чайник',
                 'чашку блядь на стол','денег блядь на еду'):
   with self.subTest(source=source):
    result=guarded_model_replacement(source,'блядь',proposer=self._blocked,allow_fallback=True)
    self.assertEqual(result['replacement'],'блин')
  for source in ('эта блядь в комнате','пьяная блядь на улице'):
   with self.subTest(source=source):
    result=guarded_model_replacement(source,'блядь',proposer=self._blocked,allow_fallback=True)
    self.assertEqual(result['replacement'],'гадина')
 def _blocked(self,*a,**kw):
  return {'status':'hold','reasons':['model_unavailable']}
 def test_noun_family_avoids_false_word_split_and_inflects(self):
  cases=[
   ('РАССКАЗ БЫВАЛОГО ПИЗДАБОЛА И','ПИЗДАБОЛА','БОЛТУНА'),
   ('бывалый пиздабол','пиздабол','болтун'),
   ('к бывалым пиздаболам','пиздаболам','болтунам'),
   ('с бывалым пиздоболом','пиздоболом','болтуном'),
   ('рассказ пиздаболки','пиздаболки','болтушки'),
   ('двое долбоёбов','долбоёбов','дуралеев'),
   ('двое долбаёбов','долбаёбов','дуралеев'),
   ('с таким мудаком','мудаком','болваном'),
   ('от старой суки','суки','гадины'),
   ('ненавижу гандонов','гандонов','болванов'),
   ('увидел жополиза','жополиза','подхалима'),
   ('это полная хуйня','хуйня','ерунда'),
   ('этого пиздеца','пиздеца','кошмара'),
   ('чё блядь','блядь','блин')
  ]
  for source,target,replacement in cases:
   with self.subTest(source=source):
    r=guarded_model_replacement(source,target,proposer=self._blocked,allow_fallback=True)
    self.assertIsNotNone(r)
    self.assertEqual(r['replacement'],replacement)
 def test_merged_noun_uses_unique_clean_prefix_and_preserves_it(self):
  seen=[]
  result=guarded_model_replacement('РАССКАЗ БЫВАЛОГОПИЗДАБОЛА И','БЫВАЛОГОПИЗДАБОЛА',
   proposer=lambda *a,**kw:(seen.append(a) or self._blocked()),allow_fallback=True)
  self.assertEqual(result['replacement'],'БЫВАЛОГО БОЛТУНА')
  self.assertEqual(result['basis'],'contextual_group')
  self.assertEqual(seen,[('рассказ бывалого пиздобола и','пиздобола')])
 def test_repairs_model_nominative_but_rejects_unrelated_nouns(self):
  events=[]
  result=guarded_model_replacement('РАССКАЗ БЫВАЛОГО ПИЗДАБОЛА И','ПИЗДАБОЛА',
   proposer=sample(('фермера',[]),('лжец',['agreement_mismatch'])),diagnostic=events.append)
  self.assertEqual(result['replacement'],'ЛЖЕЦА')
  self.assertIn('noun_agreement_repaired',[e['reason'] for e in events])
  self.assertIsNone(guarded_model_replacement('рассказ бывалого пиздабола','пиздабола',
    proposer=sample(('фермера',[]))))
 def test_common_roots_have_a_non_profane_candidate_without_model(self):
  from russian_profanity import profanity_spans
  words=('хуй','хуёвый','нахуй','охуеть','хуя','пизда','пиздец','распиздяй',
   'блядь','блять','бля','ебать','ёбаный','заебали','выебнулся','ебись',
   'мудак','мудила','гандон','шлюха','сука','сукин','сучка','говно','говнюк',
   'нахер','ёб','хули','пидор','залупа','ёбка','ёбки','заёбка','выёбка',
   'подъёбка','разъёб','подъёб','заёб','ёбнешься','ёбнется','ёбнемся',
   'ёбнет','ёбнули','съебнётся','отпизжу','спизжу','пизженный','заебошить',
   'уебошу','ёбошит','ебланище','хуекрылый','пиздохлюп','долбоёб','долбоебина',
   'мудоеб','херогрыз','хероплет','хреногрыз','херня','херовый','гондон',
   'педераст','пиздоблядство','залупоглазие','хуепутало','мудозвон','спермобак',
   'спермобака','СПЕРМОБАКОМ','спермоглот','спермоед','спермослив',
   'спермоприёмник','жополиз','жопорукий','сраколиз','дрочегон')
  for word in words:
   with self.subTest(word=word):
    result=guarded_model_replacement(word,word,proposer=self._blocked,allow_fallback=True)
    self.assertIsNotNone(result,word)
    self.assertFalse(profanity_spans(result['replacement']),word)
 def test_verb_lexemes_are_not_split_into_spurious_clean_words(self):
  for source,expected in [('заебали','достали'),('выебнулся','покрасовался'),
                          ('заебошить','ударить'),('спизжу','украду'),
                          ('ёбнешься','офигеешь')]:
   with self.subTest(source=source):
    r=guarded_model_replacement(source,source,proposer=self._blocked,allow_fallback=True)
    self.assertEqual(r['replacement'],expected)
    self.assertEqual(r['basis'],'contextual_fallback')
 def test_direction_recovers_from_noisy_neighbouring_ocr(self):
  for source in ('ПА ОХИЕЛИА Э ИДАТО ТЫ ИЩЕШЬ НАХУЙ','ШУМММ ТЫ ИДЕШЬ НАХУЙ'):
   result=guarded_model_replacement(source,'НАХУЙ',proposer=self._blocked,allow_fallback=True)
   self.assertEqual(result['replacement'],'ПРОЧЬ')
 def test_automatic_recovery_rejects_non_profanity(self):
  self.assertIsNone(guarded_model_replacement('рассказ бывалого строителя','строителя',
   proposer=self._blocked,allow_fallback=True))

if __name__=='__main__':unittest.main()
