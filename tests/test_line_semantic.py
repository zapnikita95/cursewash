import re
import unittest

from line_semantic import plan_edits
from russian_profanity import profanity_spans


def line(text, aliases=None):
    aliases = aliases or {}
    words = []
    for token in re.finditer(r'[А-Яа-яЁё]+', text):
        value = token.group()
        canonical = aliases.get(value, value)
        words.append({'text': value, 'start': token.start(), 'end': token.end(),
                      'normalized': canonical, 'profane': bool(profanity_spans(canonical))})
    return {'text': text, 'words': words}


class LineSemanticTests(unittest.TestCase):
    def test_face_noun_preserves_anatomical_meaning_and_grammatical_role(self):
        cases = (
            ('Но еблет тебе разгрызу', 'Но лицо тебе разгрызу'),
            ('Разобью тебе еблет', 'Разобью тебе лицо'),
            ('У него нет еблета', 'У него нет лица'),
            ('По еблету', 'По лицу'),
            ('С ебальником', 'С лицом'),
            ('По ебалу', 'По лицу'),
            ('С ебала', 'С лица'),
            ('Ты еблет', 'Ты наглец'),
        )
        for original,expected in cases:
            with self.subTest(original=original):
                result=plan_edits([line(original)],allow_model=False)[0]
                self.assertEqual(result['expected'],expected)
                self.assertFalse(result['unresolved'])

    def test_colloquial_interrogative_uses_missing_object_or_reason(self):
        for original,expected in (
                ('хуле ты мне сделаешь','что ты мне сделаешь'),
                ('хули ты мне сделаешь','что ты мне сделаешь'),
                ('хулле ты мне сделаешь','что ты мне сделаешь'),
                ('хуль тебе нужно','что тебе нужно'),
                ('хули ты сделал это','зачем ты сделал это'),
                ('хуле ты пришёл','зачем ты пришёл')):
            with self.subTest(original=original):
                result=plan_edits([line(original)],allow_model=False)[0]
                self.assertEqual(result['expected'],expected)
                self.assertFalse(result['unresolved'])

    def test_whole_question_idiom_preserves_surrounding_words_and_punctuation(self):
        for original,expected in (
                ('С хуя ли?', 'С какой стати?'),
                ('А с хуя ли я должен?', 'А с какой стати я должен?'),
                ('СХУЯЛИ ОН РЕШИЛ?', 'С КАКОЙ СТАТИ ОН РЕШИЛ?'),
                ('С хуя ль я должен?', 'С какой стати я должен?')):
            with self.subTest(original=original):
                result=plan_edits([line(original)],allow_model=False)[0]
                self.assertEqual(result['expected'],expected)
                self.assertFalse(result['unresolved'])
                self.assertEqual(len(result['edits']),1)
                self.assertEqual(result['edits'][0]['basis'],'contextual_idiom')

    def test_terminal_marker_preserves_slang_even_in_merged_ocr(self):
        for original in ('я флексер блять','я флексер блядь','яфлексерблять',
                         'я флексерблять','я стримерблять'):
            with self.subTest(original=original):
                expected='я стример блин' if 'стример' in original else 'я флексер блин'
                result=plan_edits([line(original)],allow_model=False)[0]
                self.assertEqual(result['expected'],expected)
                self.assertFalse(result['unresolved'])
        result=plan_edits([line('хуле ты мне сделаешь'),line('я флексер длять',{'длять':'блять'})],allow_model=False)
        self.assertEqual([r['expected'] for r in result],['что ты мне сделаешь','я флексер блин'])

    def test_unresolved_merged_marker_cannot_replace_unknown_clean_prefix(self):
        calls=[]
        original='я абракадабраслэнгблять'
        def runner(*args,**kwargs):
            calls.append(args)
            return {'text':'{"1":"запутаюсь"}'}
        result=plan_edits([line(original)],runner=runner)[0]
        self.assertTrue(result['unresolved'])
        self.assertEqual(result['expected'],original)
        self.assertFalse(calls)

    def test_contextual_morphology_and_idioms(self):
        for original,expected in (
                ('Я хуею','Я в шоке'),('Мы хуеем','Мы в шоке'),
                ('Ты охуеваешь','Ты обалдеваешь'),('Они ахуевают','Они обалдевают'),
                ('Он охуевший человек','Он обалдевший человек'),
                ('Долбаёбы','Дуралеи'),('К долбоёбам','К дуралеям'),
                ('В рот ебал','Да ну его'),('Я в рот это ебал','Да ну это'),
                ('Это долбоёб','Это болван'),('Это хуёвый день','Это паршивый день'),
                ('Блядь','Блин'),('Он наебывает людей','Он обманывает людей'),
                ('Я заебусь работать','Я устану работать')):
            with self.subTest(original=original):
                result=plan_edits([line(original)],allow_model=False)[0]
                self.assertFalse(result['unresolved'])
                self.assertEqual(result['expected'],expected)

    def test_greeting_case_direction_and_intensifier_rewrite(self):
        for original,expected in (
                ('Дарова уебки','Дарова, придурки'),('Привет уёбок','Привет, придурок'),
                ('К уебкам','К придуркам'),('С уебками','С придурками'),
                ('Нет уебков','Нет придурков'),('Вижу уебков','Вижу придурков'),
                ('Уебок','Придурок'),('Пошёл нахуй','Пошёл прочь'),
                ('Вот это охуенно','Вот это круто'),('Ебать как громко','Ого как громко'),
                ('Вот это блять внезапно','Вот это же внезапно'),
                ('ЕБАТЬ ТУЛЮСЮ!','ВОТ ЭТО ДА!'),('Ебать ту Люсю!','Вот это да!')):
            with self.subTest(original=original):
                result=plan_edits([line(original)],allow_model=False)[0]
                self.assertEqual(result['expected'],expected)
                self.assertFalse(result['unresolved'])
        result=plan_edits([line('нахуй отсюда'),line('Уйди')],allow_model=False)
        self.assertEqual(result[0]['expected'],'прочь отсюда')
        self.assertFalse(result[0]['unresolved'])

    def test_valid_model_negative_cache_is_bounded_and_context_specific(self):
        calls=[]
        def runner(prompt,timeout):
            calls.append(prompt)
            return {'text':'{"1":[]}'}
        cache={}
        for _ in range(4):
            result=plan_edits([line('тебя ебать')],runner=runner,proposal_cache=cache)[0]
            self.assertTrue(result['unresolved'])
        self.assertEqual(len(calls),2)
        plan_edits([line('меня ебать')],runner=runner,proposal_cache=cache)
        self.assertEqual(len(calls),3)

    def test_transport_failure_is_not_cached_as_a_valid_model_hold(self):
        calls=[]
        def runner(prompt,timeout):
            calls.append(prompt)
            raise RuntimeError('unavailable')
        cache={}
        for _ in range(3):
            self.assertTrue(plan_edits([line('тебя ебать')],runner=runner,proposal_cache=cache)[0]['unresolved'])
        self.assertEqual(len(calls),3)
        self.assertFalse(cache)

    def test_clean_neighbor_spacing_restored_when_row_is_rendered(self):
        from line_semantic import apply_line_edits
        text='какой жеты еблан'
        source={'text':text,'words':[{'text':'какой','start':0,'end':5},
            {'text':'же','start':6,'end':8},{'text':'ты','start':8,'end':10},
            {'text':'еблан','start':11,'end':16}]}
        self.assertEqual(apply_line_edits(source,[{'start':11,'end':16,'replacement':'болван'}]),'какой же ты болван')

    def test_entire_idiom_is_replaced(self):
        result = plan_edits([line('В РОТ ЕГО ЕБАТЬ')], allow_model=False)[0]
        self.assertEqual(result['expected'], 'ДА ЧТО Ж ТАКОЕ')
        self.assertEqual(result['edits'][0]['start'], 0)
        self.assertEqual(result['edits'][0]['end'], len('В РОТ ЕГО ЕБАТЬ'))

    def test_two_lines_keep_clean_words_and_grammatical_cases(self):
        originals = ['ЕСЛИ ТЫ ПОЧУВСТВУЕШЬ СЕБЯ ДОЛБОЁБОМ', 'ТО ВСПОМНИ ЕБЛАНОВ']
        result = plan_edits([line(s) for s in originals], allow_model=False)
        self.assertEqual(result[0]['expected'], 'ЕСЛИ ТЫ ПОЧУВСТВУЕШЬ СЕБЯ БОЛВАНОМ')
        self.assertEqual(len(result[1]['edits']), 1)
        self.assertTrue(result[1]['expected'].startswith('ТО ВСПОМНИ '))
        self.assertFalse(profanity_spans(result[1]['expected']))

    def test_alias_preserves_source_offsets(self):
        result = plan_edits([line('заибався :(', {'заибався': 'заебался'})], allow_model=False)[0]
        self.assertEqual(result['expected'], 'устал :(')
        self.assertEqual(result['edits'][0]['end'], len('заибався'))

    def test_model_cannot_return_another_profanity(self):
        result = plan_edits([line('тебя ебать')], runner=lambda *a, **k: {'text':'{"1":"пизда"}'})[0]
        self.assertFalse(result['edits'])
        self.assertTrue(result['unresolved'])

    def test_missing_ocr_whitespace_is_restored_at_edited_boundary(self):
        from line_semantic import apply_line_edits
        source = {'text': 'Тыебанутый?', 'words': [
            {'text': 'Ты', 'start': 0, 'end': 2},
            {'text': 'ебанутый', 'start': 2, 'end': 10}]}
        edits = [{'start': 2, 'end': 10, 'replacement': 'чокнутый'}]
        self.assertEqual(apply_line_edits(source, edits), 'Ты чокнутый?')

    def test_full_idiom_keeps_original_punctuation(self):
        original = 'Ёбаный стыд...'
        result = plan_edits([line(original)], allow_model=False)[0]
        self.assertEqual(result['expected'], 'Какой стыд...')

    def test_clean_line_is_unchanged(self):
        result = plan_edits([line('Хлеб и чёрный чай')], allow_model=False)[0]
        self.assertEqual(result['expected'], 'Хлеб и чёрный чай')
        self.assertFalse(result['edits'])

    def test_indefinite_hyphenated_pronoun_preserves_plural_agreement(self):
        result=plan_edits([line('Какие-то пидорасы')],allow_model=False)[0]
        self.assertEqual(result['expected'],'Какие-то мерзавцы')
        self.assertFalse(result['unresolved'])

    def test_prefixed_verbs_preserve_meaning_and_ending(self):
        for original,expected in [('Балкон разъебали','Балкон разбили'),
                                  ('Ну попизди мне тут','Ну рассказывай мне тут')]:
            with self.subTest(original=original):
                result=plan_edits([line(original)],allow_model=False)[0]
                self.assertEqual(result['expected'],expected)
                self.assertFalse(result['unresolved'])


if __name__ == '__main__':
    unittest.main()
