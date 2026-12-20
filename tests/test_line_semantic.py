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
