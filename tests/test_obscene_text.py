import unittest

from PIL import Image, ImageDraw

from image_censor import blur_detected
from line_semantic import plan_edits
from obscene_text import mark_obscene_lines, phrase_edits
from test_line_ocr import sample


class ObsceneTextTests(unittest.TestCase):
    def test_phrase_rewrite_uses_existing_line_plan(self):
        cases = [
            (['СКИНЬ СИСЬКИ'], ['СКИНЬ ФОТО']),
            (['Трахни меня'], ['Обними меня']),
            (['за отсос', 'любой вопрос'], ['за улыбку', 'любой вопрос']),
            (['A', '666', 'пососи'], ['A', '666', 'отстань']),
            (['трахаца будем?'], ['обниматься будем?']),
            (['ну давай потрахаться!'], ['ну давай обниматься!']),
            (['СКИНЬ МНЕ НЮДСЫ ПЛИЗ'], ['СКИНЬ МНЕ ФОТО ПЛИЗ']),
            (['покажи свою голую грудь'], ['покажи своё фото']),
        ]
        for originals, expected in cases:
            with self.subTest(originals=originals):
                lines = [sample(text) for text in originals]
                mark_obscene_lines(lines)
                result = plan_edits(lines, allow_model=False)
                self.assertEqual([row['expected'] for row in result], expected)
                self.assertTrue(all(not row['unresolved'] for row in result))
                self.assertTrue(any(edit['basis'] == 'contextual_obscene_phrase' for row in result for edit in row['edits']))

    def test_neutral_words_and_medical_contexts_are_unchanged(self):
        cases = [
            ['свинота'], ['скинь фото горшка'], ['покажи грудь на рентгенограмме'],
            ['отсос воздуха'], ['пососи леденец'], ['пососи', 'леденец'],
            ['сексология'], ['половой член человека'], ['голая правда'],
            ['трахнул молотком'], ['королева бала'],
            ['за отсос жидкости'], ['за отсос', 'жидкости из насоса'],
        ]
        for texts in cases:
            with self.subTest(texts=texts):
                lines = [sample(text) for text in texts]
                mark_obscene_lines(lines)
                self.assertFalse(any(word.get('obscene_phrase') for line in lines for word in line['words']))

    def test_phrase_boundaries_preserve_surrounding_text(self):
        original='Ну скинь мне сиськи, пожалуйста!'
        edits=phrase_edits(original)
        self.assertEqual(len(edits),1)
        self.assertEqual(original[edits[0].start:edits[0].end],'скинь мне сиськи')
        self.assertEqual(edits[0].replacement,'скинь мне фото')

    def test_explicit_blur_changes_only_the_word_region(self):
        image=Image.new('RGB',(140,70),'white')
        draw=ImageDraw.Draw(image)
        draw.rectangle((30,20,91,45),fill='black')
        draw.rectangle((100,5,120,15),fill='red')
        before=image.copy()
        report=blur_detected(image,{'text':'скинь','x':25,'y':18,'width':70,'height':31},force_full=True)
        self.assertIsNotNone(report)
        self.assertNotEqual(before.crop((25,16,95,51)).tobytes(),image.crop((25,16,95,51)).tobytes())
        self.assertEqual(before.crop((96,0,140,70)).tobytes(),image.crop((96,0,140,70)).tobytes())


if __name__ == '__main__':
    unittest.main()
