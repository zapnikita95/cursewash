import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from line_image_pipeline import _recover_occluded_caption, _occluded_blur, _scale_occluded_glyph


class OcclusionRecoveryTests(unittest.TestCase):
    def test_descender_does_not_shrink_other_capital_letters(self):
        import cv2
        from line_style import fonts
        font='Oswald:700'
        if font not in fonts():
            self.skipTest('Oswald font unavailable')
        glyph=_scale_occluded_glyph(font,'БЕДЕ',67,247,343)
        self.assertIsNotNone(glyph)
        self.assertGreater(glyph.shape[0],67)
        _,_,stats,_=cv2.connectedComponentsWithStats((glyph>.43).astype(np.uint8),8)
        components=sorted((x,y,h) for x,y,w,h,area in stats[1:] if area>100)
        self.assertEqual(len(components),4)
        for i in (0,1,3):
            self.assertLessEqual(abs(components[i][2]-67),1)
            self.assertLessEqual(abs(components[i][1]-components[0][1]),1)
        self.assertGreater(components[2][2],67)

    def setUp(self):
        self.image = Image.new('RGBA', (340, 200), '#ad7e2a')
        self.left = {'text': 'ЯВПИ', 'box': [5, 5, 185, 65], 'confidence': .94,
                     'chars': [
                         {'start': i, 'box': [5 + i * 45, 5, 50 + i * 45, 65]}
                         for i in range(4)]}
        self.right = {'text': 'ДЕ', 'box': [212, 7, 330, 67], 'confidence': .92}

    def test_fragmented_caption_requires_two_compatible_readings(self):
        with patch('line_image_pipeline.recognize_crop',
                   side_effect=[('ЯВПИЗДЕ', .91), ('ЯВПИЗЛЕ', .86)]):
            recovered = _recover_occluded_caption([self.left, self.right], self.image)
        row = next(item for item in recovered if item.get('occluded_fragment'))
        self.assertEqual(row['words'][0]['text'], 'пизде')
        self.assertEqual(row['words'][0]['obscene_phrase']['replacement'], 'беде')
        self.assertFalse(row['words'][0]['geometry_complete'])
        self.assertEqual(row['box'][0], 95)

    def test_unrelated_or_disagreeing_fragments_are_not_censored(self):
        with patch('line_image_pipeline.recognize_crop',
                   side_effect=[('ЯВПИЗДЕ', .91), ('ЯВПИРАТЕ', .89)]):
            self.assertEqual(_recover_occluded_caption([self.left, self.right], self.image),
                             [self.left, self.right])
        other = dict(self.right, box=[212, 100, 330, 160])
        with patch('line_image_pipeline.recognize_crop') as reader:
            self.assertEqual(_recover_occluded_caption([self.left, other], self.image), [self.left, other])
            reader.assert_not_called()

    def test_fallback_preserves_foreground_contour_and_unaffected_pixels(self):
        draw = ImageDraw.Draw(self.image)
        draw.rectangle((105, 12, 326, 46), fill='#fff0a0')
        draw.ellipse((145, 22, 225, 133), fill='#dedede')
        draw.ellipse((168, 54, 199, 98), fill='#101010')
        before = np.asarray(self.image).copy()
        word = {'text': 'пизде', 'box': [95, 5, 330, 67]}
        result = _occluded_blur(self.image, word)
        after = np.asarray(self.image)
        self.assertTrue(result['foreground_preserved'])
        np.testing.assert_array_equal(before[36:60, 170:195], after[36:60, 170:195])
        np.testing.assert_array_equal(before[:, :95], after[:, :95])
        np.testing.assert_array_equal(before[67:], after[67:])
        self.assertFalse(np.array_equal(before[15:42, 105:140], after[15:42, 105:140]))

    def generic_pair(self,prefix,first,last,*,foreground=True):
        image=Image.new('RGBA',(420,180),'#34516a')
        text=prefix+' '+first
        x=6;chars=[]
        for i,char in enumerate(text):
            if char.isspace():
                x+=10;continue
            chars.append({'text':char,'start':i,'end':i+1,'box':[x,8,x+28,68]})
            x+=30
        left={'text':text,'box':[6,8,x,68],'confidence':.95,'chars':chars}
        right={'text':last,'box':[x+24,8,x+24+30*len(last),68],'confidence':.93}
        if foreground:
            draw=ImageDraw.Draw(image)
            draw.ellipse((x-8,20,x+35,130),fill='#dedede')
            draw.ellipse((x+4,42,x+24,76),fill='#101010')
        return image,left,right

    def test_generic_recovery_recognizes_new_terminal_words_and_keeps_context(self):
        for prefix,first,last,target in (('ЭТО','БЛ','ТЬ','БЛЯТЬ'),
                                         ('ТЫ','МУ','АК','МУДАК'),
                                         ('МНЕ','ПО','УЙ','ПОХУЙ')):
            with self.subTest(target=target):
                image,left,right=self.generic_pair(prefix,first,last)
                full=prefix+' '+target
                with patch('line_image_pipeline.recognize_crop',side_effect=[(full,.94),(full,.89)]):
                    rows=_recover_occluded_caption([left,right],image)
                self.assertEqual(len(rows),1)
                row=rows[0];self.assertTrue(row['occluded_policy'])
                self.assertEqual(row['text'],full)
                self.assertEqual(row['words'][-1]['text'],target)
                self.assertNotIn('obscene_phrase',row['words'][-1])
                self.assertFalse(row['words'][-1]['geometry_complete'])
                self.assertFalse(row['words'][0]['profane'])
                self.assertEqual(row['occluded_reference']['text'],prefix)
                self.assertLessEqual(row['words'][0]['box'][2],row['words'][-1]['box'][0])

    def test_generic_recovery_rejects_clean_disagreement_and_unbounded_target(self):
        for reads in ((('ЭТО БЛЯТЬ',.94),('ЭТО БРАТЬ',.91)),
                      (('ЭТОБЛЯТЬ',.94),('ЭТОБЛЯТЬ',.91)),
                      (('ЭТО БЛЯТЬ ДРУГ',.94),('ЭТО БЛЯТЬ ДРУГ',.91)),
                      (('ЭТО БРАТЬ',.94),('ЭТО БРАТЬ',.91))):
            image,left,right=self.generic_pair('ЭТО','БЛ','ТЬ')
            with patch('line_image_pipeline.recognize_crop',side_effect=reads):
                self.assertEqual(_recover_occluded_caption([left,right],image),[left,right])
        image,left,right=self.generic_pair('ЭТО','БЛ','ТЬ',foreground=False)
        with patch('line_image_pipeline.recognize_crop') as reader:
            self.assertEqual(_recover_occluded_caption([left,right],image),[left,right])
            reader.assert_not_called()


if __name__ == '__main__':
    unittest.main()
