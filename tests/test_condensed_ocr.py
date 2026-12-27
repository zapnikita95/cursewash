import unittest
from unittest.mock import patch
from PIL import Image, ImageDraw
from line_ocr import _condensed_recheck_lines


class CondensedOCRTests(unittest.TestCase):
    def test_requires_two_agreeing_reads(self):
        image=Image.new('RGB',(512,320),'white')
        ImageDraw.Draw(image).rectangle((30,65,480,250),fill='black')
        line={'text':'ДАПОБАТЕ','box':[0,0,512,320],
              'polygon':[[0,0],[512,0],[512,320],[0,320]],'words':[{'profane':False}]}
        with patch('line_ocr.recognize_crop',side_effect=[('ДА ПОЕБАТЬ МНЕ',.96),('ДА ПОЕБАТЬ МНЕ',.95)]):
            repaired=_condensed_recheck_lines([line],image)[0]
        self.assertEqual(repaired['text'],'ДА ПОЕБАТЬ МНЕ')
        self.assertTrue(any(word['profane'] for word in repaired['words']))
        self.assertTrue(all(word['box'] and word['geometry_complete'] for word in repaired['words']))
        with patch('line_ocr.recognize_crop',side_effect=[('ДА ПОЕБАТЬ МНЕ',.96),('ДА ПОБЕЖАТЬ МНЕ',.95)]):
            self.assertIs(_condensed_recheck_lines([line],image)[0],line)


if __name__=='__main__':unittest.main()
