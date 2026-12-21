from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from sticker_moderation import (EXPLICIT, SAFE, visual_result,
                                StickerScreen, ScreenUnavailable, ExcludedSticker)


class StickerModerationTest(unittest.TestCase):
    def test_explicit_visual_margin_is_conservative(self):
        scores = dict.fromkeys((*EXPLICIT, *SAFE), 20.0)
        scores['explicit_genitals'] = 23.0
        self.assertTrue(visual_result(scores)['excluded'])
        scores['safe_person'] = 22.9
        self.assertFalse(visual_result(scores)['excluded'])

    def test_frame_identity_cache_and_later_explicit_frame(self):
        opinions = [{'excluded': False, 'margin': -2, 'reason': None},
                    {'excluded': True, 'margin': 3, 'reason': 'explicit_act'}]
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            Image.new('RGBA', (32, 32), 'red').save(p/'frame1.png')
            Image.new('RGBA', (32, 32), 'red').save(p/'same.png')
            Image.new('RGBA', (32, 32), 'blue').save(p/'new.png')
            screen = StickerScreen()
            with patch('sticker_moderation.assess_visual', side_effect=opinions) as assess:
                screen.before_frame(p/'frame1.png')
                screen.before_frame(p/'same.png')
                with self.assertRaises(ExcludedSticker) as raised:
                    screen.before_frame(p/'new.png')
                self.assertEqual(assess.call_count, 2)
                self.assertEqual(raised.exception.assessment['frames'], 3)
                self.assertEqual(raised.exception.assessment['distinct_frames'], 2)

    def test_unavailable_screen_is_not_safe(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'source.png'
            Image.new('RGBA', (16, 16), 'red').save(path)
            with patch('sticker_moderation.assess_visual', side_effect=RuntimeError('weights absent')):
                with self.assertRaises(ScreenUnavailable):
                    StickerScreen().before_frame(path)


if __name__ == '__main__':
    unittest.main()
