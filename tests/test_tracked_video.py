import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from video_text import (_TrackedTextCensor, _CaptionTrack, _caption_overlay,
                        _caption_similarity, _video_scene_cut, censor_video_combined)


class TrackedVideoTests(unittest.TestCase):
    def test_visual_six_in_short_cyrillic_caption_triggers_rewrite(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);im=Image.new('RGB',(160,100),'white');box=(15,15,65,40)
            def rewrite(image,boxes):
                return np.array(image),{'censored':[]}
            with patch('video_text._detect_caption_boxes',return_value=[box]), \
                 patch('line_ocr.recognize_crop',return_value=('6ля.',.81)), \
                 patch.object(_TrackedTextCensor,'_rewrite_regions',side_effect=rewrite) as full:
                _TrackedTextCensor(p/'s.png',p/'d.png').process(im,0)
                full.assert_called_once()

    def test_caption_ink_tracks_moving_background_and_rejects_changed_text(self):
        font=ImageFont.truetype('arial.ttf',30)
        def frame(background, text):
            im=Image.new('RGB',(240,55),background)
            ImageDraw.Draw(im).text((8,6),text,font=font,fill='white',stroke_width=2,stroke_fill='black')
            return im
        first=frame((15,30,45),'БОЛВАН')
        second=frame((80,35,20),'БОЛВАН')
        changed=frame((80,35,20),'ДРУГОЕ')
        mask=np.zeros((55,240),dtype=bool);mask[10:40,10:80]=True
        edited=np.asarray(first).copy();edited[mask]=[180,0,0]
        track=_CaptionTrack((0,0,240,55),first,'болван',.99,edited,mask,0,1)
        with patch('video_text._caption_similarity',return_value=False):
            result=_caption_overlay(track,second)
            self.assertIsNotNone(result)
            self.assertFalse(np.array_equal(result,np.asarray(second)))
            self.assertIsNone(_caption_overlay(track,changed))

    def test_scene_cut_invalidates_between_scan_overlay(self):
        a=np.zeros((100,100,3),dtype=np.uint8)
        b=np.full_like(a,255)
        self.assertTrue(_video_scene_cut(a,b))
        self.assertFalse(_video_scene_cut(a,a))

    def test_reuses_confirmed_edit_without_copying_moving_background(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)
            first=Image.new('RGB',(160,100),'white')
            ImageDraw.Draw(first).text((20,20),'text',fill='black')
            second=first.copy()
            ImageDraw.Draw(second).rectangle((100,70,120,90),fill='blue')
            box=(15,15,65,40)
            def rewrite(image,boxes):
                pixels=np.array(image)
                pixels[20:30,20:50]=[200,0,0]
                return pixels,{'censored':[{'text':'блять','box':list(box)}]}
            with patch('video_text._detect_caption_boxes',return_value=[box]), \
                 patch('line_ocr.recognize_crop',return_value=('блять',.99)), \
                 patch.object(_TrackedTextCensor,'_rewrite_regions',side_effect=rewrite) as full:
                censor=_TrackedTextCensor(p/'s.png',p/'d.png')
                a,_=censor.process(first,0)
                b,_=censor.process(second,.04)
                self.assertEqual(full.call_count,1)
                self.assertTrue(np.array_equal(a[20:30,20:50],b[20:30,20:50]))
                self.assertEqual(tuple(b[80,110]),(0,0,255))

    def test_changed_letter_is_not_reused(self):
        a=Image.new('RGB',(192,48),'white')
        ImageDraw.Draw(a).text((20,15),'ABCDEFGHIJKLMNO',fill='black')
        b=a.copy()
        ImageDraw.Draw(b).rectangle((102,12,115,30),fill='white')
        self.assertFalse(_caption_similarity(a,b))

    def test_no_audio_stream_is_supported(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td); source=p/'source.mp4';source.write_bytes(b'input')
            def video(src,dst,**kw):
                dst.write_bytes(b'video')
                return {'frames':2,'censored':0}
            with patch('video_text.run',return_value=b'{"streams":[]}'), \
                 patch('video_text.censor_video_text',side_effect=video):
                report=censor_video_combined(source,p/'out.mp4')
            self.assertFalse(report['audio_processed'])
            self.assertEqual((p/'out.mp4').read_bytes(),b'video')

if __name__=='__main__':unittest.main()
