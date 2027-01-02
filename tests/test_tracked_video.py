import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from video_text import (_TrackedTextCensor, _CaptionTrack, _caption_overlay,
                        _caption_similarity, _video_scene_cut, censor_video_combined)


class TrackedVideoTests(unittest.TestCase):
    def test_reverse_registration_stops_at_cut_and_keeps_live_state(self):
        from video_text import _backfill_board
        from collections import Counter
        class Plane:
            H=1
            def process(self,raw):
                self.H+=1
                if raw[0,0,0]==0:return raw,[]
                edited=raw.copy()
                edited[1:6,2:7]=15
                return edited,[(2,1,7,6)]
        plane=Plane()
        pending=[]
        for color in [90,0,80,70,60]:
            raw=np.full((10,10,3),color,np.uint8)
            pending.append((Image.fromarray(raw),raw.copy(),None,None,False))
        pending[-2][1][2,3]=161
        stats=Counter()
        self.assertEqual(_backfill_board(plane,pending,stats),2)
        self.assertEqual(plane.H,1)
        self.assertEqual(stats['plane_backfilled'],2)
        self.assertEqual([p[1][2,3,0] for p in pending],[90,0,15,161,15])

    def test_new_suffix_expands_clean_box_and_forces_fresh_read(self):
        first=Image.new('RGB',(180,60),'white')
        ImageDraw.Draw(first).text((6,9),'text',fill='black')
        second=first.copy()
        ImageDraw.Draw(second).text((102,9),'suffix',fill='black')
        censor=_TrackedTextCensor(Path('in'),Path('out'))
        boxes=[[(2,4,99,27)],[(2,4,147,27)]]
        with patch('video_text._detect_caption_boxes',side_effect=boxes), \
             patch('line_ocr.recognize_crop',side_effect=[('едем',.98),('едем трахаться',.98)]), \
             patch.object(censor,'_rewrite_regions',return_value=(np.array(second),{})) as rewrite:
            censor.process(first,0)
            censor.process(second,.3)
            rewrite.assert_called_once()
            self.assertEqual(rewrite.call_args.args[1],boxes[1])

    def test_full_read_on_empty_detection_does_not_flash_original(self):
        image=Image.new('RGB',(166,94),'white')
        ImageDraw.Draw(image).text((15,20),'text',fill='black')
        report={'censored':[{'box':[11,17,49,32]}]}
        def full(current):
            pixels=np.array(current)
            pixels[17:32,11:49]=83
            return pixels,report
        censor=_TrackedTextCensor(Path('in'),Path('out'))
        with patch('video_text._detect_caption_boxes',return_value=[]), \
             patch.object(censor,'_rewrite',side_effect=full) as rewrite:
            for i,t in enumerate([0,.02,.4]):
                current=image.copy()
                current.putpixel((122,80),(200,100,i))
                out,count=censor.process(current,t)
                self.assertEqual(count,1)
                self.assertTrue((out[17:32,11:49]==83).all())
                self.assertEqual(tuple(out[80,122]),(200,100,i))
            rewrite.assert_called_once()

    @staticmethod
    def _bold_caption(background, replacement=False):
        image=Image.new('RGB',(280,56),background)
        draw=ImageDraw.Draw(image)
        # A fixed neighbouring word and two wide strokes. Some pixels
        # shared by the old and new strokes will be absent from the diff.
        target=(134,215) if replacement else (125,185)
        for x in (14,43,*target):
            draw.rectangle((x-2,8,x+20,48),fill='black')
            draw.rectangle((x,10,x+18,46),fill='white')
        return image

    def test_moving_background_preserves_clean_word_and_complete_replacement(self):
        first=self._bold_caption((24,27,34))
        second=self._bold_caption((80,75,70))
        edited=np.asarray(self._bold_caption((24,27,34),True))
        mask=np.any(edited!=np.asarray(first),axis=2)
        track=_CaptionTrack((0,0,280,56),first,'label',.98,edited,mask,0,1,'rewrite')
        # An edge match alone cannot justify copying a stale background.
        for same_edges in (True,False):
            with self.subTest(same_edges=same_edges), \
                 patch('video_text._caption_similarity',return_value=same_edges):
                out=_caption_overlay(track,second)
                self.assertIsNotNone(out)
                self.assertTrue(np.array_equal(out[~mask],np.asarray(second)[~mask]))
                self.assertTrue(np.all(out[12:45,215:234]==255))
                self.assertTrue(np.all(out[12:45,134:153]==255))
                self.assertTrue(np.all(out[14:40,213:215]==0))
                restored=out[14:40,185:204].astype(float)
                self.assertLess(np.abs(restored-[80,75,70]).mean(),6)
        self.assertIsNone(_caption_overlay(track,self._bold_caption((80,75,70),True)))

    def test_moving_background_blur_only_covers_edited_span(self):
        import cv2
        first=self._bold_caption((24,27,34))
        second=self._bold_caption((80,75,70))
        mask=np.zeros((56,280),bool)
        mask[6:50,117:210]=True
        edited=np.array(first)
        edited[mask]=[140,25,30]
        track=_CaptionTrack((0,0,280,56),first,'label',.98,edited,mask,0,1,'blur')
        with patch('video_text._caption_similarity',return_value=False):
            out=_caption_overlay(track,second)
        self.assertIsNotNone(out)
        current=np.asarray(second)
        self.assertTrue(np.array_equal(out[~mask],current[~mask]))
        blurred=cv2.GaussianBlur(current,(0,0),56*.20)
        self.assertTrue(np.array_equal(out[mask],blurred[mask]))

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
