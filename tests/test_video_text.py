import unittest,tempfile,subprocess,shutil
from unittest.mock import patch
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image,ImageDraw
from video_text import censor_video_text,_TemporalTextCensor

class TestVideoText(unittest.TestCase):
 @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'FFmpeg and FFprobe required')
 def test_all_frames_are_processed_and_audio_preserved(self):
  with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as d:
   d=Path(d);
   for i in range(2):Image.new('RGB',(64,64),(200,200,200)).save(d/f'{i+1:06}.png')
   source=d/'input.mp4';out=d/'output.mp4'
   flags=getattr(subprocess,'CREATE_NO_WINDOW',0)
   subprocess.run(['ffmpeg','-v','error','-y','-framerate','2','-i',str(d/'%06d.png'),'-f','lavfi','-i','sine=frequency=220:duration=1','-c:v','libx264','-c:a','aac','-shortest',str(source)],check=True,creationflags=flags)
   seen=[]
   def mock(src,dst):
    seen.append(src.name)
    with Image.open(src) as image:
     image=image.convert('RGB');ImageDraw.Draw(image).rectangle((5,5,45,20),fill='black');image.save(dst)
    return {'censored':[1]}
   result=censor_video_text(source,out,frame_censor=mock)
   self.assertEqual(len(seen),2);self.assertEqual(result['frames'],2);self.assertEqual(result['censored'],2)
   probe=subprocess.check_output(['ffprobe','-v','error','-select_streams','a','-show_entries','stream=codec_type','-of','csv=p=0',str(out)],creationflags=flags)
   self.assertIn(b'audio',probe)

 def test_temporal_reuse_preserves_new_scene_and_fresh_background(self):
  with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as d:
   d=Path(d);seen=[]
   def full(src,dst,**kwargs):
    seen.append(src.name)
    with Image.open(src) as image:
     image=image.convert('RGB')
     ImageDraw.Draw(image).rectangle((25,25,60,55),fill='red')
     image.save(dst)
    return {'censored':[{'text':'БЛЯТЬ','box':[25,25,61,56]}]}
   # A corroborated moving line uses its current geometry, not the pixels
   # from the previous anchor. A changed transcription causes full reread.
   target={'normalized':'блять','text':'БЛЯТЬ','profane':True,'box':[20,20,65,58]}
   lines=[{'text':'БЛЯТЬ','words':[target]}]
   quick=(lines,[(lines[0],target)],(('блять',),('блять',)),Counter({'блять':1}),False)
   other=([],[],(('сука',),('сука',)),Counter(),False)
   image=Image.new('RGB',(100,80),(180,180,180))
   with (patch('video_text.censor_image',side_effect=full),
         patch('video_text._read_frame_quick',side_effect=[quick,quick,other]),
         patch('line_image_pipeline._blur',side_effect=lambda im,*args: ImageDraw.Draw(im).rectangle((35,25,75,55),fill='black') or {'box':[35,25,76,56]})):
    censor=_TemporalTextCensor(d/'src.png',d/'dst.png')
    first,count=censor.process(image,0.0)
    same,_=censor.process(image,.1)
    self.assertTrue(np.array_equal(first,same))
    near=Image.new('RGB',image.size,(181,181,181))
    processed,_=censor.process(near,.2)
    self.assertTupleEqual(tuple(processed[0,0]),(181,181,181))
    moving=image.copy();ImageDraw.Draw(moving).rectangle((0,0,9,9),fill='blue')
    processed,_=censor.process(moving,.3)
    self.assertTupleEqual(tuple(processed[0,0]),(0,0,255))
    self.assertTupleEqual(tuple(processed[40,70]),(0,0,0))
    new=image.copy();ImageDraw.Draw(new).line((5,5,20,5),fill='black',width=2)
    censor.process(new,.4)
    self.assertEqual(len(seen),2)
    self.assertEqual(censor.stats,Counter({'full_ocr_frames':2,'identical_frames':1,
                                           'near_identical_frames':1,'quick_ocr_frames':1}))

 def test_tiny_high_contrast_one_frame_caption_forces_full_refresh(self):
  with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as d:
   d=Path(d);calls=[]
   def full(src,dst,**kwargs):
    calls.append(1)
    with Image.open(src) as image:image.save(dst)
    return {'censored':[]}
   clean=Image.new('RGB',(600,400),'white')
   flash=clean.copy();ImageDraw.Draw(flash).rectangle((370,40,385,47),fill='black')
   empty=([],[],((),()),Counter(),False)
   uncertain=([],[],((),()),Counter(),True)
   with (patch('video_text.censor_image',side_effect=full),
         patch('video_text._read_frame_quick',side_effect=[empty,uncertain])):
    censor=_TemporalTextCensor(d/'src.png',d/'dst.png')
    censor.process(clean,0)
    censor.process(flash,.04)
    censor.process(clean,.08)
    self.assertGreaterEqual(len(calls),2)

 def test_compression_edge_noise_does_not_hide_unrelated_new_caption(self):
  anchor=np.full((80,120,3),255,np.uint8)
  anchor[20:40,30:35]=0
  # A few changed pixels on the existing glyph edge can arise from decoding.
  near=anchor.copy();near[25:32,30]=30
  matches=[{'text':'БЛЯТЬ','box':[30,20,70,40]}]
  self.assertTrue(_TemporalTextCensor._same_pixels(near,anchor,matches))
  near[65:69,20:27]=0
  self.assertFalse(_TemporalTextCensor._same_pixels(near,anchor,matches))

 def test_near_frame_preserves_pixels_outside_actual_slanted_edit(self):
  anchor=np.full((60,60,3),255,np.uint8)
  anchor[10:20,10:40]=0
  anchor[25:30,38:42]=[0,0,255]
  edited=anchor.copy()
  edited[10:20,10:40]=180
  current=anchor.copy();current[25:30,38:42]=[1,2,254]
  matches=[{'text':'БЛЯТЬ','box':[8,7,44,33]}]
  result=_TemporalTextCensor._apply_anchor_blur(Image.fromarray(current),matches,anchor,edited)
  self.assertTrue(np.array_equal(result[25:30,38:42],current[25:30,38:42]))
  self.assertTrue(np.array_equal(result[9,15],current[9,15]))

if __name__=='__main__':unittest.main()
