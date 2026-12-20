import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from line_style import LinePlane, fonts, infer_style, render_span, _warp_rgba
from line_ocr import is_available


def caption():
    if 'arial.ttf' not in fonts():
        raise unittest.SkipTest('Arial is not installed')
    source=Image.new('RGBA',(360,180))
    font=ImageFont.truetype(str(fonts()['arial.ttf'][0]),44)
    draw=ImageDraw.Draw(source)
    text='БЛЯТЬ'
    x,y=60,67
    draw.text((x,y),text,font=font,fill='white',stroke_width=2,stroke_fill='black')
    bounds=draw.textbbox((x,y),text,font=font,stroke_width=2)
    chars=[]
    for i,letter in enumerate(text):
        left=x+round(font.getlength(text[:i]))
        right=x+round(font.getlength(text[:i+1]))
        chars.append({'text':letter,'start':i,'end':i+1,'confidence':.99,
                      'box':[left,bounds[1],right,bounds[3]]})
    l,t,r,b=bounds
    line={'text':text,'box':list(bounds),'polygon':[[l,t],[r,t],[r,b],[l,b]],
          'chars':chars,'words':[{'text':text,'start':0,'end':len(text),'profane':True,
                                'confidence':.99,'box':list(bounds)}]}
    return source,line


class LineStyleTests(unittest.TestCase):
    def test_white_fill_and_thin_outline_preserved_on_transparency(self):
        source,line=caption()
        plane=LinePlane(source,line)
        style=infer_style(plane)
        self.assertIsNotNone(style)
        self.assertGreater(min(style['fill']),180)
        self.assertLessEqual(style['stroke'],5)
        result=render_span(plane,source,style,0,len(line['text']),'БЛИН')
        self.assertIsNotNone(result)
        output,evidence=result
        l,t,r,b=evidence['box']
        changes=np.any(np.asarray(source)!=np.asarray(output),axis=2)
        changes[t:b,l:r]=False
        self.assertFalse(changes.any())
        self.assertLess(np.count_nonzero(np.asarray(output)[:,:,3]),
                        (r-l)*(b-t)*.90)

    def test_neighbouring_row_protected_even_when_detector_boxes_overlap(self):
        source,line=caption()
        l,t,r,b=line['box']
        other={'text':'ЧИСТО','box':[l,t-36,r,t+6],
               'polygon':[[l,t-36],[r,t-36],[r,t+6],[l,t+6]]}
        plane=LinePlane(source,line,[line,other])
        self.assertFalse(plane.source_valid[:t-10].any())

    def test_transparent_rgb_does_not_bleed_into_letter_edges(self):
        source=np.zeros((4,4,4),dtype=np.uint8)
        source[:,:,:3]=(255,0,0)
        source[1:3,1:3]=(255,255,255,255)
        matrix=np.float32([[1,0,.5],[0,1,.5],[0,0,1]])
        result=_warp_rgba(source,matrix,(4,4),cv2.BORDER_CONSTANT)
        visible=result[:,:,3]>0
        self.assertTrue(np.all(result[:,:,:3][visible]>245))

    def test_residual_letters_are_not_a_successful_rewrite(self):
        from line_image_pipeline import _verify_line
        source,line=caption()
        line['uncertain']=True
        plane=LinePlane(source,line)
        plan={'expected':'БЛИН','edits':[{'start':0,'end':len(line['text']),
                                         'replacement':'БЛИН','targets':line['words']}]}
        with patch('line_image_pipeline.recognize_crop',return_value=('БЛИНАТЬ',.99)), \
                patch('line_image_pipeline.tesseract_ocr',return_value=[]):
            accepted,_=_verify_line(plane,source,plan)
        self.assertFalse(accepted)

    @unittest.skipUnless(is_available(),'Local OCR models not installed')
    def test_normal_rewrite_and_blur_both_process_source(self):
        from rewrite_pipeline import censor_and_rewrite
        from image_censor import censor_image
        source,_=caption()
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            p=Path(tmp)/'source.png'
            source.save(p)
            rewritten=Path(tmp)/'rewritten.png'
            blurred=Path(tmp)/'blurred.png'
            report=censor_and_rewrite(p,rewritten)
            self.assertEqual(len(report['censored']),1)
            self.assertTrue(report['rewritten'])
            self.assertEqual(report.get('rewrite_unresolved'),0)
            self.assertEqual(len(censor_image(p,blurred,line_aware=True)['censored']),1)
            self.assertTrue(rewritten.is_file() and blurred.is_file())


if __name__=='__main__':
    unittest.main()
