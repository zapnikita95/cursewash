import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from PIL import Image, ImageDraw
from image_censor import censor_image, blur_detected, _correct_tesseract_word


class ImageCensorTests(unittest.TestCase):
    def test_detected_box_is_covered_and_other_transparency_retained(self):
        with tempfile.TemporaryDirectory(dir=str(Path(__file__).parent)) as tmp:
            source, out = Path(tmp) / 'source.png', Path(tmp) / 'out.png'
            sample=Image.new('RGBA',(100,50),(255,0,0,0))
            draw=ImageDraw.Draw(sample)
            for x in range(10,30):
                draw.rectangle((x,10,x,19),fill=(255,255,255,255) if x%2 else (0,0,0,255))
            sample.save(source)
            # Preview is 3x scale with 72px padding.
            result = censor_image(source, out, ocr=lambda _: [
                {'text': 'блять', 'x': 102, 'y': 102, 'width': 60, 'height': 30},
                {'text': 'привет', 'x': 200, 'y': 102, 'width': 30, 'height': 30},
            ])
            with Image.open(out) as image:
                self.assertEqual(image.getpixel((11, 15)), sample.getpixel((11, 15)))
                self.assertEqual(image.getpixel((28, 15)), sample.getpixel((28, 15)))
                self.assertNotEqual(image.getpixel((18, 15)), sample.getpixel((18, 15)))
                self.assertEqual(image.getpixel((0, 0)), (255, 0, 0, 0))
            self.assertEqual([x['text'] for x in result['censored']], ['блять'])
            self.assertEqual(result['recognized'], ['блять', 'привет'])

    def test_large_blur_suppresses_glyph_detail_at_every_scale(self):
        import numpy as np
        for scale in (1, 3, 8):
            with self.subTest(scale=scale):
                image=Image.new('RGBA',(100*scale,40*scale),(0,0,0,0))
                draw=ImageDraw.Draw(image)
                for x in range(10,90,4):
                    draw.rectangle((x*scale,8*scale,(x+1)*scale,30*scale),fill=(0,220,255,255))
                before=image.copy()
                result=blur_detected(image,{'text':'пиздец','x':10*scale,'y':8*scale,
                    'width':80*scale,'height':22*scale})
                l,t,r,b=result['box']
                source=np.asarray(before.crop((l,t,r,b)))[:,:,3].astype(float)
                blurred=np.asarray(image.crop((l,t,r,b)))[:,:,3].astype(float)
                self.assertLess(float(blurred.std()),float(source.std())*.25)
                self.assertEqual(image.crop((0,0,l,image.height)).tobytes(),
                                 before.crop((0,0,l,image.height)).tobytes())
                self.assertEqual(image.crop((r,0,image.width,image.height)).tobytes(),
                                 before.crop((r,0,image.width,image.height)).tobytes())

    def test_text_only_tesseract_does_not_run_second_glyph_process(self):
        from types import SimpleNamespace
        from image_censor import tesseract_ocr
        table=("level\tleft\ttop\twidth\theight\tconf\ttext\n"
               "5\t10\t5\t40\t20\t98\tслово\n").encode('utf-8')
        with patch('pathlib.Path.is_file',return_value=True), \
             patch('image_censor.subprocess.run',return_value=SimpleNamespace(stdout=table)) as process:
            words=tesseract_ocr(Image.new('RGB',(90,40),'white'),include_glyphs=False)
        self.assertEqual(process.call_count,1)
        self.assertEqual(words[0]['text'],'слово')
        self.assertNotIn('glyphs',words[0])

    def test_narrow_inserted_letter_correction(self):
        corrected = _correct_tesseract_word({'text':'едбаный','glyphs':[{'left':0}]})
        self.assertEqual(corrected['text'],'ебаный')
        self.assertEqual(corrected['ocr_text'],'едбаный')
        self.assertNotIn('glyphs',corrected)
        self.assertEqual(_correct_tesseract_word({'text':'едбанка'})['text'],'едбанка')
        self.assertEqual(_correct_tesseract_word({'text':'еду'})['text'],'еду')

    def test_short_word_masks_entire_middle_glyph_and_leaves_other_text(self):
        image=Image.new('RGBA',(100,40),'white');draw=ImageDraw.Draw(image)
        draw.rectangle((30,10,39,29),fill='black')
        for y in range(10,30,2):draw.line((30,y,39,y),fill='white')
        before=image.copy()
        word={'text':'хуй','x':20,'y':10,'width':30,'height':20,
              'glyphs':[{'left':20,'right':30},{'left':30,'right':40},{'left':40,'right':50}]}
        result=blur_detected(image,word)
        left,top,right,bottom=result['box']
        self.assertLessEqual(left,30);self.assertGreaterEqual(right,40)
        self.assertEqual(image.getpixel((15,15)),before.getpixel((15,15)))
        # A two-cell pixelation removes the alternating glyph strokes.
        self.assertLess(len({image.getpixel((x,y)) for x in range(30,40) for y in range(10,30)}), 8)

    def test_two_letter_word_hides_a_complete_character(self):
        image=Image.new('RGBA',(100,40),'white')
        word={'text':'еб','x':20,'y':10,'width':20,'height':20,
              'glyphs':[{'left':20,'right':30},{'left':30,'right':40}]}
        left,_,right,_=blur_detected(image,word)['box']
        self.assertLessEqual(left,30);self.assertGreaterEqual(right,40)

    def test_requested_vulgar_compound_keeps_suffix_intact(self):
        image=Image.new('RGBA',(140,40),'white');draw=ImageDraw.Draw(image)
        for x in range(10,100,2):draw.line((x,10,x,29),fill='black')
        before=image.copy()
        match=blur_detected(image,{'text':'спермобак','x':10,'y':10,'width':90,'height':20})
        self.assertLessEqual(match['box'][2],70)
        self.assertEqual(image.crop((70,8,105,32)).tobytes(),before.crop((70,8,105,32)).tobytes())
        self.assertNotEqual(image.crop((22,10,57,30)).tobytes(),before.crop((22,10,57,30)).tobytes())

    def test_implausibly_wide_glyph_uses_word_proportions(self):
        image=Image.new('RGBA',(120,40),'white')
        word={'text':'пиздец','x':10,'y':5,'width':96,'height':20,
              'glyphs':[{'left':10,'right':50}]+[{'left':26+i*16,'right':42+i*16} for i in range(5)]}
        match=blur_detected(image,word)
        self.assertEqual(match['box'],[26,3,90,27])

    def test_merged_middle_glyph_extends_blur_into_unreliable_last_box(self):
        image=Image.new('RGBA',(140,40),'white')
        original=image.copy()
        word={'text':'блять','x':10,'y':5,'width':100,'height':20,
              'glyphs':[{'left':10,'right':30},{'left':30,'right':50},
                        {'left':20,'right':90},{'left':70,'right':90},
                        {'left':90,'right':110}]}
        match=blur_detected(image,word)
        self.assertEqual(match['box'],[30,3,97,27])
        self.assertEqual(image.getpixel((105,15)),original.getpixel((105,15)))
        self.assertEqual(image.getpixel((120,15)),original.getpixel((120,15)))

    def test_edge_clipped_wide_last_glyph_is_partially_retained(self):
        image=Image.new('RGBA',(100,40),'white')
        word={'text':'блять','x':0,'y':5,'width':100,'height':20,
              'glyphs':[{'left':0,'right':10},{'left':10,'right':30},
                        {'left':30,'right':55},{'left':55,'right':85},
                        {'left':85,'right':100}]}
        match=blur_detected(image,word)
        self.assertEqual(match['box'],[10,3,90,27])

    def test_short_unrecognized_region_is_reread(self):
        with tempfile.TemporaryDirectory(dir=str(Path(__file__).parent)) as tmp:
            source, out=Path(tmp)/'source.png',Path(tmp)/'out.png'
            Image.new('RGBA',(100,50),'white').save(source)
            def tess(image,psm='11'):
                if psm=='11':return [{'text':'уу','x':10,'y':10,'width':60,'height':15}]
                return [{'text':'пиздец','x':8,'y':8,'width':96,'height':24}]
            with patch('image_censor.easy_ocr',return_value=[]),patch('image_censor.tesseract_ocr',side_effect=tess):
                result=censor_image(source,out)
            self.assertEqual([x['text'] for x in result['censored']],['пиздец'])
            self.assertTrue(out.exists())

    def test_confident_two_word_decorative_line_gets_raw_line_reread(self):
        for read, expected in [('`ёбать', ['ёбать']), ('читать', [])]:
            with self.subTest(read=read), tempfile.TemporaryDirectory(dir=str(Path(__file__).parent)) as tmp:
                source, out=Path(tmp)/'source.png',Path(tmp)/'out.png'
                Image.new('RGBA',(160,90),'white').save(source)
                line={'text':'ббать ты','x':102,'y':102,'width':300,'height':60,'confidence':.95}
                def tess(image,psm='11'):
                    if psm=='13':
                        return [{'text':read,'x':8,'y':8,'width':104,'height':38},
                                {'text':'ты','x':128,'y':8,'width':52,'height':38}]
                    return []
                with patch('image_censor.easy_ocr',return_value=[line]),patch('image_censor.tesseract_ocr',side_effect=tess),patch('image_censor._rotated_text_fallback',return_value=[]):
                    result=censor_image(source,out,collect_rewrite=True)
                self.assertEqual([x['text'] for x in result['censored']],expected)
                if expected:
                    candidate=result['rewrite_candidates'][0]
                    self.assertIn('ты',candidate['context'])
                    self.assertTrue(candidate['protected_boxes'])

    def test_accurate_model_recovers_missed_word_at_source_coordinates(self):
        with tempfile.TemporaryDirectory(dir=str(Path(__file__).parent)) as tmp:
            source,out=Path(tmp)/'source.png',Path(tmp)/'out.png'
            Image.new('RGBA',(160,90),'white').save(source)
            def tess(image,psm='11',**kwargs):
                if kwargs.get('tessdata_dir'):
                    return [{'text':'ёбать','x':40,'y':20,'width':100,'height':40,'confidence':.9}]
                return []
            with patch('image_censor.easy_ocr',return_value=[]),patch('image_censor.tesseract_ocr',side_effect=tess),patch('image_censor._accurate_tesseract_dir',return_value=Path(tmp)),patch('image_censor._rotated_text_fallback',return_value=[]):
                result=censor_image(source,out,collect_rewrite=True)
            self.assertEqual([x['text'] for x in result['censored']],['ёбать'])
            self.assertEqual(result['rewrite_candidates'][0]['word_box'],[20,10,70,30])
            self.assertEqual(result['ocr_passes']['accurate_recovered'],1)

    def test_accurate_model_skips_a_valid_obscene_lexeme(self):
        with tempfile.TemporaryDirectory(dir=str(Path(__file__).parent)) as tmp:
            source,out=Path(tmp)/'source.png',Path(tmp)/'out.png'
            Image.new('RGBA',(160,90),'white').save(source)
            def tess(image,psm='11',**kwargs):
                if kwargs.get('tessdata_dir'):raise AssertionError('unnecessary accurate pass')
                return [{'text':'ёбать','x':20,'y':10,'width':50,'height':20}] if image.size==(160,90) else []
            with patch('image_censor.easy_ocr',return_value=[]),patch('image_censor.tesseract_ocr',side_effect=tess),patch('image_censor._accurate_tesseract_dir',return_value=Path(tmp)),patch('image_censor._rotated_text_fallback',return_value=[]):
                result=censor_image(source,out,collect_rewrite=True)
            self.assertEqual(result['ocr_passes']['accurate'],'skipped')

    def test_original_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory(dir=str(Path(__file__).parent)) as tmp:
            source = Path(tmp) / 'source.png'
            Image.new('RGBA', (2, 2)).save(source)
            with self.assertRaises(ValueError):
                censor_image(source, source, ocr=lambda _: [])

    def test_animated_webp_is_rejected(self):
        with tempfile.TemporaryDirectory(dir=str(Path(__file__).parent)) as tmp:
            source = Path(tmp) / 'animated.webp'
            first = Image.new('RGBA', (2, 2), 'red')
            second = Image.new('RGBA', (2, 2), 'blue')
            first.save(source, save_all=True, append_images=[second], duration=100, loop=0, lossless=True)
            with self.assertRaises(ValueError):
                censor_image(source, Path(tmp) / 'out.png', ocr=lambda _: [])


if __name__ == '__main__':
    unittest.main()
