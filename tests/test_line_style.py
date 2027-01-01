import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from line_style import LinePlane, fonts, infer_style, render_span, _warp_rgba
from line_ocr import is_available


class ShadowProfileTests(unittest.TestCase):
    def test_only_gradual_fade_is_a_soft_shadow(self):
        from line_style import _soft_shadow
        ink=np.zeros((64,128),np.uint8)
        ink[12:52,45:63]=1
        distance=cv2.distanceTransform(1-ink,cv2.DIST_L2,5)
        rgba=np.full((*ink.shape,4),255,np.uint8)
        plane=SimpleNamespace(original=rgba,valid=np.ones(ink.shape,bool))
        def detect(gray):
            rgba[:,:,:3]=np.minimum(gray,255)[:,:,None]
            return _soft_shadow(plane,ink,(245,245,245),7,(90,90,90))
        self.assertTrue(detect(78+10*distance))
        self.assertFalse(detect(np.full_like(distance,90)))
        self.assertFalse(detect(np.where(distance<5,90,200)))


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
    def test_calligraphic_swatch_does_not_choose_block_or_casual_faces(self):
        from line_style import _calligraphic_face, glyph_mask
        catalog=fonts()
        if 'GreatVibes-Regular.ttf' not in catalog or 'RussoOne-Regular.ttf' not in catalog:
            self.skipTest('font assets are unavailable')
        text='Похуй...'
        choice=_calligraphic_face(glyph_mask('GreatVibes-Regular.ttf',text),text,catalog)
        self.assertIsNotNone(choice)
        self.assertEqual(choice[0],'GreatVibes-Regular.ttf')
        self.assertIsNone(_calligraphic_face(glyph_mask('RussoOne-Regular.ttf',text),text,catalog))

    def test_terminal_ink_recovery_requires_cell_and_backdrop_evidence(self):
        from line_style import _recover_terminal_ink
        core=np.zeros((60,180),np.uint8)
        direct=np.zeros_like(core,dtype=bool)
        boxes=[]
        for i in range(5):
            x=8+i*26
            boxes.append((x-2,5,x+18,55))
            direct[18:44,x:x+15]=True
            if i<4:core[18:44,x:x+15]=255
        # A nearby same-colour object is outside the actual terminal cell.
        direct[18:44,153:164]=True
        source=np.full((60,180,4),255,np.uint8)
        source[:,:,:3]=[166,137,119]
        source[:,:,:3][direct]=0
        result,count=_recover_terminal_ink(core,direct,source,boxes)
        self.assertEqual(count,1)
        self.assertTrue(result[18:44,112:127].all())
        self.assertFalse(result[18:44,153:164].any())
        textured=source.copy()
        rng=np.random.default_rng(42)
        textured[:,:,:3][~direct]=rng.integers(30,230,size=(np.count_nonzero(~direct),3),dtype=np.uint8)
        result,count=_recover_terminal_ink(core,direct,textured,boxes)
        self.assertEqual(count,0)
        self.assertTrue(np.array_equal(result,core))

    def test_crop_only_exact_read_cannot_hide_actual_extra_terminal_ink(self):
        from types import SimpleNamespace
        from line_image_pipeline import _verify_line
        original=np.full((52,145,4),255,np.uint8)
        original[15:38,118:132,:3]=0
        proposed=original.copy()
        proposed[15:38,12:101,:3]=0
        text='Трахни меня'
        plane=SimpleNamespace(line={'text':text,'words':[{'text':text,'start':0,'end':len(text)}], 'uncertain':False},
                              char_boxes=[({'text':'Т','confidence':.99},(10,8,24,44)),
                                          ({'text':'я','confidence':.99},(115,8,134,44))],
                              original=original, height=52, width=145, valid=np.ones((52,145),bool),
                              warp=lambda x:x)
        style={'fill':(0,0,0),'stroke':0}
        evidence={'plane_new_ink':[12,15,101,38],'plane_source_ink':[10,15,132,38]}
        plan={'expected':'Обними меня','edits':[{'start':0,'end':len(text),'replacement':'Обними меня'}]}
        with patch('line_image_pipeline.recognize_crop',side_effect=[('обними меняя',.95),('обними меняя',.94),('обними меня',.96)]) as recognize,\
             patch('line_image_pipeline.tesseract_ocr',return_value=[{'text':'обними меняя','confidence':.95}]):
            ok,reads=_verify_line(plane,Image.fromarray(proposed),plan,style=style,evidence=evidence)
            self.assertFalse(ok)
            self.assertEqual(recognize.call_count,2)
            self.assertEqual(reads[0]['source_terminal_residual'],'right')
        proposed[15:38,118:132,:3]=255
        with patch('line_image_pipeline.recognize_crop',side_effect=[('обними меняя',.95),('обними меняя',.94),('обними меня',.96)]),\
             patch('line_image_pipeline.tesseract_ocr',return_value=[{'text':'обними меняя','confidence':.95}]):
            ok,_=_verify_line(plane,Image.fromarray(proposed),plan,style=style,evidence=evidence)
            self.assertTrue(ok)

    def test_specialized_weight_matches_visible_strokes_after_fitting(self):
        from line_style import _ink_profile, _match_specialized_weight

        source=np.zeros((100,180),np.uint8)
        layer=source.copy()
        for x in (20,70,120):
            source[10:90,x:x+12]=255
            layer[10:90,x:x+9]=255
        before=abs(_ink_profile(source)['radius']-_ink_profile(layer)['radius'])
        improved,delta=_match_specialized_weight(layer,source)
        after=abs(_ink_profile(source)['radius']-_ink_profile(improved)['radius'])
        self.assertGreater(delta,0)
        self.assertLess(after,before)
        self.assertEqual(cv2.connectedComponents((improved>110).astype(np.uint8))[0],4)

    def test_handwritten_side_art_is_excluded_without_dropping_terminal_glyph(self):
        from types import SimpleNamespace
        from line_style import _side_art_bounds

        mask=np.zeros((100,260),np.uint8)
        boxes=[]
        for i,char in enumerate('ABCDE'):
            x=8+i*36
            boxes.append(({'text':char},(x,10,x+27,90)))
            mask[24:77,x:x+30]=255
        mask[35:57,222:230]=255
        plane=SimpleNamespace(alpha_labels=np.ones_like(mask),height=100,width=260,char_boxes=boxes)
        cleaned,bounds=_side_art_bounds(plane,mask)
        self.assertEqual(bounds,(0,218))
        self.assertTrue(np.all(cleaned[:,:190]==mask[:,:190]))
        self.assertFalse(cleaned[:,222:].any())

    def test_ink_profile_distinguishes_thick_smooth_and_thin_strokes(self):
        from line_style import _ink_profile

        thin=np.zeros((110,100),np.uint8)
        thick=thin.copy()
        thin[5:105,44:49]=255
        thick[5:105,37:57]=255
        self.assertGreater(_ink_profile(thick)['radius'],_ink_profile(thin)['radius'])

    def test_repeated_glyph_band_excludes_caption_colored_artwork(self):
        from types import SimpleNamespace
        from line_style import _repeated_glyph_band

        mask=np.zeros((120,320),np.uint8)
        text='ХУЙСНИМ'
        boxes=[]
        for i,char in enumerate(text):
            x=8+i*42
            mask[45:105,x:x+22]=255
            boxes.append(({'text':char},(x,35,x+22,105)))
        mask[0:22,160:250]=255
        # The diacritic belongs to the third letter and is detached from art.
        mask[26:39,92:114]=255
        plane=SimpleNamespace(alpha_labels=np.ones_like(mask),caption_components=set(),height=120,
                              line={'text':text},char_boxes=boxes)
        cleaned=_repeated_glyph_band(plane,mask)
        self.assertFalse(cleaned[:25].any())
        self.assertTrue(np.all(cleaned[45:105][mask[45:105]>0]==255))
        plane.caption_components={1}
        self.assertIs(_repeated_glyph_band(plane,mask),mask)

    def test_unknown_untouched_word_selects_pixel_preservation(self):
        from line_image_pipeline import _preserve_uncertain_words

        word={'text':'спририз','start':11,'end':18,'confidence':.80,'profane':False}
        line={'words':[{'text':'Нихуя','start':0,'end':5,'profane':True},word]}
        plan={'edits':[{'start':0,'end':5,'replacement':'Ничего'}]}
        with patch('line_image_pipeline._known_word',return_value=False):
            self.assertEqual(_preserve_uncertain_words(line,plan),[word])
            self.assertEqual(_preserve_uncertain_words(line,{'edits':[{'start':0,'end':18}]}),[])

    def test_parallel_slanted_weak_font_is_generation_candidate(self):
        from types import SimpleNamespace
        from line_image_pipeline import assess_line_difficulty

        line={'text':'БЛЯТЬ','words':[{'text':'БЛЯТЬ','profane':True}],'confidence':.95,
              'polygon':[[0,30],[100,10],[100,40],[0,60]]}
        neighbor={'polygon':[[0,10],[100,-10],[100,15],[0,35]]}
        plane=SimpleNamespace(height=30,original=np.full((30,100,4),255,np.uint8),
                              valid=np.ones((30,100),bool))
        style={'score':.70,'mask':np.ones((30,100),np.uint8),'stroke':2}
        plan={'edits':[{'start':0,'end':5,'replacement':'БЛИН','targets':[]}],'unresolved':[]}
        profile=assess_line_difficulty(line,[line,neighbor],plane,style,plan)
        self.assertEqual(profile['geometry'],'spatial_candidate')
        self.assertEqual(profile['generation'],'spatial_reference_candidate')
        self.assertEqual(profile['render_route'],'local_line_spatial_review')
        profile=assess_line_difficulty(line,[line],plane,style,plan)
        self.assertEqual(profile['geometry'],'rotated')
        self.assertEqual(profile['generation'],'local_glyphs')

    def test_white_fill_and_thin_outline_preserved_on_transparency(self):
        source,line=caption()
        plane=LinePlane(source,line)
        style=infer_style(plane)
        self.assertIsNotNone(style)
        self.assertGreater(min(style['fill']),180)
        self.assertGreater(style['stroke'],0)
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

    def test_full_row_uses_uniform_fit_and_keeps_outline(self):
        source, line = caption()
        plane = LinePlane(source, line)
        style = infer_style(plane)
        result = render_span(plane, source, style, 0, len(line['text']), 'ВОТ ЭТО ДА?')
        self.assertIsNotNone(result)
        output, evidence = result
        self.assertTrue(evidence['whole_row'])
        self.assertLess(evidence['fit_scale'], 1.0)
        self.assertAlmostEqual(evidence['width_ratio'],
                               evidence['fit_scale']*evidence['horizontal_scale'], delta=.03)
        self.assertGreaterEqual(evidence['fit_scale'], evidence['width_ratio'])
        self.assertGreater(evidence['rendered_stroke'], 0)
        self.assertGreater(evidence['weight_references'], 0)
        self.assertEqual(output.size, source.size)

    def test_longer_caption_expands_and_keeps_original_height(self):
        from line_style import expand_line_for_text
        source,line=caption()
        plane=LinePlane(source,line)
        style=infer_style(plane)
        phrase='ВОТ ЭТО ДА?'
        extended,profile=expand_line_for_text(plane,style,phrase)
        self.assertGreater(extended.width,plane.width)
        rendered=render_span(extended,source,profile,0,len(line['text']),phrase)
        self.assertIsNotNone(rendered)
        out,evidence=rendered
        self.assertGreaterEqual(evidence['height_fit_scale'],.9)
        self.assertGreaterEqual(evidence['height_ratio'],.82)
        self.assertLessEqual(abs(evidence['ink_center_shift_px']),5)
        self.assertEqual(out.size,source.size)
        l,t,r,b=evidence['box']
        changes=np.any(np.asarray(source)!=np.asarray(out),axis=2)
        changes[t:b,l:r]=False
        self.assertFalse(changes.any())

    def test_caption_at_upper_edge_can_expand_horizontally(self):
        from line_style import expand_line_for_text
        source,line=caption()
        l,t,r,b=line['box']
        crop_top=t+1
        source=source.crop((0,crop_top,source.width,source.height))
        def translated(box):
            return [box[0],max(0,box[1]-crop_top),box[2],max(1,box[3]-crop_top)]
        line=dict(line,box=translated(line['box']),
                  polygon=[[l,0],[r,0],[r,b-crop_top],[l,b-crop_top]],
                  chars=[dict(c,box=translated(c['box'])) for c in line['chars']],
                  words=[dict(w,box=translated(w['box'])) for w in line['words']])
        plane=LinePlane(source,line)
        style=infer_style(plane)
        phrase='ВОТ ЭТО ДА?'
        extended,profile=expand_line_for_text(plane,style,phrase)
        result=render_span(extended,source,profile,0,len(line['text']),phrase)
        self.assertIsNotNone(result)
        _,evidence=result
        self.assertGreaterEqual(evidence['height_fit_scale'],.9)
        self.assertGreaterEqual(evidence['height_ratio'],.82)

    def test_expanded_caption_stays_on_opaque_sticker_panel(self):
        from line_style import expand_line_for_text
        foreground,line=caption()
        source=Image.new('RGBA',foreground.size)
        ImageDraw.Draw(source).rectangle((35,0,290,179),fill=(160,170,180,255))
        source=Image.alpha_composite(source,foreground)
        plane=LinePlane(source,line)
        style=infer_style(plane)
        phrase='ВОТ ЭТО ДА?'
        expanded,profile=expand_line_for_text(plane,style,phrase)
        result=render_span(expanded,source,profile,0,len(line['text']),phrase)
        self.assertIsNotNone(result)
        output,evidence=result
        alpha=np.asarray(output)[:,:,3]
        original_alpha=np.asarray(source)[:,:,3]
        self.assertTrue(np.array_equal(alpha[:,:35],original_alpha[:,:35]))
        self.assertTrue(np.array_equal(alpha[:,291:],original_alpha[:,291:]))
        self.assertGreaterEqual(evidence['height_fit_scale'],.8)

    def test_expanded_caption_stays_inside_flat_opaque_card(self):
        from PIL import ImageOps
        from line_style import expand_line_for_text
        foreground,line=caption()
        dark=ImageOps.invert(foreground.convert('RGB')).convert('RGBA')
        dark.putalpha(foreground.getchannel('A'))
        source=Image.new('RGBA',foreground.size,(35,73,170,255))
        ImageDraw.Draw(source).rectangle((42,40,290,130),fill=(255,255,255,255))
        source=Image.alpha_composite(source,dark)
        plane=LinePlane(source,line)
        style=infer_style(plane)
        phrase='ВОТ ЭТО ДА?'
        expanded,profile=expand_line_for_text(plane,style,phrase)
        result=render_span(expanded,source,profile,0,len(line['text']),phrase)
        self.assertIsNotNone(result)
        output,evidence=result
        changed=np.any(np.asarray(output)!=np.asarray(source),axis=2)
        changed[40:131,42:291]=False
        self.assertFalse(changed.any())
        self.assertGreaterEqual(evidence['height_fit_scale'],.85)

    def test_outline_rounding_preserves_contrast_without_overweighting_small_rows(self):
        from line_style import _scaled_outline_width
        self.assertEqual(_scaled_outline_width(3,.817),3)
        self.assertEqual(_scaled_outline_width(2,.749),2)
        self.assertEqual(_scaled_outline_width(5,.676),3)
        self.assertEqual(_scaled_outline_width(0,.8),0)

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

    def test_exact_low_confidence_read_requires_independent_confusable_glyph(self):
        from line_image_pipeline import _verify_line
        source,line=caption()
        line['uncertain']=False
        plan={'expected':'НУ ВЫ И ДУРАЛЕИ','edits':[{'start':0,'end':len(line['text']),
                'replacement':'НУ ВЫ И ДУРАЛЕИ','targets':line['words']}]}
        plane=LinePlane(source,line)
        with patch('line_image_pipeline.recognize_crop',side_effect=[('НУ ВЫ И ДУРАЛЕИ',.55),('НУ ВЫ И ДУРАЛЕЙ',.90)]), \
                patch('line_image_pipeline.tesseract_ocr',return_value=[]):
            accepted,_=_verify_line(plane,source,plan)
        self.assertTrue(accepted)
        with patch('line_image_pipeline.recognize_crop',side_effect=[('НУ ВЫ И ДУРАЛЕЙ',.55),('НУ ВЫ И ДУРАЛЕЙ',.90)]), \
                patch('line_image_pipeline.tesseract_ocr',return_value=[]):
            accepted,_=_verify_line(plane,source,plan)
        self.assertFalse(accepted)

    def test_verified_style_reuse_respects_current_color(self):
        source,line=caption()
        original=infer_style(LinePlane(source,line))
        previous={key:original[key] for key in ('font','score','fill','stroke')}
        reused=infer_style(LinePlane(source,line),reuse=previous)
        self.assertIsNotNone(reused)
        self.assertEqual(reused['font'],original['font'])
        previous['fill']=(10,200,40)
        self.assertIsNone(infer_style(LinePlane(source,line),reuse=previous))

    def test_entire_affected_row_is_rendered_in_one_call(self):
        from types import SimpleNamespace
        from line_image_pipeline import _render_line

        text = 'КТО НАХУЙ?!'
        source = Image.new('RGBA', (160, 80))
        target = {'text': 'НАХУЙ', 'start': 4, 'end': 9, 'profane': True}
        plane = SimpleNamespace(line={'text': text, 'box': [0, 0, 150, 40],
                                    'words': [{'text': 'КТО', 'start': 0, 'end': 3},
                                              target]})
        plan = {'expected': 'КТО ВООБЩЕ?!', 'edits': [
            {'start': 4, 'end': 9, 'replacement': 'ВООБЩЕ', 'targets': [target]}]}
        style = {'font': 'arial.ttf', 'score': .9, 'uppercase': True}
        evidence = {'box': [1, 2, 140, 38]}
        with patch('line_image_pipeline.expand_line_for_text', return_value=(plane, style)), \
                patch('line_image_pipeline.render_span', return_value=(source, evidence)) as render, \
                patch('line_image_pipeline._verify_line', return_value=(True, [])) as verify:
            _, rendered, _, reason = _render_line(plane, source, style, plan, lambda *_: None)
        render.assert_called_once_with(plane, source, style, 0, len(text), 'КТО ВООБЩЕ?!')
        self.assertEqual(verify.call_args.args[2]['expected'], 'КТО ВООБЩЕ?!')
        self.assertIsNone(reason)
        self.assertEqual(rendered[0][1]['render_scope'], 'line')
        self.assertEqual(rendered[0][1]['rendered_text'], 'КТО ВООБЩЕ?!')
        self.assertEqual(rendered[0][0]['targets'], [target])

    def test_failed_full_row_does_not_commit_a_word_only_rewrite(self):
        from types import SimpleNamespace
        from line_image_pipeline import _render_line

        text = 'ТЫ ЕБАНУТЫЙ?'
        source = Image.new('RGBA', (160, 80))
        plane = SimpleNamespace(line={'text': text, 'box': [0, 0, 150, 40], 'words': []})
        plan = {'expected': 'ТЫ ЧОКНУТЫЙ?', 'edits': [
            {'start': 3, 'end': len(text)-1, 'replacement': 'ЧОКНУТЫЙ', 'targets': []}]}
        style = {'font': 'arial.ttf', 'score': .9}
        legacy = dict(style, proportional_fallback=True)
        with patch('line_image_pipeline.expand_line_for_text', return_value=(plane, style)), \
                patch('line_image_pipeline.proportional_fallback_style', return_value=legacy), \
                patch('line_image_pipeline.render_span', return_value=None) as render:
            result, rendered, _, reason = _render_line(plane, source, style, plan, lambda *_: None)
        self.assertEqual(render.call_count,2)
        self.assertEqual(render.call_args_list[0].args, (plane, source, style, 0, len(text), 'ТЫ ЧОКНУТЫЙ?'))
        self.assertEqual(render.call_args_list[1].args, (plane, source, legacy, 0, len(text), 'ТЫ ЧОКНУТЫЙ?'))
        self.assertIs(result, source)
        self.assertEqual(rendered, [])
        self.assertEqual(reason, 'render_hold')

    def test_proportional_fallback_retries_complete_expected_row(self):
        from types import SimpleNamespace
        from line_image_pipeline import _render_line
        source=Image.new('RGBA',(160,80))
        text='ТЫ ЕБАНУТЫЙ?'
        plane=SimpleNamespace(line={'text':text,'box':[0,0,150,40],'words':[]})
        plan={'expected':'ТЫ ЧОКНУТЫЙ?','edits':[
            {'start':3,'end':len(text)-1,'replacement':'ЧОКНУТЫЙ','targets':[]}]}
        style={'font':'arial.ttf','score':.9}
        legacy=dict(style,proportional_fallback=True)
        evidence={'box':[0,0,150,40]}
        with patch('line_image_pipeline.expand_line_for_text',return_value=(plane,style)), \
                patch('line_image_pipeline.proportional_fallback_style',return_value=legacy), \
                patch('line_image_pipeline.render_span',return_value=(source,evidence)) as render, \
                patch('line_image_pipeline._verify_line',side_effect=[(False,[]),(True,[])]):
            _,rendered,_,reason=_render_line(plane,source,style,plan,lambda *_:None)
        self.assertIsNone(reason)
        self.assertEqual(render.call_count,2)
        self.assertEqual(render.call_args.args,(plane,source,legacy,0,len(text),'ТЫ ЧОКНУТЫЙ?'))
        self.assertEqual(rendered[0][1]['render_scope'],'line')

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
