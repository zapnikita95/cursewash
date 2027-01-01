import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

import line_image_pipeline as pipeline


def fixture():
    source=Image.new('RGBA',(360,120))
    draw=ImageDraw.Draw(source)
    draw.rectangle((20,30,160,80),fill=(255,255,255,255))
    # A speech-tail drawing accidentally included as the character «А».
    draw.line([(211,40),(218,55),(235,65)],fill='white',width=4)
    draw.line([(218,55),(204,70)],fill='white',width=4)
    draw.ellipse((250,10,350,112),fill='yellow')
    text='УЕБОК А'
    target={'text':'УЕБОК','start':0,'end':5,'box':[20,30,160,80],
            'profane':True,'confidence':.87,'geometry_complete':True}
    tail={'text':'А','start':6,'end':7,'box':[202,38,237,73],
          'profane':False,'confidence':.60,'geometry_complete':True}
    chars=[({'text':c,'start':i,'end':i+1},(20+i*28,30,48+i*28,80))
           for i,c in enumerate(text[:5])]
    chars.append(({'text':'А','start':6,'end':7},tuple(tail['box'])))
    line={'text':text,'words':[target,tail],'box':[20,30,237,80],
          'polygon':[[20,30],[237,30],[237,80],[20,80]],
          'confidence':.77,'uncertain':True}
    rgba=np.asarray(source)
    plane=SimpleNamespace(line=line,original=rgba,valid=np.ones(rgba.shape[:2],bool),
                          char_boxes=chars,width=source.width,height=source.height,
                          warp=lambda a:a)
    edit={'start':0,'end':5,'replacement':'ДУРАК','targets':[target]}
    plan={'expected':'ДУРАК А','edits':[edit],'unresolved':[]}
    style={'font':'mock','score':.92,'mask':rgba[:,:,3]>0,'stroke':1,'texture_kind':'brush'}
    return source,plane,style,plan,tail


class UncertainArtworkPreservationTests(unittest.TestCase):
    def test_missing_space_requires_exact_caption_crop_and_untouched_neighbour(self):
        source,plane,_,plan,_=fixture()
        evidence={'plane_new_ink':[20,30,160,80],'plane_span':[20,30,160,80]}
        rendered=[(plan['edits'][0],evidence)]
        def verify(text='ДУРАКА',score=.96,crop=('ДУРАК',.96),profane=False,image=source):
            reads=[dict(text=text,confidence=score,profane=profane,engine='cyrillic')]
            with patch.object(pipeline,'recognize_crop',return_value=crop):
                return pipeline._verify_preserved_spans(plane,source,image,rendered,reads)

        self.assertTrue(verify())
        self.assertFalse(verify(text='ДУРАКИ'))
        self.assertFalse(verify(score=.84))
        self.assertFalse(verify(crop=('ДУРАК',.84)))
        self.assertFalse(verify(crop=('ДУРА',.99)))
        self.assertFalse(verify(profane=True))
        changed=source.copy()
        changed.putpixel((219,50),(255,0,0,255))
        self.assertFalse(verify(image=changed))

    def test_lowercase_proper_name_read_does_not_authorize_rewriting_clean_text(self):
        word={'text':'теде','start':9,'end':13,'confidence':.839,'profane':False}
        line={'text':'но еблет теде','words':[word],'uncertain':True}
        plan={'edits':[{'start':3,'end':8,'replacement':'лицо'}]}
        self.assertEqual(pipeline._preserve_uncertain_words(line,plan),[word])
        clean=dict(word,text='тебе')
        self.assertEqual(pipeline._preserve_uncertain_words(dict(line,words=[clean]),plan),[])
        confirmed=dict(word,normalized='тебе',contextual_correction='pronoun_visual_consensus')
        self.assertEqual(pipeline._preserve_uncertain_words(dict(line,words=[confirmed]),plan),[])

    def test_isolated_weak_trailing_glyph_is_preserved(self):
        source,plane,style,plan,tail=fixture()
        self.assertEqual(pipeline._preserve_uncertain_words(plane.line,plan,plane=plane),[tail])
        profile=pipeline.assess_line_difficulty(plane.line,[],plane,style,plan)
        self.assertEqual(profile['render_route'],'local_target_only')
        self.assertEqual(profile['evidence']['texture_kind'],'brush')
        self.assertEqual(profile['font'],'complex')
        rendered=source.copy()
        ImageDraw.Draw(rendered).rectangle((20,30,160,80),fill='red')
        evidence={'plane_new_ink':[20,30,160,80],'plane_span':[20,30,160,80],
                  'rendered_stroke':1}
        reads=[{'text':'ДУРАК А','confidence':.92,'profane':False,'engine':'cyrillic'}]
        with patch.object(pipeline,'render_span',return_value=(rendered,evidence)) as span, \
                patch.object(pipeline,'_verify_line',return_value=(True,reads)), \
                patch.object(pipeline,'recognize_crop',return_value=('ДУРАК',.92)):
            output,edits,_,hold=pipeline._render_line(plane,source,style,plan,lambda x:None)
        self.assertIsNone(hold)
        self.assertEqual(span.call_args.args[3:5],(0,5))
        self.assertEqual(edits[0][1]['render_scope'],'target_span_preserve')
        self.assertEqual(source.crop((161,0,360,120)).tobytes(),output.crop((161,0,360,120)).tobytes())

    def test_trailing_guard_requires_uncertain_alpha_and_separation(self):
        _,plane,_,plan,tail=fixture()
        tail['confidence']=.95
        self.assertEqual(pipeline._preserve_uncertain_words(plane.line,plan,plane=plane),[])
        tail['confidence']=.60
        plane.line['uncertain']=False
        self.assertEqual(pipeline._preserve_uncertain_words(plane.line,plan,plane=plane),[])
        plane.line['uncertain']=True
        tail['box']=[159,38,194,73]
        self.assertEqual(pipeline._preserve_uncertain_words(plane.line,plan,plane=plane),[])
        tail['box']=[202,38,237,73]
        plane.original=plane.original.copy()
        plane.original[:,:,3]=255
        self.assertEqual(pipeline._preserve_uncertain_words(plane.line,plan,plane=plane),[])

    def test_color_seam_preserves_short_prefix(self):
        line={'contextual_correction':'colored_seam_ocr_consensus','words':[
            {'text':'TИ','start':0,'end':2,'confidence':.44,'profane':False},
            {'text':'УЕБОК','start':3,'end':8,'confidence':.68,'profane':True}]}
        plan={'edits':[{'start':3,'end':8,'replacement':'ПРИДУРОК'}]}
        self.assertEqual(pipeline._preserve_uncertain_words(line,plan),[line['words'][0]])

    def test_related_style_cannot_override_distinct_texture(self):
        line={'box':[0,10,180,60]}
        nearby={'box':[0,65,180,115]}
        brush={'score':.70,'fill':[0,0,0],'texture_kind':'brush'}
        standard={'score':.95,'fill':[0,0,0],'texture_kind':'standard'}
        self.assertIsNone(pipeline._related_style(line,brush,[(nearby,standard)]))
        same=dict(standard,texture_kind='brush')
        self.assertIs(pipeline._related_style(line,brush,[(nearby,same)]),same)

    def test_modified_trailing_glyph_rejects_even_complete_read(self):
        source,plane,style,plan,tail=fixture()
        proposed=source.copy()
        ImageDraw.Draw(proposed).rectangle((213,49,220,62),fill='red')
        evidence={'plane_new_ink':[20,30,160,80],'plane_span':[20,30,160,80]}
        read={'text':'ДУРАК А','confidence':.95,'profane':False,'engine':'cyrillic'}
        self.assertFalse(pipeline._verify_preserved_spans(
            plane,source,proposed,[(plan['edits'][0],evidence)],[read]))


if __name__=='__main__':
    unittest.main()
