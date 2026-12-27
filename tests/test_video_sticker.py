import gzip
import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from PIL import Image, ImageDraw
from video_sticker import _run, _decode, _censor_frame, censor_video_sticker, censor_tgs_sticker

LOTTIE_SAMPLE={'v':'5.7.4','fr':60,'ip':0,'op':4,'w':512,'h':512,'nm':'example','ddd':0,'assets':[], 'layers':[{'ddd':0,'ind':1,'ty':4,'nm':'shape','sr':1,'ks':{'o':{'a':0,'k':100},'r':{'a':0,'k':0},'p':{'a':0,'k':[0,0,0]},'a':{'a':0,'k':[0,0,0]},'s':{'a':0,'k':[100,100,100]}},'ao':0,'shapes':[{'ty':'rc','p':{'a':0,'k':[256,256]},'s':{'a':0,'k':[200,100]},'r':{'a':0,'k':0},'nm':'Rect'},{'ty':'fl','c':{'a':0,'k':[1,0,0,1]},'o':{'a':0,'k':100},'r':1,'nm':'Fill'},{'ty':'tr','p':{'a':0,'k':[0,0]},'a':{'a':0,'k':[0,0]},'s':{'a':0,'k':[100,100]},'r':{'a':0,'k':0},'o':{'a':0,'k':100},'sk':{'a':0,'k':0},'sa':{'a':0,'k':0}}],'ip':0,'op':4,'st':0,'bm':0}]}

class VideoStickerTest(unittest.TestCase):
    def make_source(self, folder):
        images=folder/'input'; images.mkdir()
        for i in range(1,4):
            img=Image.new('RGBA',(512,512),(0,0,0,0))
            draw=ImageDraw.Draw(img)
            draw.rectangle((80,80,400,400), fill=(240,240,240,255))
            draw.rectangle((100+i*10,120,300,180), fill=(255,20*i,0,255))
            img.save(images/f'{i:04d}.png')
        source=folder/'source.webm'
        _run(['ffmpeg','-hide_banner','-loglevel','error','-y','-framerate','3','-i',str(images/'%04d.png'),'-an','-c:v','libvpx-vp9','-pix_fmt','yuva420p','-auto-alt-ref','0','-b:v','0','-crf','30',str(source)])
        return source

    def test_all_frames_transparency_timing_and_size(self):
        with tempfile.TemporaryDirectory(dir=str(Path(__file__).parent)) as d:
            folder=Path(d); source=self.make_source(folder); dest=folder/'result.webm'; seen=[]
            def fake_censor(src,dst):
                seen.append(src.name)
                with Image.open(src) as f:
                    frame=f.convert('RGBA')
                ImageDraw.Draw(frame).rectangle((130,130,260,170),fill=(0,0,0,255))
                frame.save(dst)
                return {'censored':[{'text':'example'}]}
            updates=[]
            report=censor_video_sticker(source,dest,frame_censor=fake_censor,progress=lambda done,total: updates.append((done,total)))
            self.assertEqual(updates,[(1,3),(2,3),(3,3)])
            self.assertEqual(report['frames'],3)
            self.assertEqual(report['censored'],3)
            self.assertEqual(report['fps'],3.0)
            self.assertAlmostEqual(report['duration'],1.0,delta=0.01)
            self.assertEqual(seen,['0001.png','0002.png','0003.png'])
            self.assertLessEqual(dest.stat().st_size,256*1024)
            frames=_decode(dest,folder/'decoded')
            self.assertEqual(len(frames),3)
            for path in frames:
                with Image.open(path) as f:
                    frame=f.convert('RGBA')
                    self.assertLess(frame.getpixel((0,0))[3],10)
                    self.assertGreater(frame.getpixel((200,150))[3],245)
                    self.assertLess(max(frame.getpixel((200,150))[:3]),30)
            before=dest.read_bytes()
            with self.assertRaises(FileExistsError): censor_video_sticker(source,dest,frame_censor=fake_censor)
            self.assertEqual(dest.read_bytes(),before)

    def test_low_fps_metadata_uses_average_rate(self):
        with tempfile.TemporaryDirectory(dir=str(Path(__file__).parent)) as d:
            folder=Path(d); frames=folder/'frames'; frames.mkdir()
            for i in (1,2): Image.new('RGBA',(512,512),(10,20,30,255)).save(frames/f'{i:04d}.png')
            source,dest=folder/'source.webm',folder/'result.webm'
            _run(['ffmpeg','-hide_banner','-loglevel','error','-y','-framerate','2','-i',str(frames/'%04d.png'),'-an','-c:v','libvpx-vp9','-pix_fmt','yuva420p','-auto-alt-ref','0','-crf','20',str(source)])
            def fake(src,dst):
                with Image.open(src) as f: f.save(dst)
                return {'censored':[]}
            report=censor_video_sticker(source,dest,frame_censor=fake)
            self.assertEqual(report['fps'],2)
            self.assertEqual(report['frames'],2)

    def test_valid_odd_dimension_variable_frame_sticker_keeps_alpha_and_pts(self):
        from video_sticker import _probe
        import shutil
        with tempfile.TemporaryDirectory(dir=str(Path(__file__).parent)) as d:
            folder=Path(d);frames=folder/'frames';frames.mkdir()
            for i in range(1,4):
                image=Image.new('RGBA',(511,512))
                ImageDraw.Draw(image).rectangle((30+i,30,330,330),fill=(255,200,30,255))
                image.save(frames/f'{i:04d}.png')
            source=folder/'source.webm';destination=folder/'result.webm'
            _run(['ffmpeg','-hide_banner','-loglevel','error','-y','-framerate','10',
                  '-i',str(frames/'%04d.png'),'-vf','settb=expr=1/1000,setpts=100*N+100*eq(N\\,2)',
                  '-fps_mode','passthrough','-enc_time_base','1:1000','-an',
                  '-c:v','libvpx-vp9','-pix_fmt','yuva420p','-auto-alt-ref','0','-b:v','0','-crf','30',str(source)])
            seen=[]
            def copied(src,dst):
                seen.append(src.name);shutil.copyfile(src,dst);return {'censored':[]}
            report=censor_video_sticker(source,destination,frame_censor=copied)
            self.assertEqual(len(seen),3)
            self.assertTrue(report['variable_frame_rate'])
            self.assertAlmostEqual(report['duration'],.4)
            before,after=_probe(source,timing=True),_probe(destination,timing=True)
            self.assertEqual(before[:2],(511,512))
            self.assertEqual(after[:2],before[:2])
            self.assertEqual(before[5],after[5])
            for path in _decode(destination,folder/'decoded'):
                with Image.open(path) as frame:
                    self.assertEqual(frame.convert('RGBA').getchannel('A').getextrema(),(0,255))

    def test_oversize_is_held_without_output(self):
        with tempfile.TemporaryDirectory(dir=str(Path(__file__).parent)) as d:
            folder=Path(d); source=self.make_source(folder); dest=folder/'result.webm'
            def copy_frame(src,dst):
                with Image.open(src) as f: f.save(dst)
                return {'censored':[]}
            with self.assertRaisesRegex(ValueError,'exceeds'):
                censor_video_sticker(source,dest,frame_censor=copy_frame,max_output_bytes=1)
            self.assertFalse(dest.exists())

    def test_transparent_crop_blurs_all_glyphs(self):
        from image_censor import blur_detected
        with tempfile.TemporaryDirectory(dir=str(Path(__file__).parent)) as d:
            src,dst=Path(d)/'in.png',Path(d)/'out.png'
            image=Image.new('RGBA',(512,512),(0,0,0,0))
            draw=ImageDraw.Draw(image)
            draw.rectangle((144,139,367,372),fill=(255,255,255,255))
            for x in (32,54,76,98,120):
                draw.rectangle((144+x,149,144+x+10,174),fill=(0,0,0,255))
            image.save(src)
            calls=[]
            def fake_censor(source, destination):
                with Image.open(source) as im: picture=im.convert('RGBA')
                picture.save(destination)
                return {'censored':[]}
            def fake_tesseract(crop):
                self.assertEqual(crop.size,(224,234))
                glyphs=[{'char':char,'left':x,'right':x+11,'top':10,'bottom':36}
                        for char,x in zip('блядь',(32,54,76,98,120))]
                return [{'text':'блядь','x':32,'y':10,'width':99,'height':26,'glyphs':glyphs}]
            def spy(output, word):
                calls.append(word)
                return blur_detected(output, word)
            with patch('video_sticker.censor_image',fake_censor), patch('video_sticker.tesseract_ocr',fake_tesseract), patch('video_sticker.blur_detected',side_effect=spy):
                report=_censor_frame(src,dst,fake_censor)
            self.assertEqual(len(report['censored']),1)
            self.assertEqual(calls[0]['x'],176)
            self.assertEqual(calls[0]['y'],149)
            self.assertEqual(calls[0]['glyphs'][0]['left'],176)
            self.assertEqual(calls[0]['glyphs'][-1]['right'],275)
            with Image.open(dst) as result:
                before=image.convert('RGBA'); after=result.convert('RGBA')
                self.assertNotEqual(before.crop((176,149,187,175)).tobytes(),after.crop((176,149,187,175)).tobytes())
                self.assertNotEqual(before.crop((264,149,275,175)).tobytes(),after.crop((264,149,275,175)).tobytes())
                self.assertNotEqual(before.crop((187,149,264,175)).tobytes(),after.crop((187,149,264,175)).tobytes())
                self.assertEqual(before.crop((280,139,367,372)).tobytes(),after.crop((280,139,367,372)).tobytes())
                self.assertEqual(after.getpixel((0,0))[3],0)

    def test_tgs_to_webm_processes_all_source_frames(self):
        sample=json.loads(json.dumps(LOTTIE_SAMPLE))
        with tempfile.TemporaryDirectory(dir=str(Path(__file__).parent)) as d:
            folder = Path(d)
            source, dest = folder/'source.tgs', folder/'result.webm'
            with gzip.open(source, 'wt', encoding='utf8') as f: json.dump(sample, f)
            seen=[]
            def fake_censor(src,dst):
                seen.append(src.name)
                with Image.open(src) as f: im=f.convert('RGBA')
                ImageDraw.Draw(im).rectangle((220,230,290,280), fill=(0,0,0,255))
                im.save(dst)
                return {'censored':[{'text':'example'}]}
            updates=[]
            report=censor_tgs_sticker(source,dest,frame_censor=fake_censor,progress=lambda done,total: updates.append((done,total)))
            self.assertEqual(updates,[(1,4),(2,4),(3,4),(4,4)])
            self.assertEqual(report['source_frames'],4)
            self.assertEqual(report['frames'],2)
            self.assertEqual(report['fps'],30)
            self.assertEqual(report['source_fps'],60)
            self.assertEqual(len(seen),4)
            self.assertEqual(report['censored'],4)
            frames=_decode(dest,folder/'decoded')
            self.assertEqual(len(frames),2)
            for path in frames:
                with Image.open(path) as f:
                    frame=f.convert('RGBA')
                    self.assertLess(frame.getpixel((0,0))[3],10)
                    self.assertLess(max(frame.getpixel((256,256))[:3]),30)
            self.assertLessEqual(dest.stat().st_size,256*1024)

    def test_tgs_30fps_keeps_all_frames(self):
        import video_sticker
        with tempfile.TemporaryDirectory(dir=str(Path(__file__).parent)) as d:
            folder = Path(d)
            sample=json.loads(json.dumps(LOTTIE_SAMPLE))
            sample['fr']=30
            sample['op']=3
            source,dest=folder/'source.tgs',folder/'result.webm'
            with gzip.open(source,'wt',encoding='utf8') as f: json.dump(sample,f)
            seen=[]
            def fake(src,dst):
                seen.append(src.name)
                with Image.open(src) as f: f.save(dst)
                return {'censored':[]}
            report=censor_tgs_sticker(source,dest,frame_censor=fake)
            self.assertEqual(report['source_frames'],3)
            self.assertEqual(report['frames'],3)
            self.assertEqual(len(seen),3)

class RewriteFrameBaselineTest(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=str(Path(__file__).parent));self.addCleanup(self.temp.cleanup)
        self.src=Path(self.temp.name)/'in.png';self.dst=Path(self.temp.name)/'out.png'
        self.image=Image.new('RGBA',(512,512),(0,0,0,0));draw=ImageDraw.Draw(self.image)
        draw.rectangle((144,139,367,372),fill=(255,255,255,255))
        for x in (32,54,76,98,120):draw.rectangle((144+x,149,144+x+10,174),fill=(0,0,0,255))
        self.image.save(self.src)
        glyphs=[{'char':char,'left':x,'right':x+11,'top':10,'bottom':36} for char,x in zip('блядь',(32,54,76,98,120))]
        self.words=[{'text':'ты','x':4,'y':10,'width':20,'height':26},{'text':'блядь','x':32,'y':10,'width':99,'height':26,'glyphs':glyphs}]
    def baseline(self,source,destination,*,collect_rewrite):
        self.assertTrue(collect_rewrite)
        with Image.open(source) as image:image.save(destination)
        return {'censored':[],'rewrite_candidates':[]}
    def test_crop_candidate_uses_full_frame_geometry_and_preserves_alpha(self):
        from video_sticker import censor_frame_baseline
        with patch('video_sticker.censor_image',side_effect=self.baseline),patch('video_sticker.tesseract_ocr',return_value=self.words):
            report=censor_frame_baseline(self.src,self.dst,collect_rewrite=True)
        self.assertEqual(len(report['censored']),1);self.assertEqual(len(report['rewrite_candidates']),1)
        c=report['rewrite_candidates'][0]
        self.assertEqual(c['word_box'],[176,149,275,175]);self.assertEqual(c['context'],'ты блядь')
        self.assertIn([148,149,168,175],c['protected_boxes'])
        self.assertEqual(c['blur_box'],report['censored'][0]['box'])
        with Image.open(self.dst) as out:self.assertEqual(out.convert('RGBA').getchannel('A').tobytes(),self.image.getchannel('A').tobytes())
    def test_crop_duplicate_is_not_blurred_or_added_twice(self):
        from video_sticker import censor_frame_baseline
        def existing(source,destination,*,collect_rewrite):
            result=self.baseline(source,destination,collect_rewrite=collect_rewrite)
            result['censored']=[{'text':'блядь','box':[195,147,250,177]}]
            result['rewrite_candidates']=[{'text':'блядь','word_box':[176,149,275,175]}]
            return result
        with patch('video_sticker.censor_image',side_effect=existing),patch('video_sticker.tesseract_ocr',return_value=self.words),patch('video_sticker.blur_detected',wraps=__import__('image_censor').blur_detected) as blur:
            report=censor_frame_baseline(self.src,self.dst,collect_rewrite=True)
        self.assertEqual(len(report['censored']),1);self.assertEqual(len(report['rewrite_candidates']),1)
        self.assertTrue(all(call.args[1]['text']!='блядь' for call in blur.call_args_list))
        with Image.open(self.dst) as out:self.assertEqual(out.convert('RGBA').tobytes(),self.image.tobytes())
    def test_crop_ocr_error_propagates_instead_of_claiming_success(self):
        from video_sticker import censor_frame_baseline
        with patch('video_sticker.censor_image',side_effect=self.baseline),patch('video_sticker.tesseract_ocr',side_effect=RuntimeError('ocr failed')):
            with self.assertRaisesRegex(RuntimeError,'ocr failed'):censor_frame_baseline(self.src,self.dst,collect_rewrite=True)

class RewriteFrameFactoryTest(unittest.TestCase):
    def test_proposal_cache_is_local_to_one_job_and_every_frame_is_processed(self):
        from video_sticker import make_rewrite_frame_censor
        seen=[];baseline_calls=[];progress=lambda:None
        def baseline(src,dst,*,collect_rewrite):
            baseline_calls.append((src,dst,collect_rewrite));return {'censored':[]}
        def rewrite(src,dst,*,censor_fn,proposal_cache,style_cache,progress,line_aware):
            self.assertIs(censor_fn,mock_baseline);self.assertIs(progress,notify)
            self.assertTrue(line_aware)
            seen.append((src,proposal_cache,dict(proposal_cache),style_cache,dict(style_cache)))
            result=censor_fn(src,dst,collect_rewrite=True)
            proposal_cache['context']={'replacement':'слово'}
            style_cache['font']={'name':'Arial'}
            return result
        notify=progress
        with tempfile.TemporaryDirectory(dir=str(Path(__file__).parent)) as temp:
            folder=Path(temp)
            for i in range(1,4):Image.new('RGBA',(16,16),(i,0,0,255)).save(folder/f'frame{i}',format='PNG')
            with patch('video_sticker.censor_frame_baseline',side_effect=baseline) as mock_baseline, patch('rewrite_pipeline.censor_and_rewrite',side_effect=rewrite):
                first=make_rewrite_frame_censor(progress=notify);second=make_rewrite_frame_censor(progress=notify)
                first(folder/'frame1',folder/'out1');first(folder/'frame2',folder/'out2');second(folder/'frame3',folder/'out3')
        self.assertEqual(len(baseline_calls),3)
        self.assertIs(seen[0][1],seen[1][1]);self.assertIsNot(seen[0][1],seen[2][1])
        self.assertEqual(seen[0][2],{});self.assertIn('context',seen[1][2]);self.assertEqual(seen[2][2],{})
        self.assertIs(seen[0][3],seen[1][3]);self.assertIsNot(seen[0][3],seen[2][3])
        self.assertEqual(seen[0][4],{});self.assertIn('font',seen[1][4]);self.assertEqual(seen[2][4],{})

    def test_exact_frame_cache_is_per_job_and_retries_failed_frames(self):
        from video_sticker import make_rewrite_frame_censor
        with tempfile.TemporaryDirectory(dir=str(Path(__file__).parent)) as temp:
            folder=Path(temp);src=folder/'frame.png';Image.new('RGBA',(16,16),'red').save(src);calls=[];fail=[False]
            def rewrite(source,destination,**kwargs):
                calls.append(1);Path(destination).write_bytes(b'processed');return {'source':str(source),'output':str(destination),'censored':[], 'rewrite_diagnostics':{'render_hold':int(fail[0])}}
            with patch('rewrite_pipeline.censor_and_rewrite',side_effect=rewrite):
                first=make_rewrite_frame_censor();second=make_rewrite_frame_censor()
                first(src,folder/'one');result=first(src,folder/'two');self.assertEqual(result['output'],str(folder/'two'))
                second(src,folder/'three');self.assertEqual(len(calls),2)
                with self.assertRaises(FileExistsError):first(src,folder/'two')
                third=make_rewrite_frame_censor();fail[0]=True;third(src,folder/'four');third(src,folder/'five')
                self.assertEqual(len(calls),4)

    def test_decoded_pixels_reuse_exact_frames_but_never_changed_content(self):
        from PIL.PngImagePlugin import PngInfo
        from video_sticker import make_rewrite_frame_censor
        with tempfile.TemporaryDirectory(dir=str(Path(__file__).parent)) as temp:
            folder=Path(temp); a=folder/'a.png'; b=folder/'b.png'; c=folder/'c.png'
            image=Image.new('RGBA',(16,16),'red'); image.save(a)
            info=PngInfo();info.add_text('description','same pixels, metadata differs');image.save(b,pnginfo=info)
            image.putpixel((1,1),(255,255,255,255));image.save(c)
            self.assertNotEqual(a.read_bytes(),b.read_bytes())
            calls=[]; events=[]
            def rewrite(source,destination,**kwargs):
                calls.append(source);Image.open(source).save(destination,format='PNG')
                return {'source':str(source),'output':str(destination),'censored':[], 'rewrite_diagnostics':{}}
            with patch('rewrite_pipeline.censor_and_rewrite',side_effect=rewrite):
                censor=make_rewrite_frame_censor(diagnostic=events.append)
                for i,path in enumerate((a,b,c)):
                    censor(path,folder/f'out{i}.png')
            self.assertEqual(calls,[a,c])
            self.assertEqual(len([e for e in events if e.get('outcome')=='cache_hit']),1)

    def test_verified_animation_style_tracks_geometry_and_text_not_ocr_case(self):
        from video_sticker import _AnimationStyleCache
        cache=_AnimationStyleCache()
        line={'text':'ПОХУЙ','box':[20,80,120,110],
              'words':[{'text':'ПОХУЙ','normalized':'похуй','profane':True}]}
        plan={'expected':'ВСЁ РАВНО'}
        first={'font':'impact.ttf','score':.64,'fill':(255,255,255),'stroke':2,
               'uppercase':True,'shear':0.,'animation_case':'upper'}
        cache.begin_frame();track,prior=cache.match(line,plan)
        self.assertIsNone(track);self.assertIsNone(prior)
        cache.remember(track,line,plan,first)
        cache.begin_frame()
        moved=dict(line,text='похуй',box=[24,78,129,111])
        track,prior=cache.match(moved,{'expected':'всё равно'})
        self.assertEqual(prior['font'],'impact.ttf')
        self.assertEqual(prior['animation_case'],'upper')
        # A second simultaneous occurrence cannot claim the same track.
        self.assertEqual(cache.match(moved,plan),(None,None))
        cache.remember(track,moved,plan,first)
        cache.begin_frame()
        self.assertEqual(cache.match(moved,{'expected':'наплевать'}),(None,None))
        other=dict(moved,text='БЛЯТЬ',words=[{'text':'БЛЯТЬ','normalized':'блять','profane':True}])
        self.assertEqual(cache.match(other,{'expected':'блин'}),(None,None))

    def test_animation_style_hysteresis_retains_old_face_after_one_failed_frame(self):
        from video_sticker import _AnimationStyleCache
        cache=_AnimationStyleCache();line={'text':'слово','box':[20,20,110,50]}
        plan={'expected':'замена'}
        first={'font':'impact.ttf','score':.73,'fill':(250,250,250),'stroke':2}
        alternate=dict(first,font='arial.ttf')
        cache.begin_frame();cache.remember(None,line,plan,first)
        cache.begin_frame();track,prior=cache.match(line,plan);cache.remember(track,line,plan,alternate)
        cache.begin_frame();track,prior=cache.match(line,plan)
        self.assertEqual(prior['font'],first['font'])
        cache.remember(track,line,plan,alternate)
        cache.begin_frame();track,prior=cache.match(line,plan)
        self.assertEqual(prior['font'],alternate['font'])

    def test_animation_case_requires_matching_independent_word_and_geometry(self):
        from video_sticker import _AnimationStyleCache
        line={'text':'похуй','words':[{'text':'похуй','normalized':'похуй','profane':True,
                                      'box':[20,20,110,50]}]}
        item={'text':'ПОХУЙ','x':22,'y':21,'width':85,'height':27,'confidence':.86}
        self.assertEqual(_AnimationStyleCache.case_reference(line,[item]),'upper')
        self.assertIsNone(_AnimationStyleCache.case_reference(line,[dict(item,x=400)]))
        self.assertIsNone(_AnimationStyleCache.case_reference(line,[dict(item,confidence=.4)]))


class OrdinaryAnimationTests(unittest.TestCase):
    def test_caption_track_prefers_representative_contour_to_extreme_first_fill(self):
        from video_sticker import _AnimationCaptionStabilizer
        with tempfile.TemporaryDirectory(dir=str(Path(__file__).parent)) as temp:
            folder=Path(temp);track=_AnimationCaptionStabilizer();outputs=[]
            box=[5,5,45,20]
            for index in range(4):
                src=folder/f'{index}.png';dst=folder/f'out{index}.png'
                frame=Image.new('RGBA',(50,25),(index,0,0,255));frame.save(src)
                ImageDraw.Draw(frame).rectangle(box,fill=(10+index,0,0,255));frame.save(dst)
                report={'censored':[{'text':'Пиздец','box':box}],
                        'rewritten':[{'text':'Пиздец','replacement':'Капец','box':box}]}
                track.remember(src,dst,report,frame.size);outputs.append(dst)
            # Frame 0 is an extreme fill, and fails the strict contour
            # comparison with frames 1 and 3. Frame 2 matches all directly.
            def same(first,second):return first==second or 2 in (first,second)
            with patch('video_sticker._caption_features',side_effect=lambda pixels:int(pixels[0,0,0])), \
                 patch('video_sticker._same_caption',side_effect=same):
                track.finalize()
            with Image.open(outputs[0]) as first:
                for path in outputs[1:]:
                    with Image.open(path) as output:
                        self.assertEqual(output.crop(box).tobytes(),first.crop(box).tobytes())
                self.assertEqual(first.getpixel((0,0)),(0,0,0,255))

    def test_caption_track_stabilizes_missed_blurred_and_different_font_frames(self):
        from PIL import ImageFont
        from video_sticker import censor_animation,make_rewrite_frame_censor
        font=ImageFont.truetype('C:/Windows/Fonts/ariali.ttf',38)
        with tempfile.TemporaryDirectory(dir=str(Path(__file__).parent)) as temp:
            folder=Path(temp);src=folder/'animated.gif';dst=folder/'censored.gif'
            box=[12,10,205,61]
            colours=('blue','green','magenta','orange','black')
            originals=[]
            for i,colour in enumerate(colours):
                frame=Image.new('RGB',(220,80),'pink')
                draw=ImageDraw.Draw(frame)
                draw.text((17,12),'Пиздец' if i<4 else 'Привет',font=font,fill=colour,stroke_width=2,stroke_fill='black')
                draw.rectangle((0,72,5+i,77),fill='red')
                originals.append(frame)
            originals[0].save(src,save_all=True,append_images=originals[1:],duration=[70,80,90,100,110],loop=0)
            reports=[]
            def rewrite(source,destination,**kwargs):
                i=int(source.stem)-1
                frame=Image.open(source).convert('RGBA')
                reading=('Тиздец','Лиздец','Тиздец','Пиздец','Привет')[i]
                report={'censored':[],'rewritten':[],'recognized':[reading]}
                if i in (1,2,3):
                    draw=ImageDraw.Draw(frame);draw.rectangle(box,fill='pink')
                    report['censored']=[{'text':reading,'normalized':'пиздец','box':box}]
                    if i!=2:
                        draw.text((17 if i==1 else 28,12),'Капец',font=font,fill='purple' if i==1 else 'red')
                        report['rewritten']=[{'text':reading,'normalized':'пиздец','replacement':'Капец','box':box,'font':'ariali.ttf'}]
                report['rewrite_unresolved']=int(i==2)
                frame.save(destination);reports.append(report);return report
            diagnostics=[]
            with patch('rewrite_pipeline.censor_and_rewrite',side_effect=rewrite):
                report=censor_animation(src,dst,frame_censor=make_rewrite_frame_censor(diagnostic=diagnostics.append))
            self.assertEqual(report['censored'],4)
            self.assertEqual(report['rewrite_unresolved'],0)
            self.assertEqual(report['frames'],5)
            self.assertEqual(len([e for e in diagnostics if e.get('outcome')=='stabilized']),3)
            with Image.open(dst) as output,Image.open(src) as decoded_source:
                reference=None
                for i in range(5):
                    output.seek(i);frame=output.convert('RGB')
                    decoded_source.seek(i);original=decoded_source.convert('RGB')
                    if i==0:reference=frame.crop(box).tobytes()
                    if i<4:
                        import numpy as np
                        ref=np.frombuffer(reference,dtype=np.uint8).astype('int16')
                        actual=np.frombuffer(frame.crop(box).tobytes(),dtype=np.uint8).astype('int16')
                        self.assertLessEqual(int(np.abs(actual-ref).max()),2)
                    else:
                        # Re-encoding the GIF palette can round isolated
                        # antialias colours; a clean title must stay visible.
                        import numpy as np
                        delta=np.abs(np.asarray(frame.crop(box)).astype('int16')-np.asarray(original.crop(box)).astype('int16'))
                        self.assertLess(float(delta.mean()),1.0)
                        self.assertLess(float(np.mean(delta.max(axis=2)>12)),.01)
                    # GIF palette quantization may round a channel by one.
                    import numpy as np
                    unchanged=np.asarray(frame.crop((0,71,10,80))).astype('int16')
                    source=np.asarray(originals[i].crop((0,71,10,80))).astype('int16')
                    self.assertLessEqual(int(np.abs(unchanged-source).max()),2)

    def test_caption_track_with_no_verified_rewrite_uses_one_blur_and_preserves_cut(self):
        from PIL import ImageFont
        from video_sticker import make_rewrite_frame_censor
        with tempfile.TemporaryDirectory(dir=str(Path(__file__).parent)) as temp:
            folder=Path(temp);font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',40)
            frames=[];outputs=[]
            for i in range(3):
                source,destination=folder/f'{i}.png',folder/f'out{i}.png'
                frame=Image.new('RGBA',(240,90),'white');draw=ImageDraw.Draw(frame)
                draw.text((10 if i!=2 else 50,12),'Мудак' if i!=2 else 'Класс',font=font,fill='black')
                draw.rectangle((0,80,3+i,85),fill='red');frame.save(source)
                frames.append(source);outputs.append(destination)
            def rewrite(source,destination,**kwargs):
                frame=Image.open(source).convert('RGBA');report={'censored':[],'rewrite_unresolved':0}
                if source==frames[1]:
                    draw=ImageDraw.Draw(frame);draw.rectangle((8,8,165,61),fill='gray')
                    report={'censored':[{'text':'Мудак','box':[8,8,166,62]}],'rewrite_unresolved':1}
                frame.save(destination);return report
            with patch('rewrite_pipeline.censor_and_rewrite',side_effect=rewrite):
                censor=make_rewrite_frame_censor();reports=[censor(src,dst) for src,dst in zip(frames,outputs)];censor.finalize()
            self.assertEqual([len(r['censored']) for r in reports],[1,1,0])
            self.assertEqual([r['rewrite_unresolved'] for r in reports],[1,1,0])
            with Image.open(outputs[0]) as first,Image.open(outputs[1]) as second:
                self.assertEqual(first.crop((8,8,166,62)).tobytes(),second.crop((8,8,166,62)).tobytes())
            self.assertEqual(Image.open(outputs[2]).tobytes(),Image.open(frames[2]).tobytes())

    def test_gif_checks_each_frame_and_preserves_playback_timing(self):
        from video_sticker import censor_animation
        with tempfile.TemporaryDirectory(dir=str(Path(__file__).parent)) as temp:
            folder=Path(temp); src=folder/'source.gif'; dst=folder/'result.gif'
            pictures=[Image.new('RGBA',(64,64),colour) for colour in ('red','green','blue')]
            pictures[0].save(src,save_all=True,append_images=pictures[1:],duration=[70,120,190],loop=0)
            seen=[]
            def process(source,destination):
                seen.append(source.name)
                with Image.open(source) as image:
                    changed=image.convert('RGBA');changed.putpixel((1,1),(255,255,255,255));changed.save(destination)
                return {'censored':[{'text':'example'}]}
            report=censor_animation(src,dst,frame_censor=process)
            self.assertEqual(len(seen),3);self.assertEqual(report['frames'],3)
            self.assertAlmostEqual(report['duration'],.38)
            with Image.open(dst) as output:
                self.assertEqual(output.info.get('loop'),0)
                total=0
                for i in range(output.n_frames):
                    output.seek(i);total+=output.info['duration']
                    self.assertEqual(output.convert('RGB').getpixel((1,1)),(255,255,255))
                self.assertEqual(total,380)
if __name__ == '__main__': unittest.main()
