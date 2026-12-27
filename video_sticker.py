"""Censor every frame of a Telegram VP9 video sticker.

OCR is probabilistic. TGS is rendered and returned as a WebM video sticker.
"""
from __future__ import annotations
from fractions import Fraction
from pathlib import Path
import json
import gzip
import sys
import shutil
import subprocess
import tempfile
from PIL import Image
from image_censor import (censor_image, tesseract_ocr, blur_detected,
                          _nearby_rewrite_context, _rewrite_line_height,
                          _rewrite_protected_boxes, _rewrite_style_neighbors, _rewrite_punctuation_hint)

MAX_BYTES = 256 * 1024
FLAGS = getattr(subprocess, 'CREATE_NO_WINDOW', 0)

def _run(args):
    result = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            creationflags=FLAGS, timeout=180)
    if result.returncode:
        raise RuntimeError('FFmpeg/FFprobe failed: ' + result.stderr.decode('utf-8', 'replace')[-1000:])
    return result.stdout

def _probe(source, *, timing=False):
    raw = _run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                '-show_entries', 'stream=codec_name,width,height,r_frame_rate,avg_frame_rate:format=duration',
                '-of', 'json', str(source)])
    info = json.loads(raw)
    if len(info.get('streams', [])) != 1:
        raise ValueError('Video sticker must contain a video stream.')
    stream = info['streams'][0]
    try:
        width, height = int(stream['width']), int(stream['height'])
    except (KeyError,ValueError,TypeError) as exc:
        raise ValueError('Cannot read sticker dimensions.') from exc
    fps=None
    for key in ('avg_frame_rate','r_frame_rate'):
        try:
            candidate=Fraction(stream.get(key,'0/0'))
            if candidate>0:
                fps=candidate
                break
        except (ValueError,ZeroDivisionError,TypeError):pass
    try:duration=float(info.get('format',{}).get('duration'))
    except (TypeError,ValueError):duration=None
    if stream.get('codec_name') != 'vp9':
        raise ValueError('Only VP9 WebM video stickers are supported.')
    if max(width, height) != 512 or min(width, height) > 512 or min(width, height) <= 0:
        raise ValueError('Sticker must fit 512x512 with one side exactly 512 pixels.')
    # libvpx-vp9 accepts odd chroma dimensions (e.g. 511x512) with
    # yuva420p. Telegram's constraint is one 512px side, not divisibility.
    audio = json.loads(_run(['ffprobe', '-v', 'error', '-select_streams', 'a',
                             '-show_entries', 'stream=index', '-of', 'json', str(source)]))
    if audio.get('streams'):
        raise ValueError('Video stickers with an audio stream are unsupported.')
    frameinfo = json.loads(_run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                                 '-show_entries', 'frame=best_effort_timestamp_time,pkt_duration_time,duration_time', '-of', 'json', str(source)]))
    try:
        times = [float(frame['best_effort_timestamp_time']) for frame in frameinfo['frames']]
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError('Cannot read all video frame timestamps.') from exc
    if not times or len(times) > 91:
        raise ValueError('Video sticker contains an invalid number of frames.')
    import math
    if any(not math.isfinite(t) for t in times) or any(b<=a for a,b in zip(times,times[1:])):
        raise ValueError('Video sticker timestamps must be finite and strictly increasing.')
    relative=[t-times[0] for t in times]
    if duration is None or not math.isfinite(duration):
        # A streamed WebM may omit container duration. A declared final
        # packet duration or a valid stream cadence supplies the final hold.
        last=frameinfo['frames'][-1]
        tail=None
        for key in ('duration_time','pkt_duration_time'):
            try:
                value=float(last[key])
                if math.isfinite(value) and value>0:tail=value;break
            except (KeyError,ValueError,TypeError):pass
        if tail is None and fps is not None and 0<fps<=30:
            tail=float(1/fps)
        if tail is None:raise ValueError('Cannot determine final sticker frame duration.')
        duration=relative[-1]+tail
    tail=duration-relative[-1]
    # Millisecond rounding is inherent to WebM. Reject a genuinely faster
    # sequence, but do not reject legitimate variable frame holds.
    min_step=1/30-.001
    if not (0<duration<=3.01) or tail<min_step or any(b-a<min_step for a,b in zip(relative,relative[1:])):
        raise ValueError('Video sticker must be at most 3 seconds and 30 frames per second.')
    if fps is None or fps>30:
        fps=min(Fraction(30),Fraction(len(times),1)/Fraction(str(duration)))
    step=float(1/fps)
    fixed=(all(abs(t-i*step)<=.003 for i,t in enumerate(relative))
           and abs(duration-len(times)*step)<=.005)
    result=(width,height,fps,duration,len(times))
    return (*result,relative,tail,fixed) if timing else result

def _decode(source, directory):
    directory.mkdir()
    _run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin', '-y',
          '-c:v', 'libvpx-vp9', '-i', str(source), '-map', '0:v:0', '-fps_mode', 'passthrough',
          str(directory / '%04d.png')])
    return sorted(directory.glob('*.png'))

def _censor_frame(source, destination, frame_censor):
    if frame_censor is censor_image:
        import inspect
        kwargs={'line_aware':True} if 'line_aware' in inspect.signature(frame_censor).parameters else {}
        report=frame_censor(source,destination,**kwargs)
    else:
        report=frame_censor(source,destination)
    if frame_censor is not censor_image:
        return report
    # Transparent WebM frames often have a small sticker in a large empty
    # canvas. Tesseract can misread those letters when it sees the whole frame.
    # Reuse the same image censor on the opaque-content crop as an extra pass.
    with Image.open(source) as image:
        rgba = image.convert('RGBA')
        bbox = rgba.getchannel('A').getbbox()
        if not bbox:
            return report
        left, top, right, bottom = bbox
        if (right-left)*(bottom-top) >= rgba.width*rgba.height*0.8:
            return report
        crop = rgba.crop(bbox)
    # The full image pass has already run both OCR engines. Tesseract on the
    # crop supplies an inexpensive second look at small outlined lettering.
    candidates = tesseract_ocr(crop)
    with Image.open(destination) as image:
        output = image.convert('RGBA')
    matches = []
    for item in candidates:
        # Tesseract returns locations relative to the cropped image. Both the
        # word rectangle and each glyph must be translated to the full frame.
        word = dict(item)
        word['x'] = float(item['x']) + left
        word['y'] = float(item['y']) + top
        if 'glyphs' in item:
            word['glyphs'] = [dict(glyph,
                left=glyph['left']+left, right=glyph['right']+left,
                top=glyph['top']+top, bottom=glyph['bottom']+top)
                for glyph in item['glyphs']]
        matched = blur_detected(output, word)
        if matched is not None:
            matches.append(matched)
    if matches:
        output.save(destination)
        report['censored'].extend(matches)
    return report

def censor_frame_baseline(source, destination, *, collect_rewrite=False):
    """Collect full-frame and transparent-crop OCR before any rewrite.

    This keeps the ordinary frame censor untouched. Candidate geometry and
    glyph coordinates returned from the crop are in full-frame coordinates.
    """
    if not collect_rewrite:
        return _censor_frame(source, destination, censor_image)
    report = censor_image(source, destination, collect_rewrite=True)
    with Image.open(source) as image:
        rgba = image.convert('RGBA')
    bbox = rgba.getchannel('A').getbbox()
    if not bbox:
        return report
    left, top, right, bottom = bbox
    if (right-left)*(bottom-top) >= rgba.width*rgba.height*0.8:
        return report
    words = []
    for item in tesseract_ocr(rgba.crop(bbox)):
        word = dict(item)
        word['x'] = float(item['x']) + left
        word['y'] = float(item['y']) + top
        if 'glyphs' in item:
            word['glyphs'] = [dict(glyph, left=glyph['left']+left, right=glyph['right']+left,
                                   top=glyph['top']+top, bottom=glyph['bottom']+top)
                              for glyph in item['glyphs']]
        words.append(word)
    with Image.open(destination) as image:
        output = image.convert('RGBA')
    matches = report.setdefault('censored', [])
    candidates = report.setdefault('rewrite_candidates', [])
    if not isinstance(matches, list) or not isinstance(candidates, list):
        raise ValueError('Invalid image censor report')
    def overlaps(a,b):
        area = max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
        smaller = min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1]))
        return smaller>0 and area/smaller>.4
    changed = False
    for word in words:
        x,y,w,h=(float(word[k]) for k in ('x','y','width','height'))
        if w<=0 or h<=0:continue
        word_box=[x,y,x+w,y+h]
        if any(isinstance(m,dict) and isinstance(m.get('box'),list) and len(m['box'])==4
               and overlaps(word_box,m['box']) for m in matches):
            continue
        matched = blur_detected(output, word)
        if matched is None:continue
        matches.append(matched);changed=True
        candidates.append({'text':str(word.get('text','')), 'word_box':word_box,
                           'blur_box':matched['box'],
                           'context':_nearby_rewrite_context(word,words,1,0),
                           'line_height':_rewrite_line_height(word,words,1,0),
                           'protected_boxes':_rewrite_protected_boxes(word,words,1,0),
                           'style_neighbors':_rewrite_style_neighbors(word,words,1,0),
                           'punctuation_hint':_rewrite_punctuation_hint(word,words,1,0),
                           'colour_variant':None})
    if changed:
        output.save(destination)
    return report


class _AnimationStyleCache(dict):
    """Verified typeface tracks for spatially related caption lines in one job."""
    def __init__(self):
        super().__init__()
        self.frame=0
        self.next_track=0
        self.claimed=set()

    def begin_frame(self):
        # Count distinct frames. Exact duplicate frames already have a
        # verified rendered result and do not age out an otherwise live track.
        self.frame+=1
        self.claimed.clear()

    @staticmethod
    def _identity(line,plan):
        def compact(value):
            return ''.join(char for char in str(value).casefold().replace('ё','е') if char.isalnum())
        words=line.get('words') or ()
        # A visual OCR alias of a known profanity should not create a new
        # style track; ordinary neighboring words and the semantic result
        # remain part of the identity.
        source=' '.join(str((word.get('normalized') or word.get('text','')) if word.get('profane') else word.get('text',''))
                        for word in words) if words else line.get('text','')
        return compact(source),compact(plan.get('expected',''))

    @staticmethod
    def case_reference(line,independent):
        """Corroborate uniform source case using already-run independent OCR."""
        from line_ocr import normalize_profanity
        from line_image_pipeline import _overlap
        cases=[]
        count=0
        for word in line.get('words',[]):
            source=str(word.get('text',''))
            if not any(char.isalpha() for char in source):
                continue
            box=word.get('box')
            normalized=normalize_profanity(word.get('normalized') or source) if word.get('profane') else source.casefold()
            observations=[]
            for item in independent:
                token=str(item.get('text',''))
                key=normalize_profanity(token) if word.get('profane') else token.casefold()
                if key!=normalized or item.get('confidence',0)<.72:
                    continue
                x,y,w,h=(float(item[k]) for k in ('x','y','width','height'))
                if not box or _overlap(box,[x,y,x+w,y+h])<.65:
                    continue
                letters=''.join(c for c in token if c.isalpha())
                if letters:observations.append(('upper' if letters.isupper() else 'lower' if letters.islower() else None,len(letters)))
            if not observations or any(item[0]!=observations[0][0] for item in observations):
                return None
            case,letters=observations[0]
            cases.append(case);count+=letters
        return cases[0] if count>=3 and cases and all(case==cases[0] for case in cases) else None

    def match(self,line,plan):
        import math
        from statistics import mean
        identity=self._identity(line,plan)
        if not all(identity):
            return None,None
        l,t,r,b=map(float,line['box'])
        width,height=max(1.,r-l),max(1.,b-t)
        cx,cy=mean((l,r)),mean((t,b))
        candidates=[]
        for key,entry in self.items():
            if not isinstance(key,int) or key in self.claimed or self.frame-entry['frame']>8:
                continue
            if entry['identity']!=identity:
                continue
            a,u,c,v=entry['box']
            old_w,old_h=max(1.,c-a),max(1.,v-u)
            wr,hr=width/old_w,height/old_h
            distance=math.hypot(cx-(a+c)/2,cy-(u+v)/2)/max(height,old_h)
            if not (.70<=wr<=1.43 and .70<=hr<=1.43 and distance<=2.25):
                continue
            cost=distance+abs(math.log(wr))+abs(math.log(hr))
            candidates.append((cost,key))
        candidates.sort()
        if not candidates or len(candidates)>1 and candidates[1][0]-candidates[0][0]<.16:
            return None,None
        track=candidates[0][1]
        self.claimed.add(track)
        return track,self[track]['profile']

    def remember(self,track,line,plan,style):
        # Called only after independently verified rendering. The source
        # similarity/ink guards still apply on every attempted style reuse.
        profile={key:style[key] for key in ('font','score','fill','stroke','texture_kind','uppercase','shear','animation_case')
                 if key in style}
        if not {'font','score','fill','stroke'}<=profile.keys():
            return
        entry=self.get(track)
        if entry is None:
            track=self.next_track
            self.next_track+=1
            entry={'identity':self._identity(line,plan),'profile':profile,'alternative':None}
        elif entry['profile']['font']==profile['font']:
            # Keep the original validated family and pose, not whichever
            # compression-altered local rank happens to win the next frame.
            entry['alternative']=None
        else:
            old=entry.get('alternative')
            count=old['count']+1 if old and old['profile']['font']==profile['font'] and old['frame']==self.frame-1 else 1
            entry['alternative']={'profile':profile,'count':count,'frame':self.frame}
            if count>=2:
                # Genuine source/style changes are allowed after two
                # consecutive verified alternatives; one weak frame cannot
                # overwrite a stable face for the rest of the animation.
                entry['profile']=profile
                entry['alternative']=None
        entry['box']=tuple(map(float,line['box']))
        entry['frame']=self.frame
        self[track]=entry
        self.claimed.add(track)
        while len(self)>24:
            oldest=min((key for key,entry in self.items() if isinstance(key,int)),
                       key=lambda key:self[key]['frame'],default=None)
            if oldest is None:break
            self.pop(oldest)


def _caption_box(record,size):
    box=record.get('box') if isinstance(record,dict) else None
    if not isinstance(box,(list,tuple)) or len(box)!=4:return None
    import math
    try:
        left,top,right,bottom=map(float,box)
        if not all(map(math.isfinite,(left,top,right,bottom))):return None
        left,top=max(0,math.floor(left)),max(0,math.floor(top))
        right,bottom=min(size[0],math.ceil(right)),min(size[1],math.ceil(bottom))
    except (ValueError,TypeError,OverflowError):return None
    return (left,top,right,bottom) if right-left>=8 and bottom-top>=8 else None


def _caption_overlap(a,b):
    intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return intersection/max(1,min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])))


def _caption_identity(text):
    from line_ocr import normalize_profanity
    return ''.join(char for char in normalize_profanity(str(text)).casefold() if char.isalnum())


def _caption_features(pixels):
    import cv2
    import numpy as np
    gray=cv2.cvtColor(pixels,cv2.COLOR_RGBA2GRAY)
    gray=cv2.GaussianBlur(gray,(3,3),0)
    # High contrast outlines survive changes in the fill colour of animated
    # lettering. The lower threshold checks the fine strokes as well.
    edges=[cv2.Canny(gray,threshold//2,threshold)>0 for threshold in (50,100)]
    expanded=[cv2.dilate(edge.astype(np.uint8),np.ones((5,5),np.uint8))>0 for edge in edges]
    return pixels,edges,expanded


def _same_caption_pixels(reference,candidate):
    """Strict same-position visual evidence, not a match by text alone."""
    import numpy as np
    original,edges,expanded=reference
    current,current_edges,current_expanded=candidate
    if original.shape!=current.shape:return False
    delta=np.abs(original.astype(np.int16)-current.astype(np.int16))
    colour_delta=float(np.mean(delta[:,:,:3]))
    if colour_delta>28 or float(np.mean(delta[:,:,3]>20))>.01:return False
    # A stable border excludes a caption crossing onto different artwork.
    border=max(1,min(original.shape[:2])//12)
    rim=np.concatenate((delta[:border,:,:3].ravel(),delta[-border:,:,:3].ravel(),
                        delta[:,:border,:3].ravel(),delta[:,-border:,:3].ravel()))
    if float(np.mean(rim))>13:return False
    for old,new,old_dilated,new_dilated,threshold in zip(edges,current_edges,expanded,current_expanded,(.76,.86)):
        old_count,new_count=int(old.sum()),int(new.sum())
        if min(old_count,new_count)<max(12,old.size*.012) or not .55<=new_count/old_count<=1.8:return False
        if colour_delta>19:threshold=max(threshold,.94)
        if (np.count_nonzero(old&new_dilated)/old_count<threshold
                or np.count_nonzero(new&old_dilated)/new_count<threshold):return False
    # Do not let a large unchanged portion of a phrase hide the replacement
    # of a whole word in one local part of the title.
    old,new,old_dilated,new_dilated=edges[-1],current_edges[-1],expanded[-1],current_expanded[-1]
    step=max(8,old.shape[1]//6)
    for start in range(0,old.shape[1],step):
        part=slice(start,start+step)
        before,after=old[:,part],new[:,part]
        if max(before.sum(),after.sum())<30:continue
        if (np.count_nonzero(before&new_dilated[:,part])/max(1,before.sum())<.65
                or np.count_nonzero(after&old_dilated[:,part])/max(1,after.sum())<.65):return False
    return True


def _same_bright_caption(reference,candidate):
    """Match stationary, bright glyphs even when the scene behind them moves."""
    import cv2
    import numpy as np
    from video_text import _caption_ink
    a,b=reference[0],candidate[0]
    if a.shape!=b.shape or min(int(a[:,:,3].min()),int(b[:,:,3].min()))<245:return False
    # The bright-ink extractor is intended for light lettering on a dark
    # scene. On a light card it can otherwise select the background itself.
    for pixels in (a,b):
        border=np.concatenate((pixels[0,:,:3],pixels[-1,:,:3],pixels[:,0,:3],pixels[:,-1,:3]))
        if float(np.median(cv2.cvtColor(border.reshape(-1,1,3),cv2.COLOR_RGB2GRAY)))>150:return False
    old=_caption_ink(a[:,:,:3]);new=_caption_ink(b[:,:,:3])
    if min(int(old.sum()),int(new.sum()))<30:return False
    kernel=np.ones((3,3),np.uint8)
    od=cv2.dilate(old,kernel);nd=cv2.dilate(new,kernel)
    for x,y,xd,yd in zip(*(np.array_split(z,8,axis=1) for z in (old,new,od,nd))):
        nx,ny=int(x.sum()),int(y.sum())
        if max(nx,ny)<8:continue
        if min(nx,ny)<8 or min(float((x*yd).sum())/nx,float((y*xd).sum())/ny)<.94:return False
    return True


def _same_caption(reference,candidate):
    return _same_caption_pixels(reference,candidate) or _same_bright_caption(reference,candidate)


def _carry_bright_caption(donor_source,recipient,stable):
    """Render confirmed bright lettering on the recipient's own background."""
    import cv2
    import numpy as np
    from video_text import _caption_ink
    def glyphs(pixels):
        gray=cv2.cvtColor(pixels[:,:,:3],cv2.COLOR_RGB2GRAY)
        bright=(gray>170).astype(np.uint8)
        edges=_caption_ink(pixels[:,:,:3])
        count,labels,stats,_=cv2.connectedComponentsWithStats(bright,8)
        selected=np.zeros_like(bright)
        for idx in range(1,count):
            if stats[idx,cv2.CC_STAT_AREA]>bright.size*.35:continue
            component=labels==idx
            if np.any(edges[component]):selected[component]=1
        return selected
    old=glyphs(recipient);new=glyphs(stable)
    if min(int(old.sum()),int(new.sum()))<30:return None
    erase=cv2.dilate(old,np.ones((7,7),np.uint8))
    rgb=cv2.inpaint(recipient[:,:,:3].copy(),erase,3,cv2.INPAINT_TELEA)
    overlay=cv2.dilate(new,np.ones((5,5),np.uint8))>0
    rgb[overlay]=stable[:,:,:3][overlay]
    result=recipient.copy();result[:,:,:3]=rgb
    return result


class _AnimationCaptionStabilizer:
    """Stabilize confirmed, stationary captions after all frames are read.

    A continuous visual track is required in the *original* frames. This
    lets a verified replacement cover OCR misses on either side while leaving
    new captions, motion and changing artwork to the regular per-frame OCR.
    """
    def __init__(self):
        self.frames=[]
        self.output_identities=[]
        self.finished=False

    def remember(self,source,destination,report,size,*,output_identity=None):
        self.frames.append((source,destination,report,size))
        # Exact RGBA cache hits already carry the verified output bytes and
        # need no second structural comparison in an otherwise identical run.
        self.output_identities.append(output_identity if output_identity is not None else destination)

    @staticmethod
    def _observations(report,size):
        # A whole-row renderer may report the same box for multiple words.
        # Collect them as one region so nothing is partially overwritten.
        groups={}
        for record in report.get('censored',[]):
            box=_caption_box(record,size)
            if box is None:continue
            groups.setdefault(box,[]).append(record)
        result=[]
        for box,records in groups.items():
            def identity(record):return _caption_identity(record.get('normalized') or record.get('text',''))
            identities=frozenset(identity(x) for x in records)
            if not all(identities):continue
            rewrites=[r for r in report.get('rewritten',[])
                      if _caption_box(r,size) is not None and _caption_overlap(box,_caption_box(r,size))>=.8
                      and identity(r) in identities]
            verified=all(any(identity(r)==value and r.get('replacement')
                             for r in rewrites) for value in identities)
            result.append({'box':box,'identity':identities,'records':records,
                           'rewritten':rewrites,'verified':verified})
        return result

    @staticmethod
    def _conflicting_clean_read(report,anchor):
        # A standalone, known clean word in this frame is affirmative
        # evidence of a possible caption change, not merely an OCR miss.
        boxes=report.get('recognized_boxes')
        if isinstance(boxes,list):
            readings=[r['text'] for r in boxes if isinstance(r,dict) and isinstance(r.get('text'),str)
                      and (b:=_caption_box(r,(10**7,10**7))) is not None
                      and _caption_overlap(b,anchor['box'])>=.7]
        else:
            readings=report.get('recognized') or []
        if len(readings)!=1 or not isinstance(readings[0],str):return False
        text=readings[0].strip()
        if not text.isalpha() or _caption_identity(text) in anchor['identity']:return False
        from russian_profanity import is_profanity
        if is_profanity(text):return False
        from line_ocr import _known_word
        return _known_word(text)

    @staticmethod
    def _transfer_report(report,box,donor,donor_frame,recipient_frame,size):
        import copy
        def outside(record):
            record_box=_caption_box(record,size)
            return record_box is None or _caption_overlap(record_box,box)<.8
        current=report.get('censored',[])
        rendered=report.get('rewritten',[])
        retained=[r for r in current if outside(r)]
        retained_rewrites=[r for r in rendered if outside(r)]
        records=copy.deepcopy(donor['records'])
        rewritten=copy.deepcopy(donor['rewritten']) if donor['verified'] else []
        for record in rewritten:record['temporal_source_frame']=donor_frame+1
        from rewrite_pipeline import unresolved_rewrite_count
        unresolved=unresolved_rewrite_count(report)
        old_pending=max(0,len(current)-len(retained)-len(rendered)+len(retained_rewrites))
        report['rewrite_unresolved']=max(0,unresolved-old_pending)+max(0,len(records)-len(rewritten))
        report['censored']=retained+records
        report['rewritten']=retained_rewrites+rewritten
        counters=report.setdefault('rewrite_diagnostics',{})
        if isinstance(counters,dict):
            counters['detected']=len(report['censored'])
            counters['rewritten']=len(report['rewritten'])
        report.setdefault('temporal_tracks',[]).append({'source_frame':donor_frame+1,'frame':recipient_frame+1,
                              'box':list(box),'mode':'verified_rewrite' if donor['verified'] else 'blur'})

    def finalize(self,diagnostic=None):
        if self.finished:return
        self.finished=True
        if len(self.frames)<2 or len(set(self.output_identities))==1:return
        import numpy as np
        from functools import lru_cache
        observations=[self._observations(report,size) for _,_,report,size in self.frames]
        claimed=[set() for _ in self.frames]
        committed=[[] for _ in self.frames]

        @lru_cache(maxsize=4)
        def source_pixels(index):
            with Image.open(self.frames[index][0]) as image:return np.asarray(image.convert('RGBA')).copy()

        def intersecting(index,box):
            return [(j,item) for j,item in enumerate(observations[index])
                    if _caption_overlap(box,item['box'])>=.7]

        for index,entries in enumerate(observations):
            for entry_index,anchor in enumerate(entries):
                if entry_index in claimed[index]:continue
                box=anchor['box'];left,top,right,bottom=box
                if any(_caption_overlap(box,prior)>0 for prior in committed[index]):continue
                possible={index:(entry_index,anchor)}
                for step in (-1,1):
                    candidate=index+step
                    while 0<=candidate<len(self.frames):
                        if any(_caption_overlap(box,prior)>0 for prior in committed[candidate]):break
                        hits=intersecting(candidate,box)
                        if len(hits)>1 or any(j in claimed[candidate] or item['identity']!=anchor['identity'] for j,item in hits):break
                        if not hits and self._conflicting_clean_read(self.frames[candidate][2],anchor):break
                        if self.frames[candidate][3]!=self.frames[index][3]:break
                        possible[candidate]=hits[0] if hits else None
                        candidate+=step
                if len(possible)<2:continue

                @lru_cache(maxsize=12)
                def features(i):return _caption_features(source_pixels(i)[top:bottom,left:right])

                # The first frame can have an unusually light or dark fill.
                # Choose a representative source contour from the window,
                # still requiring a direct visual match for every member.
                ordered=sorted(possible)
                probes=sorted(set([index]+[ordered[round(k*(len(ordered)-1)/6)] for k in range(7)]))
                seed=features(index)
                references=[i for i in probes if possible[i] and (i==index or _same_caption(features(i),seed))]
                reference_frame=max(references,key=lambda i:sum(_same_caption(features(i),features(j)) for j in probes))
                reference=features(reference_frame)
                members={index:(entry_index,anchor)}
                for step in (-1,1):
                    candidate=index+step
                    while candidate in possible and _same_caption(reference,features(candidate)):
                        members[candidate]=possible[candidate]
                        candidate+=step
                features.cache_clear()
                if len(members)<2:continue
                if reference_frame not in members:continue
                if len({self.output_identities[i] for i in members})==1:continue
                detected=[(i,item) for i,hit in members.items() if hit for _,item in [hit]]
                # Prefer a complete independently verified rewrite. Never
                # promote an unverified partial replacement to the track.
                donors=[(i,item) for i,item in detected if item['verified']]
                if not donors:donors=[(i,item) for i,item in detected if not item['rewritten']]
                if not donors:continue
                donor_frame,donor=donors[0]
                # The patch includes the original and new render footprints
                # for the same source caption. It must not swallow a separate
                # nearby detection even if its bounding box touches this one.
                patch=(min(item['box'][0] for _,item in detected),min(item['box'][1] for _,item in detected),
                       max(item['box'][2] for _,item in detected),max(item['box'][3] for _,item in detected))
                if any(any(j!=members[i][0] and _caption_overlap(patch,item['box'])>0
                               for j,item in enumerate(observations[i])) if members[i] else
                       any(_caption_overlap(patch,item['box'])>0 for item in observations[i])
                       for i in members):continue
                dl,dt,dr,db=patch
                expanded_reference=_caption_features(source_pixels(reference_frame)[dt:db,dl:dr])
                if patch!=box and any(
                        not _same_caption(expanded_reference,_caption_features(source_pixels(i)[dt:db,dl:dr]))
                        for i in members if i!=reference_frame):continue
                with Image.open(self.frames[donor_frame][1]) as image:stable=np.asarray(image.convert('RGBA').crop(patch)).copy()
                donor_source=source_pixels(donor_frame)[dt:db,dl:dr]
                edit_mask=np.any(stable!=donor_source,axis=2)
                if not edit_mask.any():continue
                for i,hit in members.items():
                    if i==donor_frame:
                        if hit:claimed[i].add(hit[0])
                        committed[i].append(patch)
                        continue
                    recipient=source_pixels(i)[dt:db,dl:dr]
                    delta=np.abs(recipient.astype(np.int16)-donor_source.astype(np.int16))
                    # Reuse only the edited pixels. A changing background must
                    # never be frozen by pasting the donor's whole rectangle.
                    same_patch=False;carried=None
                    if (donor['verified'] and float(delta[:,:,:3].mean())>3
                        and _same_bright_caption(_caption_features(donor_source),_caption_features(recipient))):
                        carried=_carry_bright_caption(donor_source,recipient,stable)
                    if carried is None and (float(delta[edit_mask].mean())>14 or float(np.percentile(delta[edit_mask],90))>40):
                        if carried is not None:pass
                        else:
                        # Flat caption cards can change the colour of the same
                        # glyphs. Only copy the complete patch when the border
                        # and the flat background are demonstrably unchanged.
                            border=np.concatenate((donor_source[0],donor_source[-1],donor_source[:,0],donor_source[:,-1]))
                            bg=np.median(border[:,:3],axis=0)
                            background=(np.max(np.abs(donor_source[:,:,:3].astype(float)-bg),axis=2)<12)
                            if (background.mean()<.35 or not background.any()
                                or float(np.max(delta[background]))>3
                                or not _same_caption_pixels(_caption_features(donor_source),_caption_features(recipient))):
                                continue
                            same_patch=True
                    _,destination,report,size=self.frames[i]
                    with Image.open(destination) as image:output=image.convert('RGBA')
                    patch_pixels=carried if carried is not None else stable.copy() if same_patch else recipient.copy()
                    if carried is None and not same_patch:patch_pixels[edit_mask]=stable[edit_mask]
                    output.paste(Image.fromarray(patch_pixels),(dl,dt));output.save(destination)
                    if hit:claimed[i].add(hit[0])
                    committed[i].append(patch)
                    self._transfer_report(report,patch,donor,donor_frame,i,size)
                    if diagnostic:diagnostic({'stage':'animation_caption','outcome':'stabilized',
                        'frame':i+1,'source_frame':donor_frame+1,'mode':'rewrite' if donor['verified'] else 'blur',
                        'box':list(patch),'ocr_missing':hit is None})
        source_pixels.cache_clear()


def make_rewrite_frame_censor(progress=None,diagnostic=None):
    """Reuse successful proposals and identical frames only within one job."""
    from collections import OrderedDict
    import copy, hashlib
    proposal_cache = {}; style_cache = _AnimationStyleCache(); frame_cache = OrderedDict(); frame_index = 0
    stabilizer=_AnimationCaptionStabilizer()
    def censor(source, destination):
        nonlocal frame_index
        frame_index += 1
        def trace(event):
            if diagnostic:diagnostic(dict(event,frame=frame_index))
        from rewrite_pipeline import censor_and_rewrite
        source,destination=Path(source),Path(destination)
        if source.resolve()==destination.resolve() or destination.exists():
            raise FileExistsError('Output already exists or is the source file.')
        # Equal decoded RGBA pixels are equal OCR input even if PNG metadata
        # or compression differs. Hash both dimensions and bytes. Reuse the
        # already verified output on disk; never reuse on a changed pixel.
        with Image.open(source) as image:
            rgba=image.convert('RGBA')
            digest=hashlib.sha256(str(rgba.size).encode()+rgba.tobytes()).digest()
        if digest in frame_cache:
            cached,report=frame_cache.pop(digest)
            if cached.is_file():
                frame_cache[digest]=(cached,report)
                trace({'stage':'frame','outcome':'cache_hit','identity':'decoded_rgba'})
                shutil.copyfile(cached,destination)
                result=copy.deepcopy(report)
                result['source']=str(source);result['output']=str(destination)
                stabilizer.remember(source,destination,result,rgba.size,output_identity=cached)
                return result

        # During a graceful update the running bot may still hold the previous
        # rewrite module. Pass the cache when supported by the loaded caller.
        import inspect
        parameters=inspect.signature(censor_and_rewrite).parameters
        style_options={'style_cache':style_cache} if 'style_cache' in parameters or any(p.kind==inspect.Parameter.VAR_KEYWORD for p in parameters.values()) else {}
        style_cache.begin_frame()
        result=censor_and_rewrite(source,destination,censor_fn=censor_frame_baseline,line_aware=True,
                                  proposal_cache=proposal_cache,progress=progress,**style_options,**({'diagnostic':trace} if diagnostic else {}))
        diagnostics=result.get('rewrite_diagnostics',{})
        from rewrite_pipeline import unresolved_rewrite_count
        trace({'stage':'frame','outcome':'partial' if unresolved_rewrite_count(result) else 'complete',**diagnostics})
        if (destination.is_file() and isinstance(diagnostics,dict) and
            not any(diagnostics.get(k,0) for k in ('unlocated','no_candidate','render_hold','verify_hold','exceptions'))):
            frame_cache[digest]=(destination.resolve(),copy.deepcopy(result))
            if len(frame_cache)>192:frame_cache.popitem(last=False)
        stabilizer.remember(source,destination,result,rgba.size,output_identity=destination.resolve())
        return result
    censor.finalize=lambda:stabilizer.finalize(diagnostic)
    return censor


def _finish_frame_censor(frame_censor,reports):
    # Custom/test/default frame censors keep their existing single-pass path.
    finalize=getattr(frame_censor,'finalize',None)
    if callable(finalize):finalize()
    from rewrite_pipeline import unresolved_rewrite_count
    censored=0
    for report in reports:
        regions=report.get('censored',[])
        censored+=len(regions) if isinstance(regions,list) else int(regions)
    return censored,sum(unresolved_rewrite_count(report) for report in reports)


def censor_video_sticker(source, destination, *, frame_censor=censor_image, max_output_bytes=MAX_BYTES, progress=None):
    """Return frame and match counts; raise on unsupported input or incomplete output."""
    source, destination = Path(source), Path(destination)
    if not source.is_file(): raise FileNotFoundError('Input video sticker not found.')
    if source.resolve() == destination.resolve() or destination.exists():
        raise FileExistsError('Output already exists or is the source file.')
    if source.suffix.lower() != '.webm' or destination.suffix.lower() != '.webm':
        raise ValueError('Only WebM video stickers are supported; TGS is not supported.')
    if max_output_bytes <= 0: raise ValueError('Output limit must be positive.')
    width,height,fps,duration,expected,times,tail,fixed=_probe(source,timing=True)
    with tempfile.TemporaryDirectory(prefix='sticker-', dir=str(destination.parent)) as tmp:
        tmp = Path(tmp)
        frames = _decode(source, tmp / 'source')
        if len(frames) != expected: raise RuntimeError('Not all source frames were decoded.')
        outdir = tmp / 'processed'
        outdir.mkdir()
        reports=[]
        for index, frame in enumerate(frames, 1):
            result = _censor_frame(frame, outdir / frame.name, frame_censor)
            if not (outdir / frame.name).is_file(): raise RuntimeError('A frame was not processed.')
            reports.append(result)
            if progress is not None: progress(index, expected)
        censored_count,rewrite_unresolved=_finish_frame_censor(frame_censor,reports)
        staged = tmp / 'result.webm'
        fit = False
        cadence=fps if fixed else Fraction(1000,max(34,round(tail*1000)))
        timing_options=[]
        if not fixed:
            # Input PNGs carry the nominal final-frame duration; setpts
            # provides the measured timestamp for every distinct image.
            # No duplication, interpolation or discarded short caption.
            stamps='+'.join(f'{round(timestamp*1000)}*eq(N\\,{i})' for i,timestamp in enumerate(times))
            timing_options=['-vf',f'settb=expr=1/1000,setpts={stamps}',
                            '-fps_mode','passthrough','-enc_time_base','1:1000']
        for crf in (30,40,50):
            _run(['ffmpeg','-hide_banner','-loglevel','error','-nostdin','-y',
                  '-framerate',str(cadence),'-i',str(outdir/'%04d.png'),'-an',*timing_options,
                  '-c:v','libvpx-vp9','-pix_fmt','yuva420p','-auto-alt-ref','0',
                  '-b:v','0','-crf',str(crf),'-deadline','good',str(staged)])
            if staged.stat().st_size <= max_output_bytes:
                fit = True
                break
        if not fit:
            raise ValueError('Processed video sticker exceeds the 256 KB limit.')
        outw,outh,outfps,outduration,outcount,outtimes,_,_=_probe(staged,timing=True)
        if ((outw,outh)!=(width,height) or outcount!=expected or (fixed and outfps!=fps)
                or abs(outduration-duration)>.005 or any(abs(a-b)>.003 for a,b in zip(times,outtimes))):
            raise RuntimeError('Output frame count, frame rate or duration changed.')
        checked = _decode(staged, tmp / 'verify')
        if len(checked) != expected: raise RuntimeError('Output verification missed frames.')
        for expected_frame, actual_frame in zip(sorted(outdir.glob('*.png')), checked):
            with Image.open(expected_frame) as original, Image.open(actual_frame) as output:
                before = original.convert('RGBA').getchannel('A').getextrema()
                after = output.convert('RGBA').getchannel('A').getextrema()
                if before[0] < 255 and after[0] == 255:
                    raise RuntimeError('Output lost transparency in a frame.')
                if before[1] > 0 and after[1] == 0:
                    raise RuntimeError('Output frame lost visible content.')
        with destination.open('xb') as dest, staged.open('rb') as src:
            shutil.copyfileobj(src, dest)
    return {'output': str(destination), 'frames': expected, 'fps': float(fps),
            'duration': duration, 'variable_frame_rate':not fixed,
            'censored': censored_count, 'rewrite_unresolved':rewrite_unresolved}


def censor_tgs_sticker(source, destination, *, frame_censor=censor_image, max_output_bytes=MAX_BYTES, progress=None):
    """Render and censor every TGS frame; encode to a Telegram WebM sticker.

    Source TGS animations at 60 fps are output at 30 fps because Telegram
    video stickers allow at most 30 fps. This changes format and smoothness.
    """
    source, destination = Path(source), Path(destination)
    if not source.is_file(): raise FileNotFoundError('Input TGS sticker not found.')
    if source.resolve() == destination.resolve() or destination.exists():
        raise FileExistsError('Output already exists or is the source file.')
    if source.suffix.lower() != '.tgs' or destination.suffix.lower() != '.webm':
        raise ValueError('Input must be TGS and output must be WebM.')
    if max_output_bytes <= 0: raise ValueError('Output limit must be positive.')
    try:
        with gzip.open(source, 'rb') as f:
            raw = f.read(4 * 1024 * 1024 + 1)
        if len(raw) > 4 * 1024 * 1024: raise ValueError('TGS content is too large.')
        data = json.loads(raw.decode('utf-8'))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError('TGS file is invalid.') from exc
    if not isinstance(data, dict): raise ValueError('TGS JSON must be an object.')
    # Telegram TGS has no external image/font assets. Never load local paths or URLs.
    if any(isinstance(asset, dict) and (asset.get('p') or asset.get('u')) for asset in data.get('assets', [])):
        raise ValueError('TGS external assets are not supported.')
    vendor = str(Path(__file__).resolve().parent / 'vendor')
    if vendor not in sys.path: sys.path.insert(0, vendor)
    try:
        from rlottie_python import LottieAnimation
    except (ImportError, OSError) as exc:
        raise RuntimeError('TGS renderer is unavailable.') from exc
    with tempfile.TemporaryDirectory(prefix='sticker-tgs-', dir=str(destination.parent)) as temp:
        temp = Path(temp)
        original = temp / 'source'; original.mkdir()
        processed = temp / 'processed'; processed.mkdir()
        with LottieAnimation.from_data(json.dumps(data, ensure_ascii=False)) as animation:
            if not animation.animation_p: raise ValueError('TGS animation could not be decoded.')
            width, height = animation.lottie_animation_get_size()
            fps = animation.lottie_animation_get_framerate()
            duration = animation.lottie_animation_get_duration()
            if (width, height) != (512, 512): raise ValueError('TGS dimensions must be 512x512.')
            if fps not in (30, 60) or not (0 < duration <= 3.001):
                raise ValueError('TGS must be at 30 or 60 fps and at most 3 seconds.')
            frame_count = round(duration * fps)
            if frame_count < 1 or frame_count > 180: raise ValueError('TGS frame count is invalid.')
            reports=[]
            for i in range(frame_count):
                src = original / f'{i+1:04d}.png'
                dst = processed / f'{i+1:04d}.png'
                animation.render_pillow_frame(i).save(src)
                report = _censor_frame(src, dst, frame_censor)
                if not dst.is_file(): raise RuntimeError('A TGS frame was not processed.')
                reports.append(report)
                if progress is not None: progress(i + 1, frame_count)
        masked,rewrite_unresolved=_finish_frame_censor(frame_censor,reports)
        staged = temp / 'result.webm'
        fit = False
        for crf in (30, 40, 50):
            cmd = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin', '-y',
                   '-framerate', str(int(fps)), '-i', str(processed / '%04d.png'), '-an']
            if fps == 60: cmd += ['-vf', 'fps=30']
            cmd += ['-c:v', 'libvpx-vp9', '-pix_fmt', 'yuva420p', '-auto-alt-ref', '0',
                    '-b:v', '0', '-crf', str(crf), '-deadline', 'good', str(staged)]
            _run(cmd)
            if staged.stat().st_size <= max_output_bytes:
                fit = True
                break
        if not fit: raise ValueError('Processed video sticker exceeds the 256 KB limit.')
        _, _, outfps, outduration, outcount = _probe(staged)
        targetfps = 30
        if outfps != targetfps or abs(outduration - duration) > (1/30 + 0.005):
            raise RuntimeError('Output video duration or frame rate is incorrect.')
        checked = _decode(staged, temp / 'verify')
        if len(checked) != outcount: raise RuntimeError('Output verification missed frames.')
        for i, outframe in enumerate(checked):
            # At 60→30 fps FFmpeg chooses one of each pair; both source frames
            # were independently censored before dropping either one.
            source_index = min(frame_count - 1, i * (2 if fps == 60 else 1))
            with Image.open(processed / f'{source_index+1:04d}.png') as expected, Image.open(outframe) as actual:
                before = expected.convert('RGBA').getchannel('A').getextrema()
                after = actual.convert('RGBA').getchannel('A').getextrema()
                if before[0] < 255 and after[0] == 255:
                    raise RuntimeError('Output lost transparency in a frame.')
                if before[1] > 0 and after[1] == 0:
                    raise RuntimeError('Output frame lost visible content.')
        with destination.open('xb') as dest, staged.open('rb') as src:
            shutil.copyfileobj(src, dest)
    return {'output': str(destination), 'source_format': 'tgs', 'output_format': 'webm',
            'source_frames': frame_count, 'frames': outcount, 'source_fps': fps,
            'fps': float(outfps), 'duration': duration, 'censored': masked, 'rewrite_unresolved':rewrite_unresolved}


def censor_animation(source,destination,*,frame_censor=censor_image,progress=None,max_output_bytes=20*1024*1024):
    """Handle ordinary GIF files or silent Telegram MP4 animations frame by frame."""
    source,destination=Path(source),Path(destination)
    if not source.is_file():raise FileNotFoundError('Input animation not found.')
    if destination.exists() or source.resolve()==destination.resolve():raise FileExistsError('Output already exists.')
    ext=source.suffix.lower()
    if ext not in ('.gif','.mp4') or destination.suffix.lower()!=ext:
        raise ValueError('Animation format must be GIF or MP4.')
    with tempfile.TemporaryDirectory(prefix='animation-',dir=str(destination.parent)) as tmp:
        tmp=Path(tmp); original=tmp/'source'; original.mkdir(); processed=tmp/'processed';processed.mkdir()
        durations=[];loop=None;fps=None
        if ext=='.gif':
            with Image.open(source) as image:
                count=getattr(image,'n_frames',1); loop=image.info.get('loop')
                if count<1 or count>600 or max(image.size)>1280:raise ValueError('Animation dimensions or frame count are too large.')
                for i in range(count):
                    image.seek(i)
                    durations.append(max(10,int(image.info.get('duration',100))))
                    image.convert('RGBA').save(original/f'{i+1:04d}.png')
                duration=sum(durations)/1000
        else:
            info=json.loads(_run(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height,avg_frame_rate,r_frame_rate:format=duration','-of','json',str(source)]))
            stream=info['streams'][0]; width,height=int(stream['width']),int(stream['height'])
            avg=stream.get('avg_frame_rate','0/0')
            fps=Fraction(avg if avg not in ('0/0','0','0/1') else stream['r_frame_rate'])
            duration=float(info['format']['duration'])
            if fps<=0 or fps>60 or not 0<duration<=30.1 or max(width,height)>1280 or min(width,height)<=0:
                raise ValueError('Animation dimensions, duration or frame rate are invalid.')
            times=json.loads(_run(['ffprobe','-v','error','-select_streams','v:0','-show_entries','frame=best_effort_timestamp_time','-of','json',str(source)]))
            timestamps=[float(x['best_effort_timestamp_time']) for x in times['frames']]
            count=len(timestamps)
            if not 1<=count<=1800:raise ValueError('Animation frame count is too large.')
            if any(abs((value-timestamps[0])-index*float(1/fps))>.01 for index,value in enumerate(timestamps)):
                raise ValueError('Variable-rate MP4 animations are unsupported.')
            _run(['ffmpeg','-hide_banner','-loglevel','error','-nostdin','-y','-i',str(source),'-map','0:v:0','-fps_mode','passthrough',str(original/'%04d.png')])
        if not 0<duration<=30.1:raise ValueError('Animation duration exceeds 30 seconds.')
        frames=sorted(original.glob('*.png'))
        if len(frames)!=count:raise RuntimeError('Not all animation frames were decoded.')
        reports=[]
        for index,frame in enumerate(frames,1):
            out=processed/frame.name; result=_censor_frame(frame,out,frame_censor)
            if not out.is_file():raise RuntimeError('A frame was not processed.')
            reports.append(result)
            if progress:progress(index,count)
        masked,unresolved=_finish_frame_censor(frame_censor,reports)
        staged=tmp/('result'+ext)
        if ext=='.gif':
            # Pillow composites source frames above and may combine identical
            # output frames with summed duration, preserving actual playback.
            from contextlib import ExitStack
            with ExitStack() as stack:
                pictures=[stack.enter_context(Image.open(path)) for path in sorted(processed.glob('*.png'))]
                options={'save_all':True,'append_images':pictures[1:],'duration':durations,'disposal':2,'optimize':False}
                if loop is not None:options['loop']=loop
                pictures[0].save(staged,**options)
            with Image.open(staged) as check:
                outduration=0
                for i in range(check.n_frames):check.seek(i);outduration+=int(check.info.get('duration',100))
            if abs(outduration/1000-duration)>.02:raise RuntimeError('Processed GIF duration changed.')
        else:
            for crf in (24,32,40):
                _run(['ffmpeg','-hide_banner','-loglevel','error','-nostdin','-y','-framerate',str(fps),'-i',str(processed/'%04d.png'),'-an','-vf','pad=ceil(iw/2)*2:ceil(ih/2)*2','-c:v','libx264','-pix_fmt','yuv420p','-crf',str(crf),'-movflags','+faststart',str(staged)])
                if staged.stat().st_size<=max_output_bytes:break
            verified=json.loads(_run(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames:format=duration','-of','json',str(staged)]))
            if int(verified['streams'][0]['nb_read_frames'])!=count or abs(float(verified['format']['duration'])-duration)>2/float(fps)+.01:
                raise RuntimeError('Processed MP4 duration or frame count changed.')
        if staged.stat().st_size>max_output_bytes:raise ValueError('Processed animation exceeds the output size limit.')
        with destination.open('xb') as dest,staged.open('rb') as src:shutil.copyfileobj(src,dest)
    return {'output':str(destination),'frames':count,'duration':duration,'censored':masked,'rewrite_unresolved':unresolved}
