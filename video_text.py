"""Text censorship with temporally verified frame reuse and original timestamps."""
from fractions import Fraction
from pathlib import Path
from collections import Counter
from dataclasses import dataclass
import json, shutil, subprocess, tempfile
import av
import numpy as np
from PIL import Image
from image_censor import censor_image, _obscure_patch, tesseract_ocr

FLAGS=getattr(subprocess,'CREATE_NO_WINDOW',0)
def run(args,timeout=300):
    p=subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.PIPE,creationflags=FLAGS,timeout=timeout)
    if p.returncode:raise RuntimeError('Ошибка обработки видео: '+p.stderr.decode('utf8','replace')[-1000:])
    return p.stdout

def inspect_video(source):
    info=json.loads(run(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height,avg_frame_rate','-show_entries','frame=best_effort_timestamp_time','-of','json',str(source)]))
    try:
        stream=info['streams'][0];fps=Fraction(stream['avg_frame_rate'])
        times=[float(f['best_effort_timestamp_time']) for f in info['frames']]
    except (KeyError,IndexError,ValueError,TypeError,ZeroDivisionError) as e:raise ValueError('Не удалось определить кадры видео') from e
    if not times or fps <= 0 or len(times)>100000: raise ValueError('Неподдерживаемые параметры видео')
    if any(b<=a for a,b in zip(times,times[1:])):raise ValueError('У видео повторяются временные метки кадров')
    return fps,times


def _read_frame_quick(image):
    """Run the primary local line reader and independent Tesseract on each changed frame."""
    from line_ocr import _ENGINE_LOCK, _run, _suspicious, _rgb_image, normalize_profanity
    rgb=_rgb_image(image)
    with _ENGINE_LOCK:
        lines=_run(rgb,'cyrillic',*rgb.size)
    # Keep the more expensive contrast, geometry and EasyOCR retries in the
    # existing full image route. A different or uncertain reading invokes it.
    uncertain=any(_suspicious(line) for line in lines if any(c.isalpha() for c in line['text']))
    independent=tesseract_ocr(rgb,include_glyphs=False)
    signature=(tuple(sorted(line['text'].casefold() for line in lines)),
               tuple(sorted(item['text'].casefold() for item in independent
                            if item.get('confidence',0)>=.50)))
    targets=[(line,word) for line in lines for word in line['words'] if word['profane']]
    target_words=Counter(normalize_profanity(word['normalized']) for _,word in targets)
    from line_image_pipeline import _contains_profanity
    independent_words=Counter(normalize_profanity(item['text']) for item in independent
                              if _contains_profanity(item['text']) and item.get('confidence',0)>=.52)
    # If Tesseract found a distinct obscenity, require the ordinary full
    # reconciliation route even between scheduled rescans.
    uncertain |= any(count>target_words[key] for key,count in independent_words.items())
    return lines,targets,signature,target_words,uncertain


class _TemporalTextCensor:
    """Reuse only corroborated readings; keep anchors on real full OCR frames."""
    def __init__(self, source_path, destination_path, refresh_s=1.0):
        self.source_path=source_path
        self.destination_path=destination_path
        self.refresh_s=refresh_s
        self.anchor=None
        self.stats=Counter()

    def _full(self, raw, image, timestamp, quick=None):
        if self.destination_path.exists():
            self.destination_path.unlink()
        image.save(self.source_path)
        report=censor_image(self.source_path,self.destination_path,line_aware=True)
        if not self.destination_path.is_file():
            raise RuntimeError('Один из кадров не обработан')
        with Image.open(self.destination_path) as processed:
            output=np.array(processed.convert('RGB'))
        from line_ocr import normalize_profanity
        matches=report.get('censored',[])
        verified=Counter(normalize_profanity(item['text']) for item in matches if isinstance(item,dict) and item.get('text'))
        if quick is not None:
            from line_image_pipeline import _overlap
            # A matching word count alone is insufficient if the cheap read
            # located a duplicate or a misaligned box. Only reuse the quick
            # route when each full blur was spatially corroborated.
            if any(not isinstance(item,dict) or not item.get('box') or
                   not any(normalize_profanity(word['normalized'])==normalize_profanity(item.get('text',''))
                           and _overlap(word.get('box'),item['box'])>=.75 for _,word in quick[1])
                   for item in matches):
                quick=None
        self.anchor=(raw,output,report,quick,verified,timestamp)
        self.stats['full_ocr_frames']+=1
        return output,len(matches)

    @staticmethod
    def _same_pixels(raw, anchor, matches=()):
        # Compare with the last full anchor, never a sequence of approximate
        # matches. Max-channel bound prevents a short/local high-contrast
        # caption from hiding inside a small global average change.
        delta=np.abs(raw.astype(np.int16)-anchor.astype(np.int16))
        if float(delta.mean())>1.5:
            return False
        changed=delta.max(axis=2)>8
        if not changed.any():
            return True
        # Encoders can shift a few high-contrast edge pixels by tens of
        # levels, even on a static caption. Relax the maximum only inside
        # the previous profane word vicinity, at already existing edges,
        # and for a fixed tiny number of pixels. Never relax outside that
        # region: a one-frame subtitle elsewhere must trigger OCR.
        if not matches or int(changed.sum())>64:
            return False
        valid=np.zeros(changed.shape,dtype=bool)
        height,width=changed.shape
        for match in matches:
            if not isinstance(match,dict) or not match.get('box'):
                return False
            l,t,r,b=map(int,match['box'])
            margin=max(2,round((r-l)/max(1,len(str(match.get('text','')))-2)))
            valid[max(0,t-2):min(height,b+2),max(0,l-margin):min(width,r+margin)]=True
        if np.any(changed & ~valid):
            return False
        import cv2
        edge_change=cv2.morphologyEx(anchor,cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8)).max(axis=2)
        return bool(np.all(edge_change[changed]>=24))

    @staticmethod
    def _apply_anchor_blur(image, matches, old_raw, old_out):
        edited=np.any(old_raw!=old_out,axis=2)
        for match in matches:
            if not isinstance(match,dict):
                return None
            boxes=match.get('boxes') or [match.get('box')]
            text=str(match.get('text',''))
            for box in boxes:
                if not box or len(box)!=4:
                    return None
                l,t,r,b=map(int,box)
                l=max(0,l);t=max(0,t);r=min(image.width,r);b=min(image.height,b)
                if r<=l or b<=t:
                    return None
                patch=image.crop((l,t,r,b))
                # This is an interior edit box, so estimate the scale of the
                # hidden glyphs from the actual covered width and word length.
                width=patch.width/max(1,len(text)-2)
                # The reported rectangle can surround a slanted text mask.
                # Preserve neighboring artwork that the full route left intact.
                mask=Image.fromarray(edited[t:b,l:r].astype(np.uint8)*255)
                image.paste(_obscure_patch(patch,width,short=len(text)<=3),(l,t),mask)
        return np.array(image)

    def process(self, image, timestamp):
        image=image.convert('RGB')
        raw=np.array(image)
        anchor=self.anchor
        if anchor is not None:
            old_raw,old_out,report,old_quick,verified,stamp=anchor
            matches=report.get('censored',[])
            if np.array_equal(raw,old_raw):
                self.stats['identical_frames']+=1
                return old_out,len(matches)
            if timestamp-stamp<self.refresh_s and self._same_pixels(raw,old_raw,matches):
                output=self._apply_anchor_blur(image.copy(),matches,old_raw,old_out)
                if output is not None:
                    self.stats['near_identical_frames']+=1
                    return output,len(matches)
        # Every other decoded frame receives the fast independent reads. The
        # full route is a bounded temporal anchor, plus an immediate fallback
        # for every new transcription, uncertainty or disagreement.
        try:
            quick=_read_frame_quick(image)
        except Exception:
            quick=None
        if quick is not None and anchor is not None and timestamp-stamp<self.refresh_s:
            lines,targets,signature,words,uncertain=quick
            if (not uncertain and old_quick is not None and signature==old_quick[2]
                    and words==verified and len(matches)==sum(verified.values())):
                from line_image_pipeline import _blur
                current=image.convert('RGBA')
                if all(_blur(current,line,word,lines) for line,word in targets):
                    self.stats['quick_ocr_frames']+=1
                    return np.array(current.convert('RGB')),len(targets)
        return self._full(raw,image,timestamp,quick=quick)


def _detect_caption_boxes(image):
    """Run the shared text detector without running either recognizer."""
    import cv2
    from line_ocr import _engine, _ENGINE_LOCK
    w,h=image.size
    scale=min(1.,640/max(w,h))
    small=image.resize((max(1,round(w*scale)),max(1,round(h*scale))),Image.Resampling.BILINEAR)
    bgr=np.ascontiguousarray(np.asarray(small)[:,:,::-1])
    with _ENGINE_LOCK:
        result=_engine('cyrillic')(bgr,use_det=True,use_cls=False,use_rec=False)
    boxes=getattr(result,'boxes',None)
    if boxes is None:return []
    out=[]
    for points in boxes:
        pts=np.asarray(points,dtype=np.float32).copy()
        pts[:,0]*=w/small.width;pts[:,1]*=h/small.height
        l=max(0,int(pts[:,0].min())-2);t=max(0,int(pts[:,1].min())-2)
        r=min(w,int(np.ceil(pts[:,0].max()))+3);b=min(h,int(np.ceil(pts[:,1].max()))+3)
        if r-l>=8 and b-t>=6:out.append((l,t,r,b))
    return sorted(out,key=lambda b:(b[1],b[0]))


def _caption_similarity(a,b):
    """Require agreement across every part of a line before reusing its reading."""
    import cv2
    def features(im):
        gray=cv2.cvtColor(np.asarray(im),cv2.COLOR_RGB2GRAY)
        gray=cv2.resize(gray,(192,48),interpolation=cv2.INTER_AREA)
        return cv2.Laplacian(gray,cv2.CV_32F,ksize=3)
    x,y=features(a),features(b)
    if np.array_equal(x,y):return True
    # A whole-line score can hide a changed single letter in a long caption.
    for xa,ya in zip(np.array_split(x,12,axis=1),np.array_split(y,12,axis=1)):
        den=float(np.linalg.norm(xa)*np.linalg.norm(ya))
        if den < 1:
            if float(np.abs(xa-ya).mean())>2:return False
        elif float(np.sum(xa*ya))/den<.965:
            return False
    return True


def _video_scene_cut(previous,current):
    """Trigger an early detector pass on a cut or a new high-contrast patch."""
    if previous is None or previous.shape!=current.shape:return True
    import cv2
    def thumb(frame):
        gray=cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY)
        return cv2.resize(gray,(192,192),interpolation=cv2.INTER_AREA)
    a,b=thumb(previous),thumb(current)
    delta=cv2.absdiff(a,b)
    if float(delta.mean())>24:return True
    # New lettering can occupy only a small part of an otherwise stable frame.
    ea=cv2.Canny(a,70,150);eb=cv2.Canny(b,70,150)
    novelty=cv2.bitwise_and(eb,cv2.bitwise_not(cv2.dilate(ea,None)))
    tiles=novelty.reshape(8,24,8,24).transpose(0,2,1,3)
    return bool(np.max(np.mean(tiles>0,axis=(2,3)))>.16)


def _box_iou(a,b):
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/union if union else 0.


@dataclass
class _CaptionTrack:
    box: tuple
    source: object
    text: str
    confidence: float
    edited: object
    mask: object
    checked: float
    count: int=0
    kind: str='blur'


def _caption_ink(pixels):
    """Extract bright, locally contrasted lettering from a moving scene."""
    import cv2
    gray=cv2.cvtColor(np.asarray(pixels),cv2.COLOR_RGB2GRAY)
    low=cv2.erode(gray,np.ones((5,5),np.uint8))
    return ((gray>170)&(cv2.subtract(gray,low)>35)).astype(np.uint8)


def _edited_bright_glyphs(pixels,edges,mask):
    """Select complete strokes inside a verified edit, including thick interiors."""
    import cv2
    gray=cv2.cvtColor(pixels,cv2.COLOR_RGB2GRAY)
    count,labels,stats,_=cv2.connectedComponentsWithStats((gray>170).astype(np.uint8),8)
    # As in the sticker stabilizer, exclude broad bright background areas.
    # An unchanged neighbouring word must not be erased with the target.
    selected=np.zeros(count,np.uint8)
    selected[labels[(edges>0)&mask]]=1
    selected[0]=0
    selected[stats[:,cv2.CC_STAT_AREA]>gray.size*.35]=0
    return selected[labels]


def _caption_overlay(track,crop):
    """Carry a verified caption onto the current background when ink agrees."""
    import cv2
    raw=np.asarray(crop)
    if track.mask is None or track.edited is None:return None
    source=np.asarray(track.source)
    mask=np.asarray(track.mask,dtype=bool)
    if mask.shape!=raw.shape[:2] or source.shape!=raw.shape or not mask.any():return None
    # Edge correlation alone misses changes in background brightness.
    if _caption_similarity(track.source,crop) and cv2.absdiff(raw,source)[mask].mean()<=3:
        out=raw.copy();out[mask]=track.edited[mask];return out
    a=_caption_ink(track.source);b=_caption_ink(raw)
    if min(int(a.sum()),int(b.sum()))<20:return None
    kernel=np.ones((3,3),np.uint8)
    ad=cv2.dilate(a,kernel);bd=cv2.dilate(b,kernel)
    # Check every populated part of the line, so a changed letter cannot
    # hide behind a high whole-caption score.
    for aa,bb,aad,bbd in zip(*(np.array_split(x,8,axis=1) for x in (a,b,ad,bd))):
        if min(int(aa.sum()),int(bb.sum()))<8:
            if abs(int(aa.sum())-int(bb.sum()))>15:return None
        elif min(float((aa*bbd).sum())/aa.sum(),float((bb*aad).sum())/bb.sum())<.90:return None
    if track.kind=='rewrite':
        old=_edited_bright_glyphs(raw,b,mask)
        new=_edited_bright_glyphs(track.edited,_caption_ink(track.edited),mask)
        if min(int(old.sum()),int(new.sum()))<12:return None
        # Limit both the erase pass and the new outline to verified changed
        # pixels. A span edit can cover just one word of a much longer line.
        border=np.ones((5,5),np.uint8)
        erase=cv2.dilate(old,border)&mask.astype(np.uint8)
        out=cv2.inpaint(raw,erase,3,cv2.INPAINT_TELEA)
        overlay=(cv2.dilate(new,border)>0)&mask
        out[overlay]=track.edited[overlay]
        return out
    blurred=cv2.GaussianBlur(raw,(0,0),max(7.,raw.shape[0]*.20))
    out=raw.copy();out[mask]=blurred[mask]
    return out


class _TrackedTextCensor:
    """Detect text cheaply per frame; recognize and rewrite only new lines."""
    def __init__(self,source_path,destination_path,*,rewrite=True):
        self.source_path=source_path;self.destination_path=destination_path
        self.rewrite=rewrite
        self.tracks=[];self.stats=Counter();self.last_raw=None;self.last_output=None;self.last_count=0
        self.last_empty_check=None
        self.last_scan=None;self.last_full=None
        self.proposal_cache={};self.style_cache={}

    def _between_scans(self,image,raw):
        output=raw.copy();count=0
        for track in self.tracks:
            if track.mask is None:continue
            l,t,r,b=track.box
            carried=_caption_overlay(track,image.crop(track.box))
            if carried is None:return None
            output[t:b,l:r]=carried
            count+=track.count
        return output,count

    def _rewrite(self,image):
        from rewrite_pipeline import censor_and_rewrite
        if self.destination_path.exists():self.destination_path.unlink()
        image.save(self.source_path)
        if self.rewrite:
            report=censor_and_rewrite(self.source_path,self.destination_path,line_aware=True,allow_model=False,
                                      proposal_cache=self.proposal_cache,style_cache=self.style_cache)
        else:
            report=censor_image(self.source_path,self.destination_path,line_aware=True)
        if not self.destination_path.is_file():raise RuntimeError('Не удалось обработать надпись')
        with Image.open(self.destination_path) as out: pixels=np.array(out.convert('RGB'))
        self.stats['full_ocr_frames']+=1
        return pixels,report

    def _rewrite_regions(self,image,boxes):
        """Run the existing verified rewriter on the relevant caption areas."""
        width,height=image.size
        regions=[]
        for l,t,r,b in boxes:
            pad=max(8,b-t)
            region=(max(0,l-pad),max(0,t-pad//2),min(width,r+pad),min(height,b+pad//2))
            merged=True
            while merged:
                merged=False
                for old in regions[:]:
                    if min(region[2],old[2])>max(region[0],old[0]) and min(region[3],old[3])>max(region[1],old[1]):
                        region=(min(region[0],old[0]),min(region[1],old[1]),
                                max(region[2],old[2]),max(region[3],old[3]))
                        regions.remove(old);merged=True;break
            regions.append(region)
        output=np.array(image);matches=[];rewrites=[]
        for l,t,r,b in regions:
            pixels,report=self._rewrite(image.crop((l,t,r,b)))
            output[t:b,l:r]=pixels
            for item in report.get('censored',[]):
                if isinstance(item,dict) and item.get('box'):
                    x,y,xx,yy=item['box']
                    matches.append(dict(item,box=[x+l,y+t,xx+l,yy+t]))
            for item in report.get('rewritten',[]):
                if isinstance(item,dict) and item.get('box'):
                    x,y,xx,yy=item['box']
                    rewrites.append(dict(item,box=[x+l,y+t,xx+l,yy+t]))
        return output,{'censored':matches,'rewritten':rewrites}

    def process(self,image,timestamp):
        from line_ocr import recognize_crop, normalize_profanity
        from russian_profanity import is_profanity
        from obscene_text import phrase_edits
        image=image.convert('RGB');raw=np.array(image)
        if self.last_raw is not None and np.array_equal(raw,self.last_raw):
            self.stats['identical_frames']+=1
            return self.last_output.copy(),self.last_count
        # Inspect changed frames cheaply between detector passes. A changed
        # edited line invalidates its overlay immediately, even between scans.
        if self.last_scan is not None and timestamp-self.last_scan<.25:
            carried=self._between_scans(image,raw)
            if carried is not None and not _video_scene_cut(self.last_raw,raw):
                pixels,number=carried
                self.stats['tracked_frames']+=1
                self.last_raw,self.last_output,self.last_count=raw,pixels.copy(),number
                return pixels,number
        # Run the lightweight detector on changed frames so that a caption
        # appearing for even one frame cannot fall between timed samples.
        # Recognition and rendering are reused per spatially verified line.
        self.last_scan=timestamp
        try:
            boxes=_detect_caption_boxes(image)
            self.stats['detector_frames']+=1
        except Exception:
            # A detector failure must never silently produce a clean frame.
            pixels,report=self._rewrite(image)
            self.tracks=[]
            self.last_raw,self.last_output,self.last_count=raw,pixels,len(report.get('censored',[]))
            return pixels.copy(),self.last_count
        tracks=[];unused=list(self.tracks);rewrite_boxes=[]
        for box in boxes:
            crop=image.crop(box)
            match=None
            for old in sorted(unused,key=lambda t:_box_iou(t.box,box),reverse=True):
                tolerance=max(3,(box[3]-box[1])//3)
                if (_box_iou(old.box,box)>=.55 and
                    box[0]>=old.box[0]-tolerance and box[2]<=old.box[2]+tolerance and
                    (_caption_similarity(old.source,image.crop(old.box)) or
                     (old.mask is not None and _caption_overlay(old,image.crop(old.box)) is not None))):
                    match=old;box=old.box;crop=image.crop(box);break
            if match is not None and (match.mask is not None or timestamp-match.checked<5.0):
                unused.remove(match)
                tracks.append((box,match,True))
                self.stats['reused_lines']+=1
                continue
            if match is not None:unused.remove(match)
            try:text,confidence=recognize_crop(crop)
            except Exception:text,confidence='',0.
            self.stats['line_reads']+=1
            # Crop OCR can read Cyrillic «б» as 6. Use the same narrowly
            # validated visual normalization as the image rewriter.
            risky=any(is_profanity(word) for word in normalize_profanity(text).split()) or phrase_edits(text)
            # Context and word boundaries are resolved by the normal rewriter.
            if risky:rewrite_boxes.append(box)
            track=_CaptionTrack(box,crop.copy(),text,confidence,None,None,timestamp)
            tracks.append((box,track,False))
        output=raw.copy()
        report={}
        if rewrite_boxes:
            rewritten,report=self._rewrite_regions(image,rewrite_boxes)
            self.last_full=timestamp
            changed=np.any(rewritten!=raw,axis=2)
            output=rewritten.copy()
        elif not boxes and (self.last_empty_check is None or timestamp-self.last_empty_check>=8.0):
            # Periodic full fallback covers detector misses on unusual lettering.
            rewritten,report=self._rewrite(image)
            self.last_empty_check=timestamp
            changed=np.any(rewritten!=raw,axis=2)
            output=rewritten.copy()
        else:
            changed=np.zeros(raw.shape[:2],dtype=bool)
        # Give a full-frame discovery the same continuity as a detector hit.
        # A missed detection must not cause the original to flash back.
        for item in report.get('censored',[]):
            if not isinstance(item,dict) or not item.get('box'):continue
            box=tuple(item['box'])
            if any(_box_iou(box,other)>0 for other,_,_ in tracks):continue
            tracks.append((box,_CaptionTrack(box,image.crop(box),'',0.,None,None,timestamp),False))
        total=0;next_tracks=[]
        for box,track,reused in tracks:
            l,t,r,b=box
            if reused and track.mask is not None and track.edited is not None:
                # Copy only the previously verified edit, leaving the current
                # frame's background and other moving objects untouched.
                mask=track.mask
                carried=_caption_overlay(track,image.crop(box))
                if mask.shape==output[t:b,l:r].shape[:2] and carried is not None:
                    output[t:b,l:r]=carried
                    total+=track.count
                    next_tracks.append(_CaptionTrack(box,track.source,track.text,track.confidence,
                                                     track.edited,mask,track.checked,track.count,track.kind))
                    continue
            # The renderer may extend beyond the detector's tight polygon.
            # Carry the complete edit, including its outline, into later frames.
            related=[item['box'] for item in report.get('censored',[])+report.get('rewritten',[]) if isinstance(item,dict)
                     and item.get('box') and _box_iou(box,item['box'])>0]
            if related and not reused:
                l=max(0,min(l,*(v[0]-3 for v in related)));t=max(0,min(t,*(v[1]-3 for v in related)))
                r=min(image.width,max(r,*(v[2]+3 for v in related)));b=min(image.height,max(b,*(v[3]+3 for v in related)))
                box=(l,t,r,b)
            mask=changed[t:b,l:r].copy()
            count=sum(1 for item in report.get('censored',[]) if isinstance(item,dict)
                      and item.get('box') and _box_iou(box,item['box'])>0)
            kind='rewrite' if any(item.get('box') and _box_iou(box,item['box'])>0
                       for item in report.get('rewritten',[]) if isinstance(item,dict)) else 'blur'
            total+=count
            next_tracks.append(_CaptionTrack(box,image.crop(box),track.text,track.confidence,
                                             output[t:b,l:r].copy() if mask.any() else None,
                                             mask if mask.any() else None,track.checked,count,kind))
        # A detector may miss a stable caption for one frame. Keep its edit
        # only when the original pixels still corroborate the old line.
        for track in unused:
            if track.mask is None or any(_box_iou(track.box,box)>.3 for box,_,_ in tracks):
                continue
            l,t,r,b=track.box
            carried=_caption_overlay(track,image.crop(track.box))
            if carried is not None:
                output[t:b,l:r]=carried
                total+=track.count
                next_tracks.append(track)
        # Full OCR can find a target missed by the fast detector. Preserve
        # its actual output on this frame even when it has no track.
        if report:total=max(total,len(report.get('censored',[])))
        self.tracks=next_tracks
        self.last_raw,self.last_output,self.last_count=raw,output.copy(),total
        return output,total

def _backfill_board(board,pending,stats):
    """Walk a newly acquired pose backwards through a short camera pan."""
    import copy
    # Share only immutable reference data. Reverse motion must not affect
    # the next live frame's pose or acquisition cadence.
    reverse=copy.copy(board)
    added=0
    for prior in reversed(pending):
        if prior[4] or reverse.H is None:break
        original=np.asarray(prior[0])
        corrected,boxes=reverse.process(original)
        if not boxes:break
        count=0
        for l,t,r,b in boxes:
            # Never overwrite an independently verified caption edit.
            if np.array_equal(original[t:b,l:r],prior[1][t:b,l:r]):
                prior[1][t:b,l:r]=corrected[t:b,l:r]
                count+=1
        if count:
            stats['plane_backfilled']+=1
            stats['plane_frames']+=1
            stats['plane_edits']+=count
            added+=count
    return added


def censor_video_text(source,destination,*,frame_censor=censor_image,progress=None,rewrite=True):
    source,destination=Path(source),Path(destination)
    if not source.is_file():raise FileNotFoundError('Видео не найдено')
    if source.resolve()==destination.resolve() or destination.exists():raise FileExistsError('Файл результата уже существует')
    if source.suffix.lower()!='.mp4' or destination.suffix.lower()!='.mp4':raise ValueError('Для надписей поддерживается MP4')
    fps,times=inspect_video(source);count=len(times);found=0
    with tempfile.TemporaryDirectory(prefix='video-text-',dir=str(destination.parent)) as td:
        td=Path(td);silent=td/'silent.mp4';stage=td/'result.mp4'
        srcframe=td/'source.png';dstframe=td/'processed.png'
        temporal=_TrackedTextCensor(srcframe,dstframe,rewrite=rewrite) if frame_censor is censor_image else None
        board=None
        if temporal is not None:
            # A sparse multi-view read can rescue small handwriting that is
            # illegible in any one frame. Normal captions still run below.
            try:
                import video_board
                board=video_board.prepare(source,count,float(fps),rewrite,temporal.stats)
            except Exception as exc:
                temporal.stats['scout_error_'+type(exc).__name__]+=1
        with av.open(str(source)) as input_video, av.open(str(silent),'w') as output_video:
            incoming=input_video.streams.video[0]
            if incoming.width%2 or incoming.height%2:raise ValueError('Ширина и высота видео должны быть чётными')
            outgoing=output_video.add_stream('libx264',rate=fps)
            outgoing.width=incoming.width;outgoing.height=incoming.height;outgoing.pix_fmt='yuv420p'
            outgoing.time_base=incoming.time_base
            outgoing.codec_context.time_base=incoming.time_base
            seen=0
            from collections import deque
            pending=deque()
            # Keep a short pre-roll so a newly verified caption can also be
            # applied to its first visible frames. Bound decoded RGB storage.
            delay=min(16,max(1,(64*1024*1024)//max(1,incoming.width*incoming.height*6)))
            def encode(pixels,pts,time_base):
                processed=av.VideoFrame.from_ndarray(pixels,format='rgb24')
                processed.pts=pts;processed.time_base=time_base
                for packet in outgoing.encode(processed):output_video.mux(packet)
            for frame in input_video.decode(incoming):
                if frame.pts is None or seen>=count:raise RuntimeError('Не удалось сохранить время кадра')
                if temporal is not None:
                    raw=frame.to_ndarray(format='rgb24')
                    edits=[]
                    if board is not None:
                        raw,edits=board.process(raw)
                        if edits:
                            if pending and not pending[-1][4]:
                                found+=_backfill_board(board,pending,temporal.stats)
                            temporal.stats['plane_frames']+=1
                            temporal.stats['plane_edits']+=len(edits)
                            found+=len(edits)
                    original=Image.fromarray(raw)
                    pixels,number=temporal.process(original,times[seen])
                    found+=number
                    for track in temporal.tracks:
                        if track.mask is None or track.checked!=times[seen]:continue
                        l,t,r,b=track.box
                        for prior in reversed(pending):
                            crop=prior[0].crop(track.box)
                            carried=_caption_overlay(track,crop)
                            if carried is None:break
                            if np.array_equal(prior[1][t:b,l:r],np.asarray(crop)):
                                prior[1][t:b,l:r]=carried
                                found+=track.count
                    pending.append((original,pixels,frame.pts,frame.time_base,bool(edits)))
                    if len(pending)>delay:
                        _,data,pts,base,_=pending.popleft();encode(data,pts,base)
                else:
                    frame.to_image().save(srcframe)
                    if dstframe.exists():dstframe.unlink()
                    result=frame_censor(srcframe,dstframe)
                    if not dstframe.is_file():raise RuntimeError('Один из кадров не обработан')
                    found+=len(result.get('censored',[]))
                    with Image.open(dstframe) as image: pixels=np.array(image.convert('RGB'))
                    encode(pixels,frame.pts,frame.time_base)
                seen+=1
                if progress:progress(seen,count)
            while pending:
                _,data,pts,base,_=pending.popleft();encode(data,pts,base)
            for packet in outgoing.encode():output_video.mux(packet)
        if seen!=count:raise RuntimeError('Не все кадры видео обработаны')
        run(['ffmpeg','-hide_banner','-loglevel','error','-nostdin','-y','-i',str(silent),'-i',str(source),'-map','0:v:0','-map','1:a?','-map_metadata','1','-c:v','copy','-c:a','copy',str(stage)],timeout=1200)
        outfps,outtimes=inspect_video(stage)
        if len(outtimes)!=count:raise RuntimeError('Число кадров изменилось')
        first_in,first_out=times[0],outtimes[0]
        if any(abs((a-first_in)-(b-first_out))>0.02 for a,b in zip(times,outtimes)):
            raise RuntimeError('Временные метки кадров изменились')
        with destination.open('xb') as dst,stage.open('rb') as src:shutil.copyfileobj(src,dst)
    return {'output':str(destination),'frames':count,'censored':found,'fps':float(fps),
            **({'ocr_frames':dict(temporal.stats)} if temporal else {})}


def censor_video_combined(source,destination,*,model=None,video_progress=None,audio_progress=None,rewrite=True):
    """Process the audio and text independently, then mux the checked streams."""
    from concurrent.futures import ThreadPoolExecutor
    from audio_censor import censor_audio
    source,destination=Path(source),Path(destination)
    if destination.exists() or source.resolve()==destination.resolve():
        raise FileExistsError('Файл результата уже существует')
    streams=json.loads(run(['ffprobe','-v','error','-select_streams','a:0',
        '-show_entries','stream=index','-of','json',str(source)])).get('streams',[])
    with tempfile.TemporaryDirectory(prefix='video-combined-',dir=str(destination.parent)) as td:
        td=Path(td);video=td/'video.mp4';wave=td/'source.wav';clean=td/'clean.mp3';out=td/'result.mp4'
        def audio_job():
            run(['ffmpeg','-hide_banner','-loglevel','error','-nostdin','-i',str(source),
                 '-map','0:a:0','-vn','-ar','16000','-ac','1','-c:a','pcm_s16le',str(wave)])
            return censor_audio(wave,clean,model=model,progress=audio_progress)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future=pool.submit(audio_job) if streams else None
            report=censor_video_text(source,video,progress=video_progress,rewrite=rewrite)
            audio_result=future.result() if future else None
        if future:
            run(['ffmpeg','-hide_banner','-loglevel','error','-nostdin','-i',str(video),
                 '-i',str(clean),'-map','0:v:0','-map','1:a:0','-c:v','copy','-c:a','aac',
                 '-map_metadata','0',str(out)],timeout=1200)
        else:
            shutil.copyfile(video,out)
        with destination.open('xb') as dst,out.open('rb') as src:shutil.copyfileobj(src,dst)
    return dict(report,output=str(destination),audio_processed=bool(streams),
                audio_intervals=len(audio_result[0]) if audio_result else 0)
