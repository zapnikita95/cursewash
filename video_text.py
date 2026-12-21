"""Text censorship with temporally verified frame reuse and original timestamps."""
from fractions import Fraction
from pathlib import Path
from collections import Counter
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

def censor_video_text(source,destination,*,frame_censor=censor_image,progress=None):
    source,destination=Path(source),Path(destination)
    if not source.is_file():raise FileNotFoundError('Видео не найдено')
    if source.resolve()==destination.resolve() or destination.exists():raise FileExistsError('Файл результата уже существует')
    if source.suffix.lower()!='.mp4' or destination.suffix.lower()!='.mp4':raise ValueError('Для надписей поддерживается MP4')
    fps,times=inspect_video(source);count=len(times);found=0
    with tempfile.TemporaryDirectory(prefix='video-text-',dir=str(destination.parent)) as td:
        td=Path(td);silent=td/'silent.mp4';stage=td/'result.mp4'
        srcframe=td/'source.png';dstframe=td/'processed.png'
        temporal=_TemporalTextCensor(srcframe,dstframe) if frame_censor is censor_image else None
        with av.open(str(source)) as input_video, av.open(str(silent),'w') as output_video:
            incoming=input_video.streams.video[0]
            if incoming.width%2 or incoming.height%2:raise ValueError('Ширина и высота видео должны быть чётными')
            outgoing=output_video.add_stream('libx264',rate=fps)
            outgoing.width=incoming.width;outgoing.height=incoming.height;outgoing.pix_fmt='yuv420p'
            outgoing.time_base=incoming.time_base
            outgoing.codec_context.time_base=incoming.time_base
            seen=0
            for frame in input_video.decode(incoming):
                if frame.pts is None or seen>=count:raise RuntimeError('Не удалось сохранить время кадра')
                if temporal is not None:
                    pixels,number=temporal.process(frame.to_image(),times[seen])
                    found+=number
                    processed=av.VideoFrame.from_ndarray(pixels,format='rgb24')
                else:
                    frame.to_image().save(srcframe)
                    if dstframe.exists():dstframe.unlink()
                    result=frame_censor(srcframe,dstframe)
                    if not dstframe.is_file():raise RuntimeError('Один из кадров не обработан')
                    found+=len(result.get('censored',[]))
                    with Image.open(dstframe) as image: processed=av.VideoFrame.from_image(image.convert('RGB'))
                processed.pts=frame.pts;processed.time_base=frame.time_base
                for packet in outgoing.encode(processed):output_video.mux(packet)
                seen+=1
                if progress:progress(seen,count)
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
