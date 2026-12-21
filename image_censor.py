"""Censor detected Russian profanity on static PNG/WebP images.

OCR is probabilistic: inspect the output before use. Animated images
are rejected rather than silently dropping frames.
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
from functools import lru_cache
from io import BytesIO, StringIO
import json
import math
import re
import subprocess
import statistics
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps, ImageFilter
from russian_profanity import is_profanity, profanity_spans, normalize_token


@lru_cache(maxsize=1)
def _easy_reader():
    import easyocr
    return easyocr.Reader(['ru', 'en'], gpu=False, download_enabled=False, verbose=False)


def easy_ocr(image: Image.Image) -> list[dict]:
    """Use locally installed Russian models without any network download."""
    import numpy as np
    reader = _easy_reader()
    results = reader.readtext(np.asarray(image)[:, :, ::-1].copy(), detail=1)
    words = []
    for box, text, confidence in results:
        xs = [float(point[0]) for point in box]
        ys = [float(point[1]) for point in box]
        words.append({'text': str(text), 'x': min(xs), 'y': min(ys),
                      'width': max(xs) - min(xs), 'height': max(ys) - min(ys),
                      'confidence': float(confidence)})
    return words


def tesseract_ocr(image: Image.Image, psm: str = '11', *, glyphs_if_profanity: bool = False, tessdata_dir=None, include_glyphs: bool = True) -> list[dict]:
    """Use the locally installed Tesseract, returning source-image coordinates."""
    root = Path(__file__).parent / 'ocr-tools' / 'tesseract'
    bundled = root / 'tesseract.exe'
    executable = os.environ.get('TESSERACT_CMD') or shutil.which('tesseract') or (str(bundled) if bundled.is_file() else None)
    if not executable:
        raise RuntimeError('Install Tesseract and Russian language data; set TESSERACT_CMD if needed.')
    tessdata = str(tessdata_dir) if tessdata_dir is not None else (os.environ.get('TESSDATA_PREFIX') or (str(root / 'tessdata') if (root / 'tessdata').is_dir() else None))
    data_args = ['--tessdata-dir', tessdata] if tessdata else []
    data = BytesIO()
    image.save(data, format='PNG')
    result = subprocess.run(
        [str(executable), 'stdin', 'stdout', *data_args,
         '-l', 'rus', '--psm', str(psm), '-c', 'tessedit_create_tsv=1'],
        input=data.getvalue(), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        check=True, timeout=60, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    rows = csv.DictReader(StringIO(result.stdout.decode('utf-8-sig')), delimiter='\t', quoting=csv.QUOTE_NONE)
    words = [{'text': row['text'].strip(), 'x': int(row['left']), 'y': int(row['top']),
              'width': int(row['width']), 'height': int(row['height']),
              'confidence': max(0.,float(row.get('conf') or 0)/100)}
             for row in rows if row.get('level') == '5' and row.get('text', '').strip()]
    # For broad fallback scans, most regions contain no match. Avoid a second
    # Tesseract process until word recognition actually needs glyph locations.
    if not include_glyphs or (glyphs_if_profanity and not any(is_profanity(word['text']) for word in words)):
        return words
    # Box output gives individual glyph locations when OCR can separate them.
    box_result = subprocess.run(
        [str(executable), 'stdin', 'stdout', *data_args,
         '-l', 'rus', '--psm', str(psm), '-c', 'tessedit_create_boxfile=1'],
        input=data.getvalue(), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        check=True, timeout=60, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    glyphs=[]
    for line in box_result.stdout.decode('utf-8-sig').splitlines():
        parts=line.rsplit(' ',5)
        if len(parts)!=6: continue
        try:
            char,x1,y1,x2,y2,_=parts
            glyphs.append({'char':char,'left':int(x1),'top':image.height-int(y2),
                           'right':int(x2),'bottom':image.height-int(y1)})
        except ValueError: continue
    for word in words:
        x,y,w,h=word['x'],word['y'],word['width'],word['height']
        inside=[g for g in glyphs if x-2 <= (g['left']+g['right'])/2 <= x+w+2
                and y-2 <= (g['top']+g['bottom'])/2 <= y+h+2]
        string=''.join(g['char'] for g in inside)
        at=string.casefold().find(word['text'].casefold())
        if at>=0: word['glyphs']=inside[at:at+len(word['text'])]
    return words



def _correct_tesseract_word(word: dict) -> dict:
    """Correct a narrowly observed inserted д in forms of «ебаный»."""
    text = str(word.get('text', ''))
    if re.fullmatch(r'едбан(?:ый|ая|ое|ые|ого|ому|ым|ую|ых|ыми)', text, re.I):
        word = dict(word)
        word['ocr_text'] = text
        word['text'] = text[0] + text[2:]
        # Tesseract glyph boxes were inconsistent on the observed sample;
        # use word proportions rather than associate the wrong characters.
        word.pop('glyphs', None)
    return word


def _tighten_raw_line_word(image: Image.Image, word: dict) -> dict:
    """Tighten loose raw-line bounds when dark ink is isolated on a light field."""
    import numpy as np
    x,y,w,h=(int(word[k]) for k in ('x','y','width','height'))
    if w<8 or h<8 or x<0 or y<0 or x+w>image.width or y+h>image.height:return word
    gray=np.asarray(image.crop((x,y,x+w,y+h)).convert('L'))
    dark=gray<160
    if np.mean(gray>195)<.55 or not .025<=np.mean(dark)<=.50:return word
    yy,xx=np.nonzero(dark)
    left=max(0,int(xx.min())-2);right=min(w,int(xx.max())+3)
    top=max(0,int(yy.min())-2);bottom=min(h,int(yy.max())+3)
    if right-left<.55*w or bottom-top<.30*h:return word
    return dict(word,x=x+left,y=y+top,width=right-left,height=bottom-top)


def _accurate_tesseract_dir():
    location=Path(os.environ.get('CURSEWASH_TESSDATA_BEST') or (Path(__file__).parent/'ocr-tools'/'tessdata-best'))
    return location if (location/'rus.traineddata').is_file() else None


def _obscure_patch(patch: Image.Image, letter_width: float, *, short: bool = False) -> Image.Image:
    """Suppress glyph detail at any text scale while retaining coarse colour."""
    if short:
        small_size=(1,min(2,patch.height))
    else:
        # Fixed 14-pixel blocks leave the interior letter shapes readable
        # on large captions. A cell should cover multiple glyph strokes
        # and a substantial fraction of their height, even after upscaling.
        cell=max(14.,patch.height*.9,letter_width*1.7)
        small_size=(max(1,int(patch.width//cell)),max(1,int(patch.height//cell)))
    small=patch.resize(small_size,Image.Resampling.BOX)
    radius=max(3.,patch.height*.06)
    return small.resize(patch.size,Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(radius=radius))


def blur_detected(image: Image.Image, word: dict, *, force_full=False):
    """Blur middle glyphs of each OCR word, preserving outer glyphs where possible."""
    text=str(word.get('text',''))
    if force_full:
        x,y,w,h=(float(word[k]) for k in ('x','y','width','height'))
        box=[max(0,math.floor(x)),max(0,math.floor(y)-2),
             min(image.width,math.ceil(x+w)),min(image.height,math.ceil(y+h)+2)]
        if box[0]>=box[2] or box[1]>=box[3]:return None
        patch=image.crop(tuple(box))
        image.paste(_obscure_patch(patch,w/max(1,len(text))),tuple(box[:2]))
        return {'text':text,'box':box,'boxes':[box]}
    spans=profanity_spans(text)
    if not spans:return None
    x,y,w,h=(float(word[k]) for k in ('x','y','width','height'))
    glyphs=word.get('glyphs',[])
    boxes=[]
    for start,end in spans:
        short = end-start in (2, 3)
        if short:
            # Short words have little redundancy: hide at least one whole
            # glyph, even when the neighboring letters are partly affected.
            chosen = start+1
            glyph = glyphs[chosen] if len(glyphs)>chosen else None
            if glyph and x-3 <= glyph['left'] < glyph['right'] <= x+w+3:
                margin=max(2.0,(glyph['right']-glyph['left'])*.22)
                left=glyph['left']-margin
                right=glyph['right']+margin
            else:
                count=max(1,len(text))
                left=x+w*(chosen-.25)/count
                right=x+w*(chosen+1.25)/count
            left=max(x,left);right=min(x+w,right)
        elif end-start <= 1:
            left=math.floor(x+w*start/max(1,len(text)))
            right=math.ceil(x+w*end/max(1,len(text)))
        elif (len(glyphs)>=end and glyphs[start]['right'] < glyphs[end-1]['left']
              and glyphs[start]['right']-glyphs[start]['left'] <= 2*w/max(1,end-start)
              and glyphs[end-1]['right']-glyphs[end-1]['left'] <= 2*w/max(1,end-start)):
            left,right=glyphs[start]['right'],glyphs[end-1]['left']
            selected=glyphs[start:end]
            # Tesseract can merge characters while still emitting the correct
            # text: unusually wide interior boxes indicate unreliable splits.
            # A clipped last glyph near the image edge is another warning.
            typical=w/max(1,end-start)
            merged=any(g['right']-g['left'] > 2.2*typical for g in selected)
            last=selected[-1];first=selected[0]
            edge_merged=(x+w >= image.width-1 and
                         last['right']-last['left'] > 1.2*(first['right']-first['left']))
            if merged or edge_merged:
                right += (last['right']-last['left'])*.35
        else:
            n=max(1,len(text))
            left=math.floor(x+w*(start+1)/n)
            right=math.ceil(x+w*(end-1)/n)
        top=max(0,math.floor(y)-2);bottom=min(image.height,math.ceil(y+h)+2)
        # Connected artwork can stretch a few OCR glyph boxes far above the
        # actual baseline. Use the other glyphs to constrain only clear
        # outliers; otherwise preserve the original conservative bounds.
        if len(glyphs)>=end and end-start>=4:
            gs=[g for g in glyphs[start:end] if g.get('bottom',0)>g.get('top',0)]
            if len(gs)>=4:
                mt=statistics.median(g['top'] for g in gs)
                mh=statistics.median(g['bottom']-g['top'] for g in gs)
                outliers=[g for g in gs if g['top']<mt-.25*mh and g['bottom']-g['top']>1.35*mh]
                if len(outliers)>=2:
                    top=max(top,math.floor(mt-.02*mh)-2)
        left=max(0,int(left));right=min(image.width,int(right))
        if left>=right or top>=bottom:continue
        patch=image.crop((left,top,right,bottom))
        blurred=_obscure_patch(patch,w/max(1,len(text)),short=short)
        image.paste(blurred,(left,top))
        boxes.append([left,top,right,bottom])
    if not boxes:return None
    bound=[min(b[0] for b in boxes),min(b[1] for b in boxes),max(b[2] for b in boxes),max(b[3] for b in boxes)]
    return {'text':text,'box':bound,'boxes':boxes}



def _confirm_large_short_rotated(scan, word, image_size, *, force=False):
    """Reread oversized short detections or ones conflicting with clean OCR."""
    letters = ''.join(re.findall(r'[А-Яа-яЁё]', str(word.get('text','')))).casefold().replace('ё','е')
    if not force and len(letters) not in (2,3):
        return True
    w, h = float(word['width']), float(word['height'])
    iw, ih = image_size
    if not force and w*h <= iw*ih*.07 and h <= ih*.3:
        return True
    x, y = float(word['x']), float(word['y'])
    box = (max(0,int(x)-8),max(0,int(y)-8),min(scan.width,math.ceil(x+w)+8),min(scan.height,math.ceil(y+h)+8))
    if box[2] <= box[0] or box[3] <= box[1]:
        return False
    try:
        crop = ImageOps.expand(scan.crop(box), border=24, fill='white')
        second = tesseract_ocr(crop, psm='7', glyphs_if_profanity=True)
        for item in second:
            read = ''.join(re.findall(r'[А-Яа-яЁё]', str(item.get('text','')))).casefold().replace('ё','е')
            if read == letters and len(item.get('glyphs',[])) >= len(letters):
                return True
    except (OSError,ValueError,RuntimeError,subprocess.SubprocessError):
        pass
    return False


def _rotated_text_fallback_small(image: Image.Image, changed_mask: Image.Image | None = None, rewrite_candidates: list | None = None, clean_boxes=()) -> list[dict]:
    """Try slightly tilted text in overlapping windows; preserve surrounding pixels."""
    width, height = image.size
    if min(width, height) < 80:
        return []
    all_matches = []
    for height_fraction in (.5, .42):
        win_w, win_h = max(1, round(width * 2 / 3)), max(1, round(height * height_fraction))
        xs = sorted({0, (width - win_w) // 2, width - win_w})
        ys = sorted({0, (height - win_h) // 2, height - win_h})
        border = 60
        for y in ys:
            for x in xs:
                source = image.crop((x, y, x + win_w, y + win_h))
                flat = Image.new('RGB', source.size, 'white')
                flat.paste(source, mask=source.getchannel('A'))
                padded = ImageOps.expand(flat, border=border, fill='white')
                for angle in (-6, -5, 5, 6):
                    scan = padded.rotate(angle, resample=Image.Resampling.BICUBIC,
                                         expand=True, fillcolor='white')
                    words = tesseract_ocr(scan, psm='6', glyphs_if_profanity=True)
                    bad = [w for w in words if is_profanity(w.get('text', '')) and
                           _confirm_large_short_rotated(scan,w,(width,height))]
                    if not bad:
                        continue
                    padded_alpha = ImageOps.expand(source, border=border, fill=(0, 0, 0, 0))
                    rotated = padded_alpha.rotate(angle, resample=Image.Resampling.BICUBIC,
                                                  expand=True, fillcolor=(0, 0, 0, 0))
                    # Keep one mask per OCR word. A combined mask previously
                    # made every word in a multi-word rotated window unlocatable.
                    cx, cy = rotated.width / 2, rotated.height / 2
                    window_box = (round(cx - padded_alpha.width / 2) + border,
                                  round(cy - padded_alpha.height / 2) + border,
                                  round(cx - padded_alpha.width / 2) + border + win_w,
                                  round(cy - padded_alpha.height / 2) + border + win_h)
                    matched_words = []
                    for word in bad:
                        match = blur_detected(rotated, word)
                        if not match:
                            continue
                        mask = Image.new('L', rotated.size)
                        draw = ImageDraw.Draw(mask)
                        for l, top, r, bottom in match['boxes']:
                            midpoint = word['y'] + word['height'] / 2
                            for other in words:
                                if other is word or other['x'] >= r or other['x'] + other['width'] <= l:
                                    continue
                                other_mid = other['y'] + other['height'] / 2
                                if other_mid < midpoint:
                                    top = max(top, other['y'] + other['height'])
                                elif other_mid > midpoint:
                                    bottom = min(bottom, other['y'])
                            if top < bottom:
                                draw.rectangle((l, top, r - 1, bottom - 1), fill=255)
                        if not mask.getbbox():
                            continue
                        restored_mask = mask.rotate(-angle, resample=Image.Resampling.BILINEAR,
                                                    expand=False).crop(window_box)
                        bbox = restored_mask.getbbox()
                        if not bbox:
                            continue
                        candidate = [x+bbox[0], y+bbox[1], x+bbox[2], y+bbox[3]]
                        area=(candidate[2]-candidate[0])*(candidate[3]-candidate[1])
                        conflict=any(max(0,min(r,candidate[2])-max(l,candidate[0]))*
                                     max(0,min(b,candidate[3])-max(t,candidate[1])) >= .35*area
                                     for l,t,r,b in clean_boxes)
                        # A rotated window may cut an ordinary word into an
                        # apparent obscene stem. Check the actual word again
                        # before painting over a known clean word.
                        if conflict and not _confirm_large_short_rotated(scan,word,(width,height),force=True):
                            continue
                        def overlaps_previous(other):
                            l, top, r, bottom = other['box']
                            area = max(0, min(r,candidate[2])-max(l,candidate[0]))*max(0,min(bottom,candidate[3])-max(top,candidate[1]))
                            smaller=min((r-l)*(bottom-top),(candidate[2]-candidate[0])*(candidate[3]-candidate[1]))
                            return area/max(1,smaller)>.4
                        if any(overlaps_previous(other) for other in all_matches):
                            continue
                        all_matches.append({'text':match['text'],'box':candidate,'boxes':[candidate]})
                        matched_words.append((word, candidate, list(mask.getbbox()), restored_mask))
                    if not matched_words:
                        continue
                    restored=rotated.rotate(-angle,resample=Image.Resampling.BICUBIC,
                                            expand=False).crop(window_box)
                    for word,candidate,rotated_blur_box,restored_mask in matched_words:
                        image.paste(restored,(x,y),restored_mask)
                        if changed_mask is not None:
                            from PIL import ImageChops
                            area=changed_mask.crop((x,y,x+win_w,y+win_h))
                            changed_mask.paste(ImageChops.lighter(area,restored_mask),(x,y))
                        if rewrite_candidates is None:
                            continue
                        try:
                            wx,wy,ww,wh=map(float,(word['x'],word['y'],word['width'],word['height']))
                            if not (ww>0 and wh>0 and 0<=wx<wx+ww<=rotated.width and 0<=wy<wy+wh<=rotated.height):
                                continue
                            protected=[]
                            for other in words:
                                if other is word:continue
                                ox,oy,ow,oh=map(float,(other['x'],other['y'],other['width'],other['height']))
                                if ow<=0 or oh<=0:continue
                                overlap=max(0,min(wx+ww,ox+ow)-max(wx,ox))*max(0,min(wy+wh,oy+oh)-max(wy,oy))
                                if overlap/max(1,min(ww*wh,ow*oh))>.4:continue
                                protected.append([max(0,math.floor(ox)),max(0,math.floor(oy)),
                                                  min(rotated.width,math.ceil(ox+ow)),min(rotated.height,math.ceil(oy+oh))])
                            rewrite_candidates.append({'text':str(word.get('text','')),
                                'source_confidence':word.get('confidence'),
                                'word_box':[wx,wy,wx+ww,wy+wh],'blur_box':candidate,
                                'rotated_blur_box':rotated_blur_box,
                                'context':_nearby_rewrite_context(word,words,1,0),
                                'line_height':_rewrite_line_height(word,words,1,0),
                                'protected_boxes':protected,
                                'style_neighbors':_rewrite_style_neighbors(word,words,1,0),
                                'punctuation_hint':_rewrite_punctuation_hint(word,words,1,0),
                                'colour_variant':None,
                                'rotation':{'window':[x,y,win_w,win_h],'border':border,
                                            'angle':angle,'scan_size':[rotated.width,rotated.height]}})
                        except (KeyError,ValueError,TypeError,OverflowError):
                            pass
    return all_matches


def _rotated_text_fallback(image: Image.Image, rewrite_candidates: list | None = None, *, clean_boxes=()) -> list[dict]:
    """Search at bounded resolution, mapping only the blur mask back to source."""
    width, height = image.size
    if max(width, height) <= 1200:
        return _rotated_text_fallback_small(image, rewrite_candidates=rewrite_candidates,clean_boxes=clean_boxes)
    result = []
    original_alpha = image.getchannel('A')
    for target in (1200, 512):
        ratio = target / max(width, height)
        size = (max(1, round(width * ratio)), max(1, round(height * ratio)))
        work = image.resize(size, Image.Resampling.LANCZOS)
        changed = Image.new('L', size)
        scaled_candidates=[] if rewrite_candidates is not None else None
        scaled_clean=[(l*size[0]/width,t*size[1]/height,r*size[0]/width,b*size[1]/height) for l,t,r,b in clean_boxes]
        found = _rotated_text_fallback_small(work, changed, rewrite_candidates=scaled_candidates,clean_boxes=scaled_clean)
        if not found or not changed.getbbox():
            continue
        mask = changed.resize(image.size, Image.Resampling.NEAREST)
        image.paste(work.resize(image.size, Image.Resampling.LANCZOS), (0, 0), mask)
        image.putalpha(original_alpha)
        fx, fy = size[0] / width, size[1] / height
        def source_box(box):
            return [max(0, math.floor(box[0] / fx)), max(0, math.floor(box[1] / fy)),
                    min(width, math.ceil(box[2] / fx)), min(height, math.ceil(box[3] / fy))]
        result.extend(dict(item, box=source_box(item['box']),
                           boxes=[source_box(box) for box in item['boxes']]) for item in found)
        if rewrite_candidates is not None:
            for item in scaled_candidates:
                full=source_box(item['blur_box'])
                if any(max(0,min(full[2],c['blur_box'][2])-max(full[0],c['blur_box'][0]))*max(0,min(full[3],c['blur_box'][3])-max(full[1],c['blur_box'][1])) >= .4*max(1,(full[2]-full[0])*(full[3]-full[1])) for c in rewrite_candidates if 'blur_box' in c):continue
                rewrite_candidates.append(dict(item,blur_box=full,rotation=dict(item['rotation'],working_size=list(size))))
    return result


def _nearby_rewrite_context(target, words, scale, pad):
    """Recover a small local caption without inserting overlapping OCR copies."""
    tokens = re.findall(r'[А-Яа-яЁёA-Za-z0-9]+',str(target.get('text','')))
    if len(tokens) != 1 or not re.search(r'[А-Яа-яЁё]',tokens[0]):
        return str(target.get('text','')).strip()
    target_text=normalize_token(tokens[0]) if re.search(r'[A-Za-z0-9]',tokens[0]) else tokens[0]
    x,y,w,h=(float(target[k]) for k in ('x','y','width','height'))
    items=[{'text':target_text,'box':(x,y,x+w,y+h),'confidence':2.0,'target':True}]
    for raw in words:
        try:
            rx=(float(raw['x'])-pad)/scale; ry=(float(raw['y'])-pad)/scale
            rw=float(raw['width'])/scale; rh=float(raw['height'])/scale
            text=str(raw.get('text','')).strip()
        except (KeyError,ValueError,TypeError):
            continue
        found=re.findall(r'[А-Яа-яЁё]+',text)
        if not found or len(text)>80 or rw<=0 or rh<=0 or re.search(r'[A-Za-z]', text):
            continue
        dx=max(0,max(rx,x)-min(rx+rw,x+w));dy=max(0,max(ry,y)-min(ry+rh,y+h))
        if dx>max(w*1.5,h*3) or dy>h*2.8:
            continue
        box=(rx,ry,rx+rw,ry+rh)
        overlap=lambda a,b:max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))/max(1,min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])))
        overlaps=[it for it in items if overlap(box,it['box'])>.4]
        text=' '.join(found)
        confidence=float(raw.get('confidence',0) or 0)
        if overlaps:
            if not any(it['target'] for it in overlaps) and confidence>max(it['confidence'] for it in overlaps):
                for it in overlaps:items.remove(it)
                items.append({'text':text,'box':box,'confidence':confidence,'target':False})
        else:
            items.append({'text':text,'box':box,'confidence':confidence,'target':False})
    items.sort(key=lambda it:((it['box'][1]+it['box'][3])/2,it['box'][0]))
    lines=[]
    for item in items:
        cy=(item['box'][1]+item['box'][3])/2
        def same_line(line):
            for previous in line['items']:
                a,b=item['box'],previous['box']
                vertical=max(0,min(a[3],b[3])-max(a[1],b[1]))
                if vertical>=.4*min(a[3]-a[1],b[3]-b[1]):return True
            return abs(cy-line['cy'])<max(2,h*.6)
        line=next((line for line in lines if same_line(line)),None)
        if line is None:
            line={'cy':cy,'items':[]};lines.append(line)
        line['items'].append(item)
    output=[]
    for line in sorted(lines,key=lambda line:line['cy']):
        output.extend(it['text'] for it in sorted(line['items'],key=lambda it:it['box'][0]))
    return ' '.join(output)[:500]


@lru_cache(maxsize=1)
def _rewrite_context_dictionary():
    from censor_rewrite import _morph
    return _morph()


def _refine_local_context(image, target, words, scale, pad, context):
    """Re-read an unknown immediately preceding word without changing others."""
    try:
        target_text=str(target.get('text','')).strip('.,!?…:;«»"')
        if not re.fullmatch(r'[А-Яа-яЁё]+',target_text):return context
        x,y,w,h=(float(target[k]) for k in ('x','y','width','height'))
        candidates=[]
        for raw in words:
            text=str(raw.get('text','')).strip('.,!?…:;«»"')
            if not re.fullmatch(r'[А-Яа-яЁё]{2,20}',text):continue
            rx=(float(raw['x'])-pad)/scale;ry=(float(raw['y'])-pad)/scale
            rw=float(raw['width'])/scale;rh=float(raw['height'])/scale
            if rw<=0 or rh<=0 or rx+rw>x:continue
            overlap=max(0,min(y+h,ry+rh)-max(y,ry))
            if overlap<.35*min(h,rh) or x-(rx+rw)>max(h,rh):continue
            candidates.append((rx+rw,text,(rx,ry,rx+rw,ry+rh)))
        if not candidates:return context
        _,old,old_box=max(candidates,key=lambda item:item[0])
        tokens=list(re.finditer(r'[А-Яа-яЁё]+',context))
        positions=[i for i,t in enumerate(tokens) if t.group().casefold()==target_text.casefold()]
        if len(positions)!=1 or positions[0]==0:return context
        prior=tokens[positions[0]-1]
        if prior.group().casefold()!=old.casefold():return context
        morph=_rewrite_context_dictionary()
        if morph.word_is_known(old.casefold()):return context
        margin_x=max(4,min(14,math.ceil(h*.3)));margin_y=max(4,min(8,math.ceil(h*.12)))
        crop_box=(max(0,math.floor(old_box[0])-margin_x),max(0,math.floor(min(y,old_box[1]))-margin_y),
                  min(image.width,math.ceil(x+w)+margin_x),min(image.height,math.ceil(max(y+h,old_box[3]))+margin_y))
        if crop_box[2]<=crop_box[0] or crop_box[3]<=crop_box[1]:return context
        rgba=image.crop(crop_box).convert('RGBA');flat=Image.new('RGB',rgba.size,'white');flat.paste(rgba,mask=rgba.getchannel('A'))
        import numpy as np
        gray=np.asarray(flat.convert('L'));factor=3;border=48
        def box_overlap(a,b):
            intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
            return intersection/max(1,min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])))
        for threshold in (175,145,195):
            ink=Image.fromarray((gray<threshold).astype('uint8')*255)
            ink=ink.resize((ink.width*factor,ink.height*factor),Image.Resampling.NEAREST)
            read=tesseract_ocr(ImageOps.expand(ink,border=border,fill='white'),psm='7',glyphs_if_profanity=True)
            mapped=[]
            for item in read:
                text=str(item.get('text','')).strip('.,!?…:;«»"')
                if not re.fullmatch(r'[А-Яа-яЁё]+',text):continue
                rx=crop_box[0]+(float(item['x'])-border)/factor;ry=crop_box[1]+(float(item['y'])-border)/factor
                rw=float(item['width'])/factor;rh=float(item['height'])/factor
                mapped.append((text,(rx,ry,rx+rw,ry+rh)))
            confirmed=[item for item in mapped if item[0].casefold()==target_text.casefold() and box_overlap(item[1],(x,y,x+w,y+h))>=.35]
            if len(confirmed)!=1:continue
            options=[text for text,box in mapped if box_overlap(box,old_box)>=.5 and len(text)==len(old)
                     and sum(a!=b for a,b in zip(text.casefold(),old.casefold()))==1
                     and morph.word_is_known(text.casefold())]
            if len(options)!=1:continue
            replacement=options[0].upper() if old.isupper() else options[0].lower() if old.islower() else options[0].capitalize()
            return context[:prior.start()]+replacement+context[prior.end():]
    except (ImportError,RuntimeError,ValueError,TypeError,KeyError,OSError,subprocess.SubprocessError):
        pass
    return context


def _refine_edge_rewrite_candidate(image, candidate):
    """Re-read a detected edge word; never create a new profanity detection."""
    try:
        if candidate.get('rotation'):return candidate
        x1,y1,x2,y2=map(float,candidate['word_box']);h=y2-y1;w=x2-x1
        if w<=0 or h<=0 or not (0<=x1<x2<=image.width and 0<=y1<y2<=image.height):return candidate
        if min(y1,image.height-y2)>max(6,h*.2):return candidate
        old=str(candidate.get('text',''));spans=profanity_spans(old)
        if len(spans)!=1:return candidate
        start,end=spans[0];fragment=old[start:end]
        clean=lambda s:re.sub(r'[^а-яё]','',s.casefold()).replace('ё','е').replace('й','и')
        def distance_at_most_one(a,b):
            if abs(len(a)-len(b))>1:return False
            if len(a)==len(b):return sum(x!=y for x,y in zip(a,b))<=1
            if len(a)>len(b):a,b=b,a
            return any(a==b[:i]+b[i+1:] for i in range(len(b)))
        margin=max(12,min(40,math.ceil(h*.65)))
        box=(max(0,math.floor(x1)-margin),max(0,math.floor(y1)-margin),
             min(image.width,math.ceil(x2)+margin),min(image.height,math.ceil(y2)+margin))
        if w>image.width*.75:box=(0,box[1],image.width,box[3])
        rgba=image.crop(box).convert('RGBA')
        import numpy as np
        if np.mean(np.asarray(rgba.getchannel('A'))>240)<.95:return candidate
        flat=Image.new('RGB',rgba.size,'white');flat.paste(rgba,mask=rgba.getchannel('A'))
        gray=np.asarray(flat.convert('L'));factor=3;border=48
        for threshold in (215,220,235):
            binary=Image.fromarray((gray<threshold).astype('uint8')*255)
            binary=binary.resize((binary.width*factor,binary.height*factor),Image.Resampling.NEAREST)
            read=tesseract_ocr(ImageOps.expand(binary,border=border,fill='white'),psm='7',glyphs_if_profanity=True)
            mapped=[]
            for item in read:
                text=str(item.get('text','')).strip('.,!?…:;«»"')
                if not re.fullmatch(r'[А-Яа-яЁё]+',text):continue
                rx=box[0]+(float(item['x'])-border)/factor;ry=box[1]+(float(item['y'])-border)/factor
                rw=float(item['width'])/factor;rh=float(item['height'])/factor
                if rw<=0 or rh<=0:continue
                b=[max(0,rx),max(0,ry),min(image.width,rx+rw),min(image.height,ry+rh)]
                if b[2]<=b[0] or b[3]<=b[1]:continue
                mapped.append((text,b))
            found=[]
            for text,b in mapped:
                if not is_profanity(text) or not distance_at_most_one(clean(fragment),clean(text)):continue
                overlap=max(0,min(x2,b[2])-max(x1,b[0]))*max(0,min(y2,b[3])-max(y1,b[1]))
                if overlap/max(1,(b[2]-b[0])*(b[3]-b[1]))>=.65:found.append((text,b))
            if len(found)!=1:continue
            text,target_box=found[0];line=[]
            for word,b in mapped:
                overlap=max(0,min(target_box[3],b[3])-max(target_box[1],b[1]))
                gap=max(0,max(target_box[0],b[0])-min(target_box[2],b[2]))
                if overlap>=.35*min(target_box[3]-target_box[1],b[3]-b[1]) and gap<=max(h*2,20):line.append((word,b))
            line.sort(key=lambda item:item[1][0])
            if sum(word==text and b==target_box for word,b in line)!=1:continue
            old_context=str(candidate.get('context',''))
            if len(re.findall(re.escape(old),old_context,re.I))!=1:continue
            line_context=' '.join(word for word,_ in line)
            context=re.sub(re.escape(old),lambda _:line_context,old_context,count=1,flags=re.I)
            protected=list(candidate.get('protected_boxes',[]))
            for word,b in line:
                if b==target_box or is_profanity(word):continue
                neighbour=[math.floor(b[0]),math.floor(b[1]),math.ceil(b[2]),math.ceil(b[3])]
                if neighbour not in protected:protected.append(neighbour)
            return dict(candidate,text=text,word_box=target_box,context=context,protected_boxes=protected)
    except (ValueError,TypeError,KeyError,OSError,OverflowError,RuntimeError,subprocess.SubprocessError):
        pass
    return candidate


def _rewrite_line_height(target, words, scale, pad):
    """Estimate shared text size from nearby words on the same line."""
    x,y,w,h=(float(target[k]) for k in ('x','y','width','height'))
    heights=[h]
    for raw in words:
        try:
            rx=(float(raw['x'])-pad)/scale;ry=(float(raw['y'])-pad)/scale
            rw=float(raw['width'])/scale;rh=float(raw['height'])/scale
        except (KeyError,TypeError,ValueError):
            continue
        if not re.search(r'[А-Яа-яЁё]',str(raw.get('text',''))):continue
        gap=max(0,max(rx,x)-min(rx+rw,x+w))
        if abs((ry+rh/2)-(y+h/2))<=max(h,rh)*.55 and gap<=max(w*1.5,h*4) and .65*h<=rh<=1.45*h:
            heights.append(rh)
    return min(h*1.45,max(heights))


def _rewrite_protected_boxes(target, words, scale, pad, include_adjacent=False):
    """Keep clearly separate neighbouring OCR words outside edit regions."""
    x,y,w,h=(float(target[k]) for k in ('x','y','width','height'))
    boxes=[]
    for raw in words:
        text=str(raw.get('text','')).strip('.,!?…:;«»\"')
        if not re.fullmatch(r'[А-Яа-яЁё]{2,}',text) or is_profanity(text):continue
        try:
            rx=(float(raw['x'])-pad)/scale;ry=(float(raw['y'])-pad)/scale
            rw=float(raw['width'])/scale;rh=float(raw['height'])/scale
        except (KeyError,TypeError,ValueError):continue
        if rw<=0 or rh<=0:continue
        if not include_adjacent and abs((ry+rh/2)-(y+h/2))>max(h,rh)*.6:continue
        if not include_adjacent and min(rx+rw,x+w)>max(rx,x):continue
        xgap=max(0,max(rx,x)-min(rx+rw,x+w))
        ygap=max(0,max(ry,y)-min(ry+rh,y+h))
        overlap=max(0,min(rx+rw,x+w)-max(rx,x))*max(0,min(ry+rh,y+h)-max(ry,y))
        if overlap/max(1,min(w*h,rw*rh))>.4:continue
        if xgap>max(w,h*5) or ygap>max(h,rh)*1.3:continue
        box=[max(0,math.floor(rx)),max(0,math.floor(ry)),math.ceil(rx+rw),math.ceil(ry+rh)]
        if box not in boxes:boxes.append(box)
    return boxes


def _rewrite_style_neighbors(target, words, scale, pad):
    """Same-line readable text is evidence for the typography of a replacement."""
    x,y,w,h=(float(target[k]) for k in ('x','y','width','height'))
    neighbors=[]; adjacent=[]
    for raw in words:
        text=str(raw.get('text','')).strip('.,!?…:;«»"')
        if not re.fullmatch(r'[А-Яа-яЁё]{2,30}',text) or is_profanity(text):continue
        try:
            rx=(float(raw['x'])-pad)/scale;ry=(float(raw['y'])-pad)/scale
            rw=float(raw['width'])/scale;rh=float(raw['height'])/scale
        except (KeyError,ValueError,TypeError):continue
        if rw<=0 or not .55*h<=rh<=1.8*h:continue
        box=[max(0,math.floor(rx)),max(0,math.floor(ry)),math.ceil(rx+rw),math.ceil(ry+rh)]
        horizontal_overlap=max(0,min(rx+rw,x+w)-max(rx,x))
        if abs((ry+rh/2)-(y+h/2))<=max(h,rh)*.55:
            if horizontal_overlap>0:continue
            gap=max(0,max(rx,x)-min(rx+rw,x+w))
            if gap<=max(w,h*4):
                neighbors.append((gap,-len(text),{'text':text,'box':box,'relation':'same_line'}))
        else:
            vertical_gap=max(0,max(ry,y)-min(ry+rh,y+h))
            if (.65*h<=rh<=1.45*h and vertical_gap>0 and vertical_gap<=h*1.6
                    and horizontal_overlap>=.25*min(w,rw)):
                adjacent.append((vertical_gap,-len(text),{'text':text,'box':box,'relation':'adjacent_line'}))
    selected=[]
    # A two-letter neighbour alone offers little information about typeface;
    # supplement it with a readable caption on the adjacent line.
    style_pool=sorted(neighbors,key=lambda item:item[:2])
    if not any(len(item[2]['text'])>=3 for item in neighbors):
        style_pool.extend(sorted(adjacent,key=lambda item:item[:2]))
    for _,_,item in style_pool:
        b=item['box']
        if any(max(b[0],v['box'][0])<min(b[2],v['box'][2]) and
               max(b[1],v['box'][1])<min(b[3],v['box'][3]) for v in selected):continue
        selected.append(item)
        if len(selected)>=3:break
    return selected


def _rewrite_punctuation_hint(target, words, scale, pad):
    """Use a same-line alternate OCR read to retain clear terminal punctuation."""
    x,y,w,h=(float(target[k]) for k in ('x','y','width','height'))
    if str(target.get('text','')).rstrip().endswith(','):
        for raw in words:
            if not re.fullmatch(r'[А-Яа-яЁё]{2,}',str(raw.get('text','')).strip('.,!?…:;')):continue
            try:
                rx=(float(raw['x'])-pad)/scale;ry=(float(raw['y'])-pad)/scale
                rh=float(raw['height'])/scale
            except (TypeError,ValueError,KeyError):continue
            if x+w-2<=rx<=x+w+max(h*4,w) and abs((ry+rh/2)-(y+h/2))<=max(h,rh)*.6:
                return ','
    for raw in words:
        text=str(raw.get('text','')).strip()
        match=re.search(r'[!?]$',text)
        if not match:continue
        try:
            rx=(float(raw['x'])-pad)/scale;ry=(float(raw['y'])-pad)/scale
            rw=float(raw['width'])/scale;rh=float(raw['height'])/scale
        except (KeyError,ValueError,TypeError):continue
        if rw<=0 or rh<=0 or abs((ry+rh/2)-(y+h/2))>max(h,rh)*.6:continue
        overlap=max(0,min(rx+rw,x+w)-max(rx,x))
        if overlap<min(w,rw)*.3:continue
        if abs((rx+rw)-(x+w))>max(12,h*.8):continue
        return match.group()
    return ''


def censor_image(source: str | Path, destination: str | Path, ocr=None, *, cloud_vision=False, cloud_allowed=None, collect_rewrite=False, line_aware=False) -> dict:
    if line_aware and ocr is None and not collect_rewrite:
        try:
            from line_image_pipeline import process_line_image
        except ImportError:
            pass
        else:
            report=process_line_image(source,destination,cloud_vision=cloud_vision,
                                      cloud_allowed=cloud_allowed,replace_words=False)
            if report is not None:return report
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError('Output must differ from the original image.')
    if destination.exists():
        raise FileExistsError('Output already exists; choose a different name.')
    if destination.suffix.lower() not in {'.png', '.webp'}:
        raise ValueError('Output must be PNG or WebP.')
    with Image.open(source) as image:
        if getattr(image, 'n_frames', 1) != 1:
            raise ValueError('Animated images are not supported; no frames were changed.')
        original = ImageOps.exif_transpose(image).convert('RGBA')

    width, height = original.size
    scale = max(1, min(3, 4000 // max(width, height)))
    pad = 24 * scale
    preview = Image.new('RGB', (width * scale + 2 * pad, height * scale + 2 * pad), 'white')
    enlarged = original.resize((width * scale, height * scale), Image.Resampling.LANCZOS)
    preview.paste(enlarged, (pad, pad), enlarged.getchannel('A'))
    ocr_passes={'raw_line_recovered':0,'accurate':'not_applicable','accurate_recovered':0}
    if ocr is None:
        tess = [_correct_tesseract_word(w) for w in tesseract_ocr(original)]
        for word in tess:
            word.update(x=word['x'] * scale + pad, y=word['y'] * scale + pad,
                        width=word['width'] * scale, height=word['height'] * scale)
        easy = easy_ocr(preview)
        # Prefer glyph-aware Tesseract boxes when both engines detect the same text.
        def overlaps(a,b):
            ax,ay,aw,ah=a['x'],a['y'],a['width'],a['height']
            bx,by,bw,bh=b['x'],b['y'],b['width'],b['height']
            area=max(0,min(ax+aw,bx+bw)-max(ax,bx))*max(0,min(ay+ah,by+bh)-max(ay,by))
            return area / max(1,min(aw*ah,bw*bh)) > 0.4
        # Re-read likely text lines when the primary OCR is uncertain. Small
        # margins avoid merging adjacent lines; a compressed horizontal scale
        # helps stretched lettering. Deduplicate against already detected words.
        refined=[]
        raw_line_words=[]
        raw_line_matches=[]
        candidates = [line for line in easy if len(str(line.get('text','')).strip()) >= 3
                      and (len(str(line.get('text','')).split()) >= 2 or
                           float(line.get('confidence', 1)) < .65 or
                           (re.search(r'[А-Яа-яЁё]',str(line.get('text',''))) and
                            re.search(r'[A-Za-z]',str(line.get('text','')))))]
        # A tiny OCR string occupying a wide box can mean several letters
        # were dropped entirely, even when EasyOCR detected the same region.
        short_tess = [word for word in tess if len(str(word.get('text','')).strip()) <= 2
                      and word['width'] >= 20*scale and word['height'] >= 12*scale
                      and word['width'] >= word['height']*1.5]
        candidates.extend(short_tess[:6])
        for line in candidates[:18]:
            x=(float(line['x'])-pad)/scale; y=(float(line['y'])-pad)/scale
            w=float(line['width'])/scale; h=float(line['height'])/scale
            margin=max(4, min(8, int(h*.16)))
            x1=max(0,int(x)-margin);y1=max(0,int(y)-margin)
            x2=min(width,math.ceil(x+w)+margin);y2=min(height,math.ceil(y+h)+margin)
            # OCR boxes often clip edge-hugging lettering. Include the image
            # edge when a detected line nearly spans its full width.
            if w > width*.65 and x1 < width*.12: x1=0
            if w > width*.65 and width-x2 < width*.12: x2=width
            if x2<=x1 or y2<=y1:continue
            # Raw-line segmentation also reads connected and decorative
            # scripts that the usual line segmentation can misinterpret. Give
            # swashes and ascenders extra room so they aren't clipped.
            for sx,sy,psm in ((2,2,'7'),(1,2,'7'),(.5,2,'7'),(2,2,'13')):
                extra=max(0,min(24,max(8,int(h*.25)))-margin) if psm=='13' else 0
                cx1=max(0,x1-extra);cy1=max(0,y1-extra)
                cx2=min(width,x2+extra);cy2=min(height,y2+extra)
                crop=Image.new('RGB',(cx2-cx1,cy2-cy1),'white')
                rgba=original.crop((cx1,cy1,cx2,cy2))
                crop.paste(rgba,(0,0),rgba.getchannel('A'))
                sample=crop.resize((max(1,round(crop.width*sx)),max(1,round(crop.height*sy))),Image.Resampling.LANCZOS)
                factor_x=sample.width/crop.width;factor_y=sample.height/crop.height
                mapped=[]
                for found in tesseract_ocr(sample,psm=psm):
                    found=_correct_tesseract_word(found)
                    if psm=='13':
                        text=str(found.get('text',''))
                        trimmed=text.lstrip("_`~")
                        if trimmed!=text and re.fullmatch(r'[А-Яа-яЁё]+',trimmed) and is_profanity(trimmed):
                            found=dict(found,text=trimmed,ocr_text=text)
                            found.pop('glyphs',None)
                        else:
                            found=dict(found)
                        found=_tighten_raw_line_word(sample,found)
                    for glyph in found.get('glyphs',[]):
                        for key in ('left','right'):glyph[key]=cx1+glyph[key]/factor_x
                        for key in ('top','bottom'):glyph[key]=cy1+glyph[key]/factor_y
                    found.update(x=(cx1+found['x']/factor_x)*scale+pad,
                        y=(cy1+found['y']/factor_y)*scale+pad,
                        width=found['width']/factor_x*scale,height=found['height']/factor_y*scale)
                    mapped.append(found)
                added=[]
                for found in mapped:
                    if not is_profanity(found.get('text','')):continue
                    if not any(is_profanity(other.get('text','')) and overlaps(found,other) for other in tess+refined):
                        refined.append(found);added.append(found)
                if psm=='13' and collect_rewrite:
                    # Preserve the successful line's independent word boxes
                    # and text for contextual rewriting and style matching.
                    context_words=[{'text':str(item['text']),
                        'x':(item['x']-pad)/scale,'y':(item['y']-pad)/scale,
                        'width':item['width']/scale,'height':item['height']/scale}
                        for item in mapped if re.fullmatch(r'[А-Яа-яЁё]{2,30}',str(item.get('text','')))]
                    for found in added:
                        found['_context_words']=context_words
                    raw_line_matches.extend(added)
                    for found in mapped:
                        if not re.fullmatch(r'[А-Яа-яЁё]{2,30}',str(found.get('text',''))) or is_profanity(found['text']):continue
                        if not any(overlaps(found,other) for other in raw_line_words):
                            raw_line_words.append(found)
                if psm=='13':ocr_passes['raw_line_recovered']+=len(added)
        for target in raw_line_matches:
            for found in raw_line_words:
                xgap=max(0,max(target['x'],found['x'])-min(target['x']+target['width'],found['x']+found['width']))
                ygap=max(0,max(target['y'],found['y'])-min(target['y']+target['height'],found['y']+found['height']))
                if xgap>max(target['width'],found['width'])*.4 or ygap>max(target['height'],found['height'])*1.25:continue
                item={'text':found['text'],'x':(found['x']-pad)/scale,'y':(found['y']-pad)/scale,
                      'width':found['width']/scale,'height':found['height']/scale}
                if item not in target['_context_words']:target['_context_words'].append(item)
                if not any(overlaps(found,other) for other in refined):refined.append(found)
        # Separate saturated foreground colours from outlines/backgrounds. This
        # is deliberately independent of the word or sticker identity: colour
        # windows overlap so lettering spanning a hue boundary is still read.
        # Run on bounded-resolution masks; map all geometry back to source.
        import numpy as np
        factor = min(1.0, 1600 / max(width, height))
        colour_size = (max(1, round(width * factor)), max(1, round(height * factor)))
        colour_im = original.resize(colour_size, Image.Resampling.LANCZOS)
        factor_x, factor_y = colour_size[0] / width, colour_size[1] / height
        rgba = np.asarray(colour_im)
        hsv = np.asarray(colour_im.convert('HSV'))
        luminance = np.asarray(colour_im.convert('L'))
        colour_pad = 48
        # Bright, nearly white lettering is poorly served by hue masks; include
        # two luminance isolations for outlined text on textured backgrounds.
        for variant in list(range(0, 252, 21)) + ['light220', 'light240']:
            if isinstance(variant, str):
                foreground = (luminance >= int(variant[5:])) & (rgba[:, :, 3] > 100)
            else:
                distance = (hsv[:, :, 0].astype(np.int16) - variant) % 256
                foreground = ((distance < 43) & (hsv[:, :, 1] > 100) &
                              (hsv[:, :, 2] > 110) & (rgba[:, :, 3] > 100))
            if np.count_nonzero(foreground) < 30:
                continue
            mask = Image.fromarray((~foreground).astype(np.uint8) * 255)
            mask = ImageOps.expand(mask, border=colour_pad, fill='white')
            colour_words = tesseract_ocr(mask, psm='11')
            # Keep source-relative neighbours from the same colour-isolated
            # read. They supply context for an optional local rewrite, without
            # changing the existing detection or blur behaviour.
            context_words = []
            if collect_rewrite and any(is_profanity(w.get('text', '')) for w in colour_words):
                for item in colour_words[:40]:
                    context_words.append({'text': str(item.get('text', ''))[:128],
                        'x': (item['x'] - colour_pad) / factor_x,
                        'y': (item['y'] - colour_pad) / factor_y,
                        'width': item['width'] / factor_x,
                        'height': item['height'] / factor_y})
            for found in colour_words:
                found = _correct_tesseract_word(found)
                if not is_profanity(found.get('text', '')):
                    continue
                for glyph in found.get('glyphs', []):
                    for key in ('left', 'right'):
                        glyph[key] = (glyph[key] - colour_pad) / factor_x
                    for key in ('top', 'bottom'):
                        glyph[key] = (glyph[key] - colour_pad) / factor_y
                found.update(x=((found['x'] - colour_pad) / factor_x) * scale + pad,
                             y=((found['y'] - colour_pad) / factor_y) * scale + pad,
                             width=found['width'] / factor_x * scale,
                             height=found['height'] / factor_y * scale)
                # A colour-isolated read can remove background shapes that
                # caused the first OCR to hallucinate trailing characters.
                # Prefer it only for nearly identical, mostly overlapping
                # words with a modestly tighter box; retain dissimilar/short
                # partial reads to avoid dropping a real compound ending.
                found['_colour_isolated'] = True
                if collect_rewrite:
                    found['_colour_variant'] = variant
                    found['_context_words'] = context_words
                duplicates = [other for other in tess + refined
                              if is_profanity(other.get('text', '')) and overlaps(found, other)]
                ftext = str(found.get('text', '')).strip('.,!?').casefold()
                for other in duplicates:
                    otext = str(other.get('text', '')).strip('.,!?').casefold()
                    if (otext.startswith(ftext) and 0 < len(otext)-len(ftext) <= 2
                            and found['width'] >= other['width'] * .75
                            and found['height'] >= other['height'] * .75
                            and found['width'] < other['width']):
                        if other in tess: tess.remove(other)
                        if other in refined: refined.remove(other)
                if not any(is_profanity(other.get('text', '')) and overlaps(found, other)
                           for other in tess + refined):
                    refined.append(found)
        # Even high-confidence recognition can misread colourful outlined text.
        # Re-read single detected lines with a word-oriented OCR mode. Trimming
        # a little vertical padding avoids feeding adjacent lines into that mode.
        # A second resampling helps the detector separate stacked, outlined lines.
        alternate = Image.new('RGB', preview.size, 'white')
        alternate_image = original.resize((width * scale, height * scale), Image.Resampling.BICUBIC)
        alternate.paste(alternate_image, (pad, pad), alternate_image.getchannel('A'))
        alternate_easy = easy_ocr(alternate)
        single_lines = [(line, group) for group in (easy, alternate_easy) for line in group
                        if len(str(line.get('text','')).strip()) >= 4
                        and len(str(line.get('text','')).split()) == 1]
        for line, group in single_lines[:12]:
            # A word-sized rectangular blur would cover overlapping neighbours.
            # Leave such ambiguous regions for a safer future refinement.
            if any(other is not line and overlaps(line, other) for other in group):
                continue
            x=(float(line['x'])-pad)/scale; y=(float(line['y'])-pad)/scale
            w=float(line['width'])/scale; h=float(line['height'])/scale
            x1=max(0,int(x)-max(4,int(h*.12)))
            x2=min(width,math.ceil(x+w)+max(4,math.ceil(h*.25)))
            y1=max(0,int(y+h*.10)); y2=min(height,math.ceil(y+h*.90))
            if x2<=x1 or y2<=y1: continue
            crop=Image.new('RGB',(x2-x1,y2-y1),'white')
            rgba=original.crop((x1,y1,x2,y2))
            crop.paste(rgba,(0,0),rgba.getchannel('A'))
            # Bound memory and runtime for very large source images.
            ratio=min(4.0,1600/max(crop.size))
            sample=crop.resize((max(1,round(crop.width*ratio)),
                                max(1,round(crop.height*ratio))),Image.Resampling.LANCZOS)
            factor_x=sample.width/crop.width;factor_y=sample.height/crop.height
            for found in tesseract_ocr(sample,psm='8'):
                found=_correct_tesseract_word(found)
                if not is_profanity(found.get('text','')): continue
                for glyph in found.get('glyphs',[]):
                    for key in ('left','right'): glyph[key]=x1+glyph[key]/factor_x
                    for key in ('top','bottom'): glyph[key]=y1+glyph[key]/factor_y
                found.update(x=(x1+found['x']/factor_x)*scale+pad,
                    y=(y1+found['y']/factor_y)*scale+pad,
                    width=found['width']/factor_x*scale,height=found['height']/factor_y*scale)
                # Keep a nearly identical colour-isolated read when the
                # alternative merely adds a short, wider trailing fragment.
                ftext = str(found.get('text', '')).strip('.,!?').casefold()
                if any(other.get('_colour_isolated') and overlaps(found, other)
                       and ftext.startswith(str(other.get('text', '')).strip('.,!?').casefold())
                       and 0 < len(ftext)-len(str(other.get('text', '')).strip('.,!?')) <= 2
                       and other['width'] >= found['width'] * .75
                       and other['width'] < found['width']
                       for other in tess + refined):
                    continue
                # A word-sized reread can supersede a fragment; retaining the
                # fragment would both miss characters and blur twice.
                for collection in (tess, refined):
                    collection[:]=[other for other in collection if not (
                        is_profanity(other.get('text','')) and overlaps(found,other)
                        and len(str(other.get('text','')).strip('.,!?')) <
                            len(str(found.get('text','')).strip('.,!?')))]
                if not any(is_profanity(other.get('text','')) and overlaps(found,other) for other in tess+refined):
                    refined.append(found)
        # A slower, independent Russian trained-data model can recover a
        # word missed by the fast engine. Run it only on a clean result or
        # a detected but morphologically unreadable word.
        best_path=_accurate_tesseract_dir()
        ocr_passes['accurate']='unavailable' if best_path is None else 'skipped'
        if best_path is not None:
            try:
                morph=_rewrite_context_dictionary()
                from rewrite_policy import _recognized_profane_word,_contextual_fallback
                def known(word):
                    token=str(word.get('text','')).strip('.,!?…:;«»"_`')
                    if not re.fullmatch(r'[А-Яа-яЁё]+',token):return False
                    token=token.casefold()
                    # The normal Russian dictionary intentionally excludes
                    # many obscenities. Reuse the production lexical and
                    # morphology rules instead of treating them as OCR noise.
                    if is_profanity(token):
                        return _recognized_profane_word(token,morph) or bool(_contextual_fallback(token,token,0,morph))
                    return morph.word_is_known(token)
                seen=[word for word in tess+refined+easy if is_profanity(word.get('text',''))]
                if not seen or any(not known(word) for word in seen):
                    ratio=min(2.,1280/max(width,height))
                    sample_size=(max(1,round(width*ratio)),max(1,round(height*ratio)))
                    sample=Image.new('RGB',sample_size,'white')
                    rgba=original.resize(sample_size,Image.Resampling.LANCZOS)
                    sample.paste(rgba,mask=rgba.getchannel('A'))
                    sx,sy=sample.width/width,sample.height/height
                    accurate=tesseract_ocr(sample,'11',glyphs_if_profanity=True,tessdata_dir=best_path)
                    ocr_passes['accurate']='complete'
                    context_words=[{'text':item['text'],'x':item['x']/sx,'y':item['y']/sy,
                                    'width':item['width']/sx,'height':item['height']/sy} for item in accurate]
                    for found in accurate:
                        if not is_profanity(found.get('text','')) or found.get('confidence',0)<.60:continue
                        for glyph in found.get('glyphs',[]):
                            for key in ('left','right'):glyph[key]/=sx
                            for key in ('top','bottom'):glyph[key]/=sy
                        found.update(x=found['x']/sx*scale+pad,y=found['y']/sy*scale+pad,
                                     width=found['width']/sx*scale,height=found['height']/sy*scale)
                        duplicate=[word for word in tess+refined if is_profanity(word.get('text','')) and overlaps(found,word)]
                        if duplicate:
                            if not known(found) or any(known(word) or found['width']<word['width']*.75 for word in duplicate):continue
                            for collection in (tess,refined):
                                collection[:]=[word for word in collection if word not in duplicate]
                        elif any(known(word) and not is_profanity(word.get('text','')) and word.get('confidence',0)>.85 and overlaps(found,word) for word in tess):
                            continue
                        if collect_rewrite:found['_context_words']=context_words
                        refined.append(found)
                        ocr_passes['accurate_recovered']+=1
            except (OSError,ValueError,TypeError,RuntimeError,ImportError,subprocess.SubprocessError):
                # The fast local route remains available if the optional
                # model cannot be used; it already completed above.
                ocr_passes['accurate']='failed'
        strong=tess+refined
        words = strong + [word for word in easy if not (is_profanity(word.get('text','')) and
                    any(is_profanity(other.get('text','')) and overlaps(word,other) for other in strong))]
    else:
        words = ocr(preview)
    cloud_meta=None
    if cloud_vision:
        # Opt-in only: the provider receives this image. Fail closed if its
        # response is unavailable or malformed, rather than silently claiming
        # that a second review was performed.
        if not callable(cloud_allowed):
            raise RuntimeError('Облачная проверка не разрешена; изображение не отправлено')
        from vision_image import review_image
        extra,cloud_meta=review_image(original,allowed=cloud_allowed)
        def overlaps_cloud(a,b):
            ax,ay,aw,ah=(float(a[k]) for k in ('x','y','width','height'))
            bx,by,bw,bh=(float(b[k]) for k in ('x','y','width','height'))
            area=max(0,min(ax+aw,bx+bw)-max(ax,bx))*max(0,min(ay+ah,by+bh)-max(ay,by))
            return area/max(1,min(aw*ah,bw*bh))>0.4
        words=list(words)
        for item in extra:
            cloud=dict(item,x=item['x']*scale+pad,y=item['y']*scale+pad,
                       width=item['width']*scale,height=item['height']*scale)
            matching=[w for w in words if is_profanity(w.get('text','')) and overlaps_cloud(w,cloud)]
            if matching and max(len(str(w.get('text',''))) for w in matching)>=len(cloud['text'])-1:
                continue
            words=[w for w in words if w not in matching]
            words.append(cloud)
    context_source = original.copy() if collect_rewrite else None
    matches = []
    rewrite_candidates = []
    for word in words:
        original_word = dict(word)
        original_word.update(x=(float(word['x'])-pad)/scale, y=(float(word['y'])-pad)/scale,
                             width=float(word['width'])/scale, height=float(word['height'])/scale)
        match=blur_detected(original, original_word)
        if match:
            matches.append(match)
            if collect_rewrite:
                x, y = float(original_word['x']), float(original_word['y'])
                w, h = float(original_word['width']), float(original_word['height'])
                neighbours = []
                for item in original_word.get('_context_words', []):
                    ix, iy = item['x'], item['y']
                    iw, ih = item['width'], item['height']
                    xgap = max(0, max(x, ix) - min(x+w, ix+iw))
                    ygap = max(0, max(y, iy) - min(y+h, iy+ih))
                    if xgap <= max(w, iw)*.4 and ygap <= max(h, ih)*1.25:
                        neighbours.append(item)
                neighbours.sort(key=lambda item: (round(item['y']/max(1,h)*2), item['x']))
                context = ' '.join(item['text'] for item in neighbours).strip()
                context = re.sub(r'-\s+', '-', context)
                if not context or context.casefold() == str(original_word.get('text','')).strip().casefold():
                    context = _nearby_rewrite_context(original_word, words, scale, pad)
                context = _refine_local_context(context_source, original_word, words, scale, pad, context)
                rewrite_candidate={'text': str(original_word.get('text', '')),
                    'source_confidence':original_word.get('confidence'),
                    'word_box': [x,y,x+w,y+h], 'blur_box': match['box'],
                    'context': context or str(original_word.get('text', '')),
                    'line_height': _rewrite_line_height(original_word, words, scale, pad),
                    'protected_boxes': _rewrite_protected_boxes(original_word, words, scale, pad),
                     'adjacent_boxes': _rewrite_protected_boxes(original_word, words, scale, pad, include_adjacent=True),
                     'style_neighbors': _rewrite_style_neighbors(original_word, words, scale, pad),
                    'punctuation_hint': _rewrite_punctuation_hint(original_word, words, scale, pad),
                    'colour_variant': original_word.get('_colour_variant')}
                rewrite_candidates.append(_refine_edge_rewrite_candidate(context_source,rewrite_candidate))
    if ocr is None:
        clean_boxes=[]
        try:
            morph=_rewrite_context_dictionary()
            for word in tess:
                text=str(word.get('text','')).strip('.,!?…:;«»"')
                if not re.fullmatch(r'[А-Яа-яЁё]{4,30}',text) or is_profanity(text) or not morph.word_is_known(text.casefold()):continue
                x,y=(word['x']-pad)/scale,(word['y']-pad)/scale
                clean_boxes.append((x,y,x+word['width']/scale,y+word['height']/scale))
        except (RuntimeError,ImportError,OSError):
            pass
        if collect_rewrite:
            matches.extend(_rotated_text_fallback(original, rewrite_candidates,clean_boxes=clean_boxes))
        else:
            matches.extend(_rotated_text_fallback(original,clean_boxes=clean_boxes))
    if destination.suffix.lower() == '.webp':
        original.save(destination, format='WEBP', lossless=True)
    else:
        original.save(destination, format='PNG')
    report = {'source': str(source), 'output': str(destination), 'recognized': [str(w.get('text', '')) for w in words], 'censored': matches,
              'ocr_passes':ocr_passes,
              'cloud_review':cloud_meta}
    if collect_rewrite:
        report['rewrite_candidates'] = rewrite_candidates
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description='Censor Russian profanity in a static image.')
    parser.add_argument('source')
    parser.add_argument('output')
    args = parser.parse_args()
    print(json.dumps(censor_image(args.source, args.output), ensure_ascii=False))


if __name__ == '__main__':
    main()
