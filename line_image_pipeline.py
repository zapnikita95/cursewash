"""Shared static-image rewrite route with whole-line and output validation."""
from __future__ import annotations

from difflib import SequenceMatcher
from pathlib import Path
from subprocess import SubprocessError
import os
import re
import tempfile
import time

import numpy as np
from PIL import Image, ImageOps

from line_ocr import recognize_lines, recognize_crop, normalize_profanity, LineOCRError, _known_word, _morphology
from line_semantic import plan_edits, apply_line_edits, mark_cross_line_idioms
from line_style import LinePlane, infer_style, render_span, expand_line_for_text, proportional_fallback_style
from russian_profanity import is_profanity
from image_censor import blur_detected, tesseract_ocr
from obscene_text import mark_obscene_lines, phrase_edits


def _key(text):
    return ''.join(char for char in text.casefold().replace('ё','е') if char.isalnum())


def _contains_profanity(text):
    return is_profanity(normalize_profanity(text))


def _overlap(a,b):
    if not a or not b:
        return 0.
    area=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return area/max(1,min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])))


def _additional_line(item, image, engine):
    l,t,w,h=(float(item[key]) for key in ('x','y','width','height'))
    box=[max(0,int(l)),max(0,int(t)),min(image.width,int(np.ceil(l+w))),
         min(image.height,int(np.ceil(t+h)))]
    if box[2]<=box[0] or box[3]<=box[1]:return None
    token=str(item['text'])
    word={'text':token,'normalized':normalize_profanity(token),'profane':True,
          'start':0,'end':len(token),'box':box,'confidence':item.get('confidence',.8),
          'geometry_complete':True}
    chars=[]
    glyphs=item.get('glyphs',[])
    if len(glyphs)==len(token):
        for index,(char,glyph) in enumerate(zip(token,glyphs)):
            bounds=[glyph['left'],glyph['top'],glyph['right'],glyph['bottom']]
            chars.append({'text':char,'start':index,'end':index+1,'box':bounds,'confidence':word['confidence']})
    line={'text':token,'box':box,'polygon':[[box[0],box[1]],[box[2],box[1]],
          [box[2],box[3]],[box[0],box[3]]],'words':[word],'chars':chars,
          'confidence':word['confidence'],'uncertain':True,'geometry_complete':True,'engine':engine}
    return line,word


_OCCLUDED_LEFT = re.compile(r'^(?P<subject>я|мы|ты|он|она|оно|они|вы|все)впи$', re.I)
_OCCLUDED_FULL = re.compile(r'^(?P<subject>я|мы|ты|он|она|оно|они|вы|все)вп[ие]зде$', re.I)


def _recover_occluded_caption(lines, image):
    """Re-read fragmented rows where a foreground object interrupts glyphs.

    Both OCR fragments and two crop readings must support the same phrase.
    Inferred hidden letters do not become ordinary verified glyph geometry.
    """
    from line_ocr import _OCR_VISUAL
    recovered=[]
    removed=set()
    for left in lines:
        prefix=_key(left['text']).translate(_OCR_VISUAL)
        if not _OCCLUDED_LEFT.fullmatch(prefix) or left['confidence']<.83:
            continue
        a=left['box']
        height=a[3]-a[1]
        for right in lines:
            if right is left or id(right) in removed or right['confidence']<.75:
                continue
            b=right['box']
            tail=_key(right['text']).translate(_OCR_VISUAL)
            if (not 1<=len(tail)<=3 or not tail.endswith('е') or
                    not 0<=b[0]-a[2]<=height*1.1 or
                    abs(a[1]-b[1])>height*.25 or abs(a[3]-b[3])>height*.35):
                continue
            x1,y1,x2,y2=a[0],min(a[1],b[1]),b[2],max(a[3],b[3])
            reads=[]
            try:
                for ratio,language in ((.76,'eslav'),(.54,'cyrillic')):
                    text,confidence=recognize_crop(image.crop((x1,y1,x2,round(y1+(y2-y1)*ratio))),language=language)
                    candidate=_key(text).translate(_OCR_VISUAL)
                    reads.append((candidate,confidence))
            except LineOCRError:
                continue
            exact=next((key for key,score in reads if score>=.82 and _OCCLUDED_FULL.fullmatch(key) and key.startswith(prefix)),None)
            if not exact or not all(score>=.68 and len(key)==len(exact) and
                                     sum(c!=d for c,d in zip(key,exact))<=1 for key,score in reads):
                continue
            visible=[char['box'] for char in left.get('chars',[]) if char.get('box') and char['start']>=len(prefix)-2]
            if len(visible)!=2:continue
            target_box=[min(box[0] for box in visible),y1,x2,y2]
            result=_additional_line({'text':'пизде','x':target_box[0],'y':y1,
                      'width':x2-target_box[0],'height':y2-y1,'confidence':max(score for _,score in reads)},image,'occluded_crop')
            if not result:continue
            row,word=result
            row['occluded_fragment']=True
            row['occluded_reference']={'text':left['text'][:-2],'box':[a[0],y1,target_box[0],y2]}
            row['uncertain']=True
            word['geometry_complete']=False
            word['obscene_phrase']={'start':0,'end':len(word['text']),'replacement':'беде','basis':'occluded_recovered_phrase'}
            recovered.append(row)
            # Keep the original clean fragment geometry for the context and
            # protect normal pixels. The uncertain fragments are not targets.
            removed.add(id(right))
            break
    return _recover_generic_occluded([line for line in lines if id(line) not in removed]+recovered,image)


def _recover_generic_occluded(lines,image):
    """Recover a terminal profane token split by a visibly occluding object.

    The full text needs two agreeing reads. Both visible fragments must
    align exactly with the token and its clean prefix; inferred letters
    never acquire fabricated glyph boxes.
    """
    from line_ocr import _OCR_VISUAL
    def compact(value):
        return _key(value).translate(_OCR_VISUAL)
    original=None
    consumed=set()
    recovered=[]
    for left in lines:
        prefix=compact(left['text'])
        if (id(left) in consumed or left.get('occluded_fragment') or _OCCLUDED_LEFT.fullmatch(prefix)
                or left['confidence']<.83 or len(prefix)<3):
            continue
        a=left['box'];height=a[3]-a[1]
        if height<12:continue
        for right in lines:
            if (right is left or id(right) in consumed or right.get('occluded_fragment')
                    or right['confidence']<.75):
                continue
            b=right['box'];tail=compact(right['text'])
            if (not 1<=len(tail)<=8 or not re.fullmatch(r'[А-Яа-яЁё\s]+',right['text'])
                    or not max(2,height*.04)<=b[0]-a[2]<=height*1.1
                    or abs(a[1]-b[1])>height*.25 or abs(a[3]-b[3])>height*.35):
                continue
            y1,y2=min(a[1],b[1]),max(a[3],b[3])
            if original is None:original=np.asarray(image.convert('RGBA'))
            # Prevent ordinary gaps between words from creating a recovered
            # target. The foreground must cross the actual missing-letter gap
            # and continue beyond the line, as measured by the existing mask.
            foreground=_occluded_foreground(original,[a[0],y1,b[2],y2])
            gap=foreground[:,a[2]-a[0]:b[0]-a[0]]
            if not gap.size or float(np.mean(gap))<.10:continue
            try:
                # The generic row retains most letter height. Cropping at
                # half-height cuts ordinary glyph distinctions and can turn
                # an otherwise legible target into a false visual alias.
                reads=[recognize_crop(image.crop((a[0],y1,b[2],round(y1+(y2-y1)*ratio))),language=language)
                       for ratio,language in ((.85,'cyrillic'),(.95,'eslav'))]
            except LineOCRError:
                continue
            if (min(score for _,score in reads)<.76 or max(score for _,score in reads)<.84
                    or compact(reads[0][0])!=compact(reads[1][0])):
                continue
            # At least one real read must establish the lexical boundary.
            # Never guess where a fused clean prefix ends from a root hit.
            parsed=None
            for value,_ in reads:
                if not re.fullmatch(r'[А-Яа-яЁё]+(?:\s+[А-Яа-яЁё]+)+',value.strip()):
                    continue
                words=value.strip().split()
                if (len(words[-1])>=3 and _contains_profanity(words[-1])
                        and all(not _contains_profanity(word) and _known_word(word) for word in words[:-1])):
                    parsed=words;break
            if not parsed:continue
            clean_text=' '.join(parsed[:-1]);target=parsed[-1]
            clean_key,target_key=compact(clean_text),compact(target)
            if not prefix.startswith(clean_key):continue
            visible=prefix[len(clean_key):]
            hidden=len(target_key)-len(visible)-len(tail)
            if (not visible or not target_key.startswith(visible) or not target_key.endswith(tail)
                    or not 0<=hidden<=max(3,len(target_key)//2)):
                continue
            glyphs=[]
            for char in sorted(left.get('chars',[]),key=lambda item:item['start']):
                value=char.get('text') or left['text'][char['start']:char.get('end',char['start']+1)]
                if compact(value):
                    if len(compact(value))!=1 or not char.get('box'):
                        glyphs=[];break
                    glyphs.append(char['box'])
            if len(glyphs)!=len(prefix) or len(clean_key)>=len(glyphs):continue
            target_left=min(box[0] for box in glyphs[len(clean_key):])
            if max(box[2] for box in glyphs[:len(clean_key)])>target_left+1:continue
            target_box=[target_left,y1,b[2],y2]
            result=_additional_line({'text':target,'x':target_left,'y':y1,
                      'width':b[2]-target_left,'height':y2-y1,'confidence':max(score for _,score in reads)},image,'occluded_crop')
            if not result:continue
            row,word=result
            clean_words=[];cursor=0;offset=0
            for token in parsed[:-1]:
                length=len(compact(token))
                boxes=glyphs[offset:offset+length]
                clean_words.append({'text':token,'normalized':token.casefold(),'profane':False,
                                    'start':cursor,'end':cursor+len(token),
                                    'box':[min(x[0] for x in boxes),min(x[1] for x in boxes),
                                           max(x[2] for x in boxes),max(x[3] for x in boxes)],
                                    'confidence':left['confidence'],'geometry_complete':True})
                cursor+=len(token)+1;offset+=length
            row['text']=clean_text+' '+target
            word.update(start=len(clean_text)+1,end=len(row['text']),geometry_complete=False)
            row.update(words=clean_words+[word],box=[a[0],y1,b[2],y2],
                       occluded_fragment=True,occluded_policy=True,uncertain=True,
                       occluded_reference={'text':clean_text,'box':[a[0],y1,target_left,y2]})
            recovered.append(row)
            consumed.update((id(left),id(right)))
            break
    return [line for line in lines if id(line) not in consumed]+recovered


def _occluded_foreground(original, box):
    import cv2
    l,t,r,b=box
    height=b-t
    bottom=min(original.shape[0],b+height)
    sample=original[t:bottom,l:r,:3].astype(np.int16)
    neutral=((sample.max(axis=2)-sample.min(axis=2)<=30)&(sample.min(axis=2)>=145)).astype(np.uint8)
    neutral=cv2.morphologyEx(neutral,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    contours,_=cv2.findContours(neutral,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    foreground=np.zeros(neutral.shape,np.uint8)
    for contour in contours:
        x,y,w,h=cv2.boundingRect(contour)
        if (w>=height*.32 and h>=height*.48 and y<height*.9 and y+h>height*1.10
                and cv2.contourArea(contour)>=height**2*.12):
            cv2.drawContours(foreground,[contour],-1,255,cv2.FILLED)
    foreground=cv2.dilate(foreground,np.ones((3,3),np.uint8))
    return foreground[:height].astype(bool)


def _occluded_blur(current, word):
    """Strong smooth blur behind a confirmed foreground contour."""
    import cv2
    l,t,r,b=word['box']
    height=b-t
    original=np.asarray(current).copy()
    foreground=_occluded_foreground(original,word['box'])
    if not foreground.any():
        return blur_detected(current,{'text':word['text'],'x':l,'y':t,'width':r-l,'height':height},force_full=True)
    region=original[t:b,l:r].copy()
    weight=(~foreground).astype(np.float32)
    sigma=max(5.,height*.33)
    divisor=cv2.GaussianBlur(weight,(0,0),sigma)
    clean=cv2.GaussianBlur(region[:,:,:3].astype(np.float32)*weight[:,:,None],(0,0),sigma)
    clean=np.clip(clean/np.maximum(divisor[:,:,None],.001),0,255).astype(np.uint8)
    region[:,:,:3][~foreground]=clean[~foreground]
    original[t:b,l:r]=region
    current.paste(Image.fromarray(original))
    return {'text':word['text'],'box':word['box'],'boxes':[word['box']],'foreground_preserved':True}


def _scale_occluded_glyph(font, text, cap_height, width_hint, max_width):
    """Scale to the measured capital height, leaving room for descenders."""
    import cv2
    from line_style import glyph_mask,tight
    word_crop=tight(glyph_mask(font,text))
    cap_crop=tight(glyph_mask(font,'Н'))
    if word_crop is None or cap_crop is None:return None
    glyph,_=word_crop
    cap,_=cap_crop
    scale=cap_height/cap.shape[0]
    width=min(max_width,max(round(glyph.shape[1]*scale),width_hint))
    height=round(glyph.shape[0]*scale)
    if width<=0 or height<=0:return None
    return cv2.resize(glyph,(width,height),interpolation=cv2.INTER_AREA).astype(np.float32)/255


def _render_occluded(current,line,word,replacement=None):
    """Try local layered text only when OCR can verify the composited caption."""
    import cv2
    l,t,r,b=word['box']
    original=np.asarray(current).copy()
    foreground=_occluded_foreground(original,word['box'])
    if not foreground.any():return None
    reference=line['occluded_reference']
    rl,rt,rr,rb=reference['box']
    ref=original[rt:rb,rl:rr,:3]
    if ref.size==0:return None
    generic=bool(line.get('occluded_policy'))
    ref_line,_=_additional_line({'text':reference['text'],'x':rl,'y':rt,'width':rr-rl,
                                'height':rb-rt,'confidence':.95},current,'occluded_reference')
    try:
        style=infer_style(LinePlane(current,ref_line,[]))
    except (ValueError,OSError,KeyError):
        return None
    if not style or style['score']<.62:return None
    # Identify the bright warm caption from its intact neighbouring letters.
    # Measure colour and actual ink height from the source rather than from
    # the occluder's bounding box.
    rgb=ref.astype(np.int16)
    if generic:
        color=np.asarray(style['fill'],dtype=np.float32)
        ink=np.linalg.norm(rgb-color,axis=2)<60
        if float(np.mean(ink))>.48:return None
    else:
        ink=(rgb[:,:,0]>=220)&(rgb[:,:,1]>=195)&(rgb[:,:,0]-rgb[:,:,2]>=8)
    rows=np.flatnonzero(np.mean(ink,axis=1)>.15)
    if len(rows)<(b-t)*.35:return None
    top,bottom=int(rows[0]),int(rows[-1])+1
    # A bright area beneath the caption (a reflection, sky, or paper)
    # must not inflate glyph height. Several intact letter components
    # sharing a baseline provide a stronger size/colour reference.
    _,ref_labels,ref_stats,_=cv2.connectedComponentsWithStats(ink.astype(np.uint8),8)
    h=b-t
    references=[(i,y,y+hh) for i,(x,y,w,hh,area) in enumerate(ref_stats[1:],1)
                if hh>=h*.30 and w>=h*.07 and area>=h*h*.018 and y<h*.60]
    if len(references)>=2:
        median_top=float(np.median([item[1] for item in references]))
        references=[item for item in references if abs(item[1]-median_top)<=h*.12]
        if len(references)>=2:
            measured_top=round(float(np.median([item[1] for item in references])))
            measured_bottom=round(float(np.median([item[2] for item in references])))
            if measured_bottom-measured_top>=h*.35:
                top,bottom=measured_top,measured_bottom
                ink&=np.isin(ref_labels,[item[0] for item in references])
    if bottom-top>(b-t)*.91:return None
    if generic:
        if not replacement or _contains_profanity(replacement):return None
        new_text=replacement.upper() if word['text'].isupper() else replacement
    else:
        new_text=word['obscene_phrase']['replacement'].upper()
    # Locate the old bright letters independently of their shadow. Near
    # the occluder, partially interrupted letters may have detached lower
    # fragments. Include those only within the observed text lane.
    region=original[t:b,l:r].copy()
    pixels=region[:,:,:3].astype(np.int16)
    gh=bottom-top
    bright=(np.linalg.norm(pixels-color,axis=2)<65 if generic else
            ((pixels[:,:,0]>=222)&(pixels[:,:,1]>=197)&(pixels[:,:,0]-pixels[:,:,2]>=8)))
    bright[:max(0,top-3)]=False
    bright[min(h,bottom+round(gh*.30)):]=False
    bright[foreground]=False
    _,labels,stats,_=cv2.connectedComponentsWithStats(bright.astype(np.uint8),8)
    letters=np.zeros_like(bright)
    for i,(x,y,w,hh,area) in enumerate(stats[1:],1):
        if area>=10 and hh>=max(2,gh*.06) and y<top+gh*.68:
            letters|=labels==i
    if not letters.any():return None
    _,occupied_x=np.where(letters)
    old_left,old_right=int(occupied_x.min()),int(occupied_x.max())+1
    for i,(x,y,w,hh,area) in enumerate(stats[1:],1):
        if area>=6 and hh>=2 and y<=bottom+gh*.23 and x>=old_left-2 and x+w<=old_right+5:
            letters|=labels==i
    width_hint=round((old_right-old_left)*len(new_text)/max(1,len(word['text'])))
    glyph=_scale_occluded_glyph(style['font'],new_text,gh,width_hint,r-l-8)
    if glyph is None or top+glyph.shape[0]>h:return None
    glyph_height,width=glyph.shape
    alpha=np.zeros(foreground.shape,np.float32)
    left=max(4,min(r-l-width-4,old_left+4))
    alpha[top:top+glyph_height,left:left+width]=glyph
    unoccluded=alpha.copy()
    alpha[foreground]=0
    # Recover the old text shadow as part of the edit, rather than leaving
    # the low-frequency ghost around individually inpainted bright strokes.
    radius=max(6,round(gh*.15))
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(radius*2+1,radius*2+1))
    mask=cv2.dilate(letters.astype(np.uint8),kernel)
    shift=cv2.warpAffine(mask,np.float32([[1,0,1],[0,1,max(2,round(gh*.065))]]),(r-l,h))
    mask=np.maximum(mask,shift)
    mask[foreground]=0
    outer=cv2.dilate(mask,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
    outer[foreground]=0
    weights=np.clip(cv2.distanceTransform(outer,cv2.DIST_L2,5)/3,0,1)
    weights[mask>0]=1
    weights[foreground]=0
    # Existing bounded local photo reconstruction tries installed LaMa
    # weights and falls back to classical inpainting. Only the feathered
    # edit mask is composited; no regenerated foreground pixels are used.
    samples=region[:,:,:3][(outer==0)&~foreground]
    flat=generic and len(samples)>=region.shape[0]*region.shape[1]*.08 and np.max(np.ptp(np.percentile(samples,[10,90],axis=0),axis=0))<=8
    if flat:
        fill=np.broadcast_to(np.median(samples,axis=0),region[:,:,:3].shape)
    else:
        from rewrite_render import _reconstruct_region
        generated=_reconstruct_region(current,word['box'],max(64,h),local_mask=outer>0)
        if generated is None:
            canvas_mask=np.zeros(original.shape[:2],np.uint8)
            canvas_mask[t:b,l:r]=outer
            fill=cv2.inpaint(np.ascontiguousarray(original[:,:,:3]),canvas_mask,5,cv2.INPAINT_TELEA)[t:b,l:r]
        else:
            fill=np.asarray(generated)[:,:,:3]
    background=region[:,:,:3].astype(np.float32)*(1-weights[:,:,None])+fill.astype(np.float32)*weights[:,:,None]
    # Preserve the measured gradient from top to bottom of the intact text.
    gradient=np.zeros((b-t,3),np.float32)
    for row in range(top,bottom):
        values=ref[row][ink[row]]
        gradient[row]=np.median(values,axis=0) if len(values) else style['fill']
    gradient[:top]=gradient[top]
    gradient[bottom:]=gradient[bottom-1]
    gradient=cv2.GaussianBlur(gradient,(1,0),1.4)
    # Match the source's soft edge and downward diffused shadow, then
    # occlude those effects by the original foreground contour.
    edge_sigma=max(.35,min(.75,gh*.010)) if generic else max(.9,gh*.021)
    painted_alpha=cv2.GaussianBlur(unoccluded,(0,0),edge_sigma)
    painted_alpha[foreground]=0
    if generic:
        stroke=style.get('stroke',0);outline=style.get('outline')
        if stroke and outline is not None:
            radius=max(1,round(stroke))
            outline_alpha=cv2.dilate(unoccluded,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1)))
            outline_alpha=cv2.GaussianBlur(outline_alpha,(0,0),max(.45,min(.7,gh*.010)))
            outline_alpha[foreground]=0
            background=background*(1-outline_alpha[:,:,None])+np.asarray(outline)*outline_alpha[:,:,None]
    else:
        shadow_shape=cv2.warpAffine(unoccluded,np.float32([[1,0,1],[0,1,max(2,gh*.055)]]),(r-l,h))
        shadow=cv2.GaussianBlur(shadow_shape,(0,0),max(2.,gh*.075))*.58
        shadow=np.maximum(shadow,cv2.GaussianBlur(unoccluded,(0,0),max(1.,gh*.028))*.24)
        shadow[foreground]=0
        background*=1-shadow[:,:,None]
    background=background*(1-painted_alpha[:,:,None])+gradient[:,None,:]*painted_alpha[:,:,None]
    region[:,:,:3][~foreground]=np.clip(background,0,255).astype(np.uint8)[~foreground]
    original[t:b,l:r]=region
    proposed=Image.fromarray(original)
    expected=_key(reference['text']+new_text)
    reads=[]
    try:
        for ratio,language in (((.76,'eslav'),(.93,'cyrillic')) if generic else ((.76,'eslav'),(.80,'eslav'))):
            read,score=recognize_crop(proposed.crop((rl,t,r,round(t+(b-t)*ratio))),language=language)
            reads.append((_key(read),score))
    except LineOCRError:return None
    exact=any(key==expected and score>=.78 for key,score in reads)
    if not exact:
        # A hidden glyph may be read as a similar shape. Accept only if two
        # independent crop sizes agree on the other letters, the mismatch
        # belongs to a substantially covered rendered glyph, and the complete
        # unoccluded raster reads exactly as the requested replacement.
        prefix_len=len(_key(reference['text']))
        mismatch_sets=[{i for i,(a,c) in enumerate(zip(key,expected)) if a!=c}
                       for key,score in reads if score>=.78 and len(key)==len(expected) and not _contains_profanity(key)]
        if len(mismatch_sets)!=2 or len(mismatch_sets[0])!=1 or mismatch_sets[0]!=mismatch_sets[1]:return None
        index=next(iter(mismatch_sets[0]))-prefix_len
        if index<0 or index>=len(new_text):return None
        from line_style import face
        font=face(style['font'],100)
        total=font.getlength(new_text)
        start=left+round(width*font.getlength(new_text[:index])/total)
        end=left+round(width*font.getlength(new_text[:index+1])/total)
        total_ink=float(unoccluded[:,start:end].sum())
        visible=float(alpha[:,start:end].sum())/max(1.,total_ink)
        if not .12<=visible<=.72:return None
        clean_raster=Image.fromarray(np.uint8(255*(1-glyph)))
        from PIL import ImageOps
        try:
            read,score=recognize_crop(ImageOps.expand(clean_raster,border=8,fill=255),language='cyrillic')
        except LineOCRError:return None
        if _key(read)!=_key(new_text) or score<.85:return None
    return proposed,{'box':word['box'],'font':style['font'],'foreground_preserved':True,
                     'occluded_output_exact_ocr':exact,'occluded_glyph_height_px':gh,
                     'occluded_raster_height_px':glyph_height,
                     'occluded_background_mask_pixels':int(np.count_nonzero(outer))}


def _terminal_residual(plane, pixels, style, evidence, side):
    """Check actual surviving source ink outside the new terminal glyph."""
    import cv2
    letters=[(char,box) for char,box in plane.char_boxes if char['text'].isalnum()]
    if not letters:return False
    char,(l,t,r,b)=letters[0 if side=='left' else -1]
    if char.get('confidence',0)<.88:return False
    nl,nt,nr,nb=evidence['plane_new_ink']
    _,ot,_,ob=evidence['plane_source_ink']
    gap=max(1,style['stroke']+1)
    l=max(0,l-3);r=min(plane.width,r+3)
    if side=='left':r=min(r,nl-gap)
    else:l=max(l,nr+gap)
    t=max(0,t,ot-2);b=min(plane.height,b,ob+2)
    if r-l<4 or b-t<4:return False
    before=plane.original[t:b,l:r]
    after=pixels[t:b,l:r]
    fill=np.asarray(style['fill'],dtype=np.float32)
    original=before[:,:,:3].astype(np.float32)
    current=after[:,:,:3].astype(np.float32)
    surviving=(np.linalg.norm(original-fill,axis=2)<55)&(np.linalg.norm(current-original,axis=2)<20)&(
        before[:,:,3]>100)&(after[:,:,3]>100)&plane.valid[t:b,l:r]
    _,_,stats,_=cv2.connectedComponentsWithStats(surviving.astype(np.uint8),8)
    height=max(1,nb-nt)
    return any(cw>=4 and ch>=max(4,height*.45) and area>=max(10,height**2*.035)
               for _,_,cw,ch,area in stats[1:])


def _verify_line(plane, proposed, plan, *, style=None, evidence=None):
    crop=Image.fromarray(plane.warp(np.asarray(proposed.convert('RGBA'))))
    expected=_key(plan['expected'])
    replacement_keys=[_key(edit['replacement']) for edit in plan['edits']]
    preserved=[_key(w['text']) for w in plane.line['words']
               if not any(w['start']<edit['end'] and w['end']>edit['start'] for edit in plan['edits'])
               and str(w['text']).isalpha() and w.get('confidence',0)>=.65]
    source_has_noise=any(not str(w['text']).isalpha() for w in plane.line['words']
                         if not any(w['start']<edit['end'] and w['end']>edit['start'] for edit in plan['edits']))
    reads=[]
    terminal_conflicts={'left':set(),'right':set()}
    source_key=_key(plane.line['text'])
    clean_ocr_corrected=any(key not in expected for key in preserved)
    preserved=[key for key in preserved if key in expected]
    def accepted(text,confidence,engine):
        read=_key(text)
        bad=_contains_profanity(text) or bool(phrase_edits(text))
        ratio=SequenceMatcher(None,expected,read).ratio()
        reads.append({'text':text,'confidence':confidence,'similarity':round(ratio,3),'profane':bad,'engine':engine})
        if style is not None and evidence is not None and source_key and confidence>=.82:
            side='left' if read==source_key[0]+expected else 'right' if read==expected+source_key[-1] else None
            if side and _terminal_residual(plane,np.asarray(crop),style,evidence,side):
                terminal_conflicts[side].add(engine)
                reads[-1]['source_terminal_residual']=side
                return False
        close=(read==expected or (plane.line['uncertain'] and not clean_ocr_corrected and (preserved or source_has_noise) and ratio>=.92
               and abs(len(read)-len(expected))<=max(1,len(expected)*.035)))
        return (not bad and all(key in read for key in replacement_keys+preserved)
                and close and (confidence>=.65 or plane.line['uncertain']))
    for language in ('cyrillic','eslav'):
        try:
            text,confidence=recognize_crop(crop,language=language)
        except LineOCRError:
            continue
        if accepted(text,confidence,language):
            return True,reads
    try:
        words=tesseract_ocr(crop,psm='7',glyphs_if_profanity=True)
        text=' '.join(word['text'] for word in words)
        confidence=sum(word.get('confidence',0.) for word in words)/max(1,len(words))
        if accepted(text,confidence,'tesseract'):return True,reads
    except (RuntimeError,OSError,SubprocessError):
        pass
    # A tight crop by construction excludes ink beyond its new text bounds.
    # Do not let it override independent matching OCR and visible old pixels.
    if any(len(engines)>=2 for engines in terminal_conflicts.values()):
        return False,reads
    # A full reconstructed caption can be tiny or heavily outlined. Read its
    # actual fill mask as an independent full-row check; never approve just
    # the replacement substring. A confidently read source obscenity still
    # vetoes the proposed image.
    if style is not None and evidence is not None and not any(
            read['profane'] and read['confidence'] >= .65 for read in reads):
        pixels = np.asarray(crop)
        l, t, r, b = evidence['plane_new_ink']
        margin = max(3, style['stroke'] + 2)
        data = pixels[max(0,t-margin):min(plane.height,b+margin),
                      max(0,l-margin):min(plane.width,r+margin)]
        if data.size:
            distance = np.linalg.norm(data[:,:,:3].astype(np.float32)
                                      - np.asarray(style['fill']), axis=2)
            mask = ((distance < 55) & (data[:,:,3] > 100)).astype(np.uint8)*255
            if np.count_nonzero(mask) > 10:
                candidates = [Image.fromarray(data), Image.fromarray(mask).convert('RGB')]
                for image in candidates:
                    if image.height < 64:
                        image = image.resize((max(2, round(image.width*64/image.height)), 64),
                                             Image.Resampling.LANCZOS)
                    for language in ('cyrillic','eslav'):
                        try:
                            text, confidence = recognize_crop(image, language=language)
                        except LineOCRError:
                            continue
                        if accepted(text, confidence,language):
                            return True, reads
    # A full exact read at moderate confidence can be corroborated by a
    # different recognizer that confuses one visually similar Cyrillic glyph.
    # This never accepts merely approximate or replacement-only text.
    if len(expected)>=8 and not any(r['profane'] and r['confidence']>=.65 for r in reads):
        exact=[r for r in reads if _key(r['text'])==expected and r['confidence']>=.50]
        for first in exact:
            for second in reads:
                other=_key(second['text'])
                if (second['engine']==first['engine'] or second['profane'] or second['confidence']<.82
                        or len(other)!=len(expected)):continue
                different=[(a,b) for a,b in zip(expected,other) if a!=b]
                if len(different)==1 and set(different[0])=={'и','й'}:
                    return True,reads
    return False,reads


def _only_proper_name(text):
    """Dictionary membership alone cannot validate a low-confidence proper name."""
    analyzer=_morphology()
    if analyzer is None or not text.islower():
        return False
    known=[form for form in analyzer.parse(text) if form.is_known]
    return bool(known) and all(any(tag in form.tag for tag in ('Name','Surn','Patr','Geox','Orgn'))
                               for form in known)


def _preserve_uncertain_words(line, plan, *, plane=None, style=None):
    """Keep ambiguous unaffected glyphs in their original pixels.

    On ordinary captions, a single complete row retains the normal layout.
    A localized consensus read or isolated, weak trailing glyph on a
    transparent illustration provides evidence only for the target region.
    """
    neutral = [word for word in line['words'] if not word.get('profane',False)
               and not any(word['start']<edit['end'] and word['end']>edit['start']
                           for edit in plan['edits'])]
    if line.get('contextual_correction')=='colored_seam_ocr_consensus':
        return neutral
    preserved = [word for word in neutral
                 if not word.get('contextual_correction')
                 and word.get('confidence',1)<.93 and len(_key(word['text']))>=3
                 and (not _known_word(str(word['text']))
                      or (line.get('uncertain') and word.get('confidence',1)<.90
                          and _only_proper_name(str(word['text']))))]
    # A trailing preposition is often a truncated read (e.g. a timestamp
    # overlays the following object). Do not erase unrecognized terminal ink
    # by reflowing the entire row when the confirmed edit is earlier.
    if neutral and line['words'][-1] in neutral:
        last = line['words'][-1]
        if last.get('normalized') in {'в','во','на','к','ко','с','со','по','за','из','под'}:
            return [*preserved,last] if last not in preserved else preserved
    if not neutral or not line.get('uncertain') or plane is None:
        return preserved
    last = line['words'][-1]
    if (last not in neutral or last in preserved or len(last['text'])!=1
            or not last['text'].isalpha() or last.get('confidence',1)>=.80
            or not last.get('geometry_complete') or not last.get('box')):
        return preserved
    if len(line['words'])<2:
        return preserved
    preceding=line['words'][-2]
    if not preceding.get('profane') or not preceding.get('geometry_complete') or not preceding.get('box'):
        return preserved
    if not any(edit['start']<=preceding['start'] and edit['end']>=preceding['end']
               for edit in plan['edits']):
        return preserved
    a,b=preceding['box'],last['box']
    if b[0]-a[2]<max(2,.16*(b[2]-b[0])):
        return preserved
    rgba=getattr(plane,'original',None)
    if (rgba is None or rgba.ndim!=3 or rgba.shape[2]!=4
            or np.mean(rgba[:,:,3]<24)<.10):
        return preserved
    # A speech-tail, decorative mark, or genuinely intended one-letter
    # interjection can be confused by OCR. Preserve the observed glyph
    # instead of redrawing the guess or expanding over adjacent artwork.
    return [*preserved,last]


def _verify_preserved_spans(plane, current, proposed, rendered, reads):
    """Accept an exact replacement with physically unchanged other characters.

    Full-line OCR can disagree about an unchanged word. It cannot require a
    mistaken transcription to be repainted when the original pixels survive.
    """
    if any(read['profane'] and read['confidence']>=.65 for read in reads):
        return False
    before=plane.warp(np.asarray(current.convert('RGBA')))
    after=plane.warp(np.asarray(proposed.convert('RGBA')))
    edits=[edit for edit,_ in rendered]
    expected_line=_key(apply_line_edits(plane.line,edits))
    for char,(l,t,r,b) in plane.char_boxes:
        if not char['text'].strip() or any(char['start']<edit['end'] and char['end']>edit['start']
                                             for edit in edits):
            continue
        # A two-pixel inset avoids perspective interpolation at the boundary.
        if r-l<=4 or b-t<=4:
            continue
        if not np.array_equal(before[t+2:b-2,l+2:r-2],after[t+2:b-2,l+2:r-2]):
            return False
    for edit,evidence in rendered:
        expected=_key(edit['replacement'])
        # Repeated laughter and decorative lettering can lower the score of
        # an otherwise readable line. A low-scoring token is only a candidate
        # here. The isolated rendered span must still pass the check below.
        import re
        contextual=any(read['confidence']>=.50 and not read['profane']
                       and any(_key(token)==expected for token in re.findall(r'[А-Яа-яЁё]+',read['text']))
                       for read in reads)
        # Condensed fonts can lose an inter-word space in the verification
        # pass. Require an exact whole caption AND an independent crop read
        # in this case. Substrings of unrelated words are not evidence.
        if not contextual and not any(
                not read['profane'] and read['confidence']>=.85
                and _key(read['text'])==expected_line and expected_line.count(expected)==1
                for read in reads):
            return False
        l,t,r,b=evidence['plane_new_ink']
        margin=max(2,evidence.get('rendered_stroke',0)+1)
        sl,_,sr,_=evidence['plane_span']
        crop=Image.fromarray(after[max(0,t-margin):min(plane.height,b+margin),
                                  max(sl,l-margin):min(sr,r+margin)])
        exact=[]
        for language in ('cyrillic','eslav'):
            try:
                text,confidence=recognize_crop(crop,language=language)
            except LineOCRError:
                continue
            if _contains_profanity(text) and confidence>=.65:
                return False
            if _key(text)==expected and confidence>=.65:
                exact.append(confidence)
        if not contextual:
            if not exact or max(exact)<.85:
                return False
            continue
        if exact and max(exact)>=.72:
            continue
        if not exact or (len(exact)<2 and max(exact)<.88):
            # Very small isolated italic words may need their line context.
            # Two independent full reads of a new, unique replacement can
            # corroborate the insertion because all other glyphs are unchanged.
            corroborated={read['engine'] for read in reads if not read['profane']
                          and read['confidence']>=.82 and _key(read['text']).count(expected)==1}
            if expected in _key(plane.line['text']) or len(corroborated)<2:
                return False
    return True


def _style_cased_edits(candidate,plan):
    case=candidate.get('animation_case')
    if candidate.get('uppercase') is True or case=='upper':
        return [dict(edit,replacement=edit['replacement'].upper()) for edit in plan['edits']]
    if case=='lower':
        return [dict(edit,replacement=edit['replacement'].lower()) for edit in plan['edits']]
    return list(plan['edits'])


def _animation_case(style,case):
    if style is None or case not in ('upper','lower'):
        return style
    for candidate in [style]+style.get('_alternatives',[])+style.get('_verification_alternatives',[]):
        candidate['animation_case']=case
        candidate['uppercase']=case=='upper'
    return style


def _render_preserving_words(plane, current, styles, plan, emit):
    """Keep the original pixels of uncertain unaffected words."""
    had_render=False
    for candidate in styles:
        edits=_style_cased_edits(candidate,plan)
        proposed=current
        rendered=[]
        for edit in edits:
            result=render_span(plane,proposed,candidate,edit['start'],edit['end'],edit['replacement'])
            if result is None:
                break
            proposed,evidence=result
            had_render=True
            rendered.append((edit,dict(evidence,render_scope='target_span_preserve',
                                       rendered_text=edit['replacement'])))
        if len(rendered)!=len(edits):
            continue
        expected=apply_line_edits(plane.line,edits)
        checked=dict(plan,edits=edits,expected=expected)
        _,reads=_verify_line(plane,proposed,checked)
        # Even a successful full OCR must preserve the untouched glyph pixels.
        verified=_verify_preserved_spans(plane,current,proposed,rendered,reads)
        emit({'stage':'line_preservation','outcome':'verified' if verified else 'rejected',
              'line_box':plane.line['box'],'font':candidate['font'],
              'reads':[{k:v for k,v in read.items() if k!='text'} for read in reads]})
        if verified:
            return proposed,rendered,candidate,None
    return current,[],styles[0],'verify_hold' if had_render else 'render_hold'


def _render_line(plane, current, style, plan, emit):
    """Render a complete row, preferring source height and verified text."""
    styles = [style] + style.get('_alternatives', [])
    if _preserve_uncertain_words(plane.line,plan,plane=plane,style=style):
        return _render_preserving_words(plane,current,styles,plan,emit)
    had_render = False

    def attempt(work_plane,work_style,candidate,edits,expected):
        nonlocal had_render
        candidate_plan=dict(plan,edits=edits,expected=expected)
        result=render_span(work_plane,current,work_style,0,len(plane.line['text']),expected)
        if result is None:
            return None
        proposed,evidence=result
        had_render=True
        verified,reads=_verify_line(work_plane,proposed,candidate_plan,
                                    style=work_style,evidence=evidence)
        emit({'stage':'line_reflow','outcome':'verified' if verified else 'rejected',
              'line_box':plane.line['box'],'font':candidate['font'],'score':candidate['score'],
              'height_ratio':evidence.get('height_ratio'),'horizontal_scale':evidence.get('horizontal_scale'),
              'layout':evidence.get('render_layout'),'padding':evidence.get('horizontal_padding'),
              'reads':[{k:v for k,v in read.items() if k!='text'} for read in reads]})
        if verified:
            evidence=dict(evidence,render_scope='line',rendered_text=expected)
            return proposed,[(edit,evidence) for edit in edits],candidate,None
        return None

    attempts_by_layout=[(False,styles),(True,styles)]
    extra=style.get('_verification_alternatives',[])
    if extra:attempts_by_layout.extend(((False,extra),(True,extra)))
    for fallback, candidates in attempts_by_layout:
        for candidate in candidates:
            edits=_style_cased_edits(candidate,plan)
            expected=apply_line_edits(plane.line,edits)
            if candidate.get('animation_case')=='upper':expected=expected.upper()
            elif candidate.get('animation_case')=='lower':expected=expected.lower()
            if fallback:
                attempts=[(plane,proportional_fallback_style(plane,candidate))]
            else:
                extended,extended_style=expand_line_for_text(plane,candidate,expected)
                attempts=[(extended,extended_style)]
                if extended is not plane:
                    attempts.append((plane,candidate))
            for work_plane,work_style in attempts:
                accepted=attempt(work_plane,work_style,candidate,edits,expected)
                if accepted is not None:
                    return accepted
    return current,[],style,'verify_hold' if had_render else 'render_hold'


def _blur(current,line,word,neighbours=()):
    box=word.get('box')
    if not box:
        return None
    if line.get('occluded_fragment'):
        return _occluded_blur(current,word)
    try:
        plane=LinePlane(current,line,neighbours,clip_adjacent_rows=False)
        region=plane.span(word['start'],word['end'])
        if region is not None:
            l,t,r,b=region
            glyphs=[{'left':x1,'top':y1,'right':x2,'bottom':y2}
                    for char,(x1,y1,x2,y2) in plane.char_boxes
                    if word['start']<=char['start'] and char['end']<=word['end']]
            # A sole word has the complete detector polygon as evidence.
            # Its OCR glyph group can omit the lower stroke or last letter.
            if glyphs and len(line['words'])>1:
                t=max(0,min(g['top'] for g in glyphs))
                b=min(plane.height,max(g['bottom'] for g in glyphs))
            local={'text':word.get('normalized') or word['text'],'x':l,'y':t,
                   'width':r-l,'height':b-t,'glyphs':glyphs}
            patch=Image.fromarray(plane.original.copy())
            match=blur_detected(patch,local,force_full=bool(word.get('obscene_phrase')),horizontal_margin=False)
            if match:
                mask=np.zeros((plane.height,plane.width),np.uint8)
                for x1,y1,x2,y2 in match['boxes']:mask[y1:y2,x1:x2]=255
                mask[~plane.valid]=0
                proposed,bounds=plane.commit(current,np.asarray(patch),mask)
                if bounds is not None:
                    current.paste(proposed)
                    return {'text':word['text'],'normalized':word.get('normalized') or word['text'],'box':bounds,'boxes':[bounds]}
    except Exception:
        pass
    l,t,r,b=box
    glyphs=[{'left':c['box'][0],'top':c['box'][1],'right':c['box'][2],'bottom':c['box'][3]}
            for c in line.get('chars',[]) if c.get('box') and word['start']<=c['start'] and c['end']<=word['end']]
    normalized=word.get('normalized') or word['text']
    candidate={'text':normalized,'x':l,'y':t,'width':r-l,'height':b-t,'glyphs':glyphs}
    return blur_detected(current,candidate,force_full=True) if word.get('obscene_phrase') else blur_detected(current,candidate)


def _save(image,destination):
    tmp=None
    try:
        with tempfile.NamedTemporaryFile(prefix='line-output-',suffix=destination.suffix,
                                         dir=destination.parent,delete=False) as handle:
            tmp=Path(handle.name)
        if destination.suffix.lower()=='.webp':
            image.save(tmp,format='WEBP',lossless=True)
        else:
            image.save(tmp,format='PNG')
        os.replace(tmp,destination)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def _related_style(line, style, references):
    """Choose the closest compatible caption row for font evidence."""
    texture_kind=style.get('texture_kind','standard')
    references=[(other,prior) for other,prior in references
                if prior.get('texture_kind','standard')==texture_kind]
    l,t,r,b = line['box']
    height = max(1,b-t)
    compatible = []
    for other, prior in references:
        a,u,c,v = other['box']
        old_height = max(1,v-u)
        overlap = max(0,min(r,c)-max(l,a))/max(1,min(r-l,c-a))
        separation = abs((t+b-u-v)/2)
        if not (.67 <= height/old_height <= 1.50 and overlap >= .35
                and separation <= 2.8*max(height,old_height)):
            continue
        if np.linalg.norm(np.asarray(prior['fill'])-np.asarray(style['fill'])) >= 42:
            continue
        compatible.append((separation/max(height,old_height), -prior['score'], prior))
    if compatible:
        return min(compatible,key=lambda item:item[:2])[2]
    # Widely separated captions can share the same typeface (classic meme
    # top/bottom captions). Use a strong reference only for a weak row with
    # compatible geometry. The style fitter must confirm its actual ink.
    if style['score']<.80:
        distant=[]
        for other,prior in references:
            a,u,c,v=other['box'];other_height=max(1,v-u)
            overlap=max(0,min(r,c)-max(l,a))/max(1,min(r-l,c-a))
            if .56<=height/other_height<=1.75 and overlap>=.35 and prior['score']>=.82:
                distant.append((abs((t+b-u-v)/2)/max(height,other_height),-prior['score'],prior))
        if distant:return min(distant,key=lambda item:item[:2])[2]
    return None


def assess_line_difficulty(line, neighbours, plane, style, plan):
    """Report separate evidence for recognition, wording, type, background and geometry."""
    plain=[word for word in line['words'] if not word['profane']]
    confidence=float(line.get('confidence',0))
    correction=line.get('contextual_correction')
    recognition='complex' if correction or line.get('uncertain') or confidence<.78 else 'normal'
    if any(word.get('geometry_complete') is False for word in line['words']):
        recognition='complex'
    if any(word.get('confidence',0)<.72 or (word.get('confidence',0)<.93 and not _known_word(str(word['text']))) for word in plain):
        recognition='complex'
    semantics='complex' if (plan.get('unresolved') or any(
        len(edit.get('targets',[]))>1 or ' ' in str(edit.get('replacement','')).strip()
        for edit in plan.get('edits',[]))) else 'normal'
    polygon=np.asarray(line.get('polygon',[]),dtype=float)
    def slope(points):
        if points.shape!=(4,2):
            return 0.
        vector=points[1]-points[0]
        return float(vector[1])/max(1.,abs(float(vector[0])))
    direction=slope(polygon)
    inclination=abs(direction)
    related=sum(abs(other_slope)>.10 and other_slope*direction>0
                and abs(other_slope-direction)<.15
                for other in neighbours if other is not line
                for other_slope in (slope(np.asarray(other.get('polygon',[]),dtype=float)),))
    shape='spatial_candidate' if inclination>.10 and related else (
        'rotated' if inclination>.10 else 'flat')
    if style is None:
        return {'recognition':recognition,'semantics':semantics,'font':'unresolved',
                'outline':'unknown','background':'unknown','geometry':shape,'generation':'unresolved','render_route':'local_retry',
                'evidence':{'ocr_confidence':round(confidence,3),'inclination':round(inclination,3),
                            'parallel_slanted_rows':related,'ocr_correction':correction}}
    mask=style['mask']>0
    rgba=plane.original
    transparent=float(np.mean(rgba[:,:,3]<24))
    unmasked=rgba[:,:,:3][(~mask)&(rgba[:,:,3]>180)&plane.valid]
    variation=float(np.mean(np.std(unmasked.astype(np.float32),axis=0))) if len(unmasked)>40 else None
    if style.get('artwork_mask_refined'):
        background='art_overlap'
    elif transparent>.10:
        background='transparent'
    elif variation is not None and variation>45:
        background='textured'
    else:
        background='simple'
    texture_kind=style.get('texture_kind')
    font='complex' if (style['score']<.85 or abs(style.get('shear',0))>.12
                       or texture_kind not in (None,'standard')) else 'normal'
    stroke=int(style.get('stroke',0))
    relative_stroke=stroke/max(1.,plane.height)
    outline='complex' if relative_stroke>.055 or (stroke and font=='complex') else 'normal'
    generation='spatial_reference_candidate' if shape=='spatial_candidate' and (font=='complex' or background=='textured') else 'local_glyphs'
    route='local_line'
    if _preserve_uncertain_words(line,plan,plane=plane,style=style):
        route='local_target_only'
    elif generation=='spatial_reference_candidate':
        route='local_line_spatial_review'
    elif recognition=='complex' or font=='complex' or outline=='complex' or background in ('art_overlap','textured'):
        route='local_line_verified'
    return {'recognition':recognition,'semantics':semantics,'font':font,'background':background,
            'outline':outline,'geometry':shape,'generation':generation,'render_route':route,
            'evidence':{'ocr_confidence':round(confidence,3),'ocr_correction':correction,
                        'style_score':round(float(style['score']),3),'ink_shear':round(float(style.get('shear',0)),3),
                        'texture_kind':texture_kind,
                        'stroke_px':stroke,'stroke_relative_height':round(relative_stroke,3),
                        'transparent_fraction':round(transparent,3),'background_variation':None if variation is None else round(variation,2),
                        'inclination':round(inclination,3),'parallel_slanted_rows':related}}

def process_line_image(source,destination,*,progress=None,proposal_cache=None,diagnostic=None,
                       cloud_vision=False,cloud_allowed=None,replace_words=True,style_cache=None,allow_model=True):
    """Return a normal image report, or None to request the existing fallback.

    All detected words on a line are committed as one unit. An incomplete
    recognition/geometry result cannot be presented as a complete rewrite.
    """
    source,destination=Path(source),Path(destination)
    if source.resolve()==destination.resolve() or destination.exists():
        raise FileExistsError('Output already exists or is the source file.')
    if destination.suffix.lower() not in {'.png','.webp'}:
        raise ValueError('Output must be PNG or WebP.')
    started=time.monotonic()
    def emit(event):
        if diagnostic:
            diagnostic(dict(event,elapsed_s=round(time.monotonic()-started,3)))
    with Image.open(source) as handle:
        if getattr(handle,'n_frames',1)!=1:
            return None
        original=ImageOps.exif_transpose(handle).convert('RGBA')
    try:
        lines=recognize_lines(original)
    except LineOCRError as exc:
        emit({'stage':'line_ocr','outcome':'legacy_fallback','reason':type(exc).__name__})
        return None
    lines.sort(key=lambda line:(line['box'][1],line['box'][0]))
    lines=_recover_occluded_caption(lines,original)
    mark_obscene_lines(lines)
    mark_cross_line_idioms(lines)
    targets=[(line,word) for line in lines for word in line['words'] if word['profane']]
    emit({'stage':'line_ocr','outcome':'complete','lines':len(lines),'detected':len(targets),
          'uncertain':sum(bool(line['uncertain']) for line in lines)})
    # Independent Tesseract evidence checks even images where a first word
    # was found. New regions enter the same lexical rendering path.
    try:
        tess=tesseract_ocr(original,glyphs_if_profanity=True)
    except (RuntimeError,OSError,SubprocessError):
        tess=[]
    for item in tess:
        if not _contains_profanity(item['text']) or item.get('confidence',0)<.52:continue
        extra=_additional_line(item,original,'tesseract')
        if not extra:continue
        line,word=extra
        if any(_overlap(word['box'],old['box'])>.45 for _,old in targets):continue
        conflicts=[other for row in lines for other in row['words'] if not other['profane']
                   and other.get('confidence',0)>.75 and _overlap(word['box'],other.get('box'))>.6]
        if any(other.get('contextual_exception') for other in conflicts):continue
        if conflicts:
            crop=original.crop(tuple(word['box']))
            try:confirmed=any(_contains_profanity(recognize_crop(crop,language=lang)[0]) for lang in ('cyrillic','eslav'))
            except LineOCRError:confirmed=False
            if not confirmed:continue
        lines.append(line)
        targets.append((line,word))
        emit({'stage':'line_ocr','outcome':'independent_region','engine':'tesseract','box':word['box']})
    if not lines and any(w.get('confidence',0)>.55 and re.search(r'[А-Яа-яЁё]{3}',w['text']) for w in tess):
        emit({'stage':'line_ocr','outcome':'legacy_fallback','reason':'unmatched_text_region'})
        return None
    if any(not word.get('box') for _,word in targets):
        emit({'stage':'line_ocr','outcome':'legacy_fallback','reason':'unlocated_word'})
        return None
    cloud_meta=None
    if cloud_vision:
        from vision_image import review_image
        extra,cloud_meta=review_image(original,allowed=cloud_allowed)
        for item in extra:
            result=_additional_line(item,original,'cloud')
            if not result:continue
            line,word=result
            if any(_overlap(word['box'],old['box'])>.45 for _,old in targets):continue
            lines.append(line)
            targets.append((line,word))
    lines.sort(key=lambda line:(line['box'][1],line['box'][0]))
    diagnostics={'detected':len(targets),'candidates':len(targets),'unlocated':0,'no_candidate':0,
                 'render_hold':0,'verify_hold':0,'exceptions':0,'rewritten':0}
    report={'source':str(source),'output':str(destination),'recognized':[line['text'] for line in lines],
            'recognized_boxes':[{'text':line['text'],'box':line['box']} for line in lines],
            'censored':[],'rewrite_candidates':[],'rewritten':[],
            'rewrite_diagnostics':diagnostics,'ocr_passes':{'line_ocr':len(lines)},
            'cloud_review':cloud_meta,'rewrite_unresolved':0,'difficulty':[]}
    if not targets:
        _save(original,destination)
        return report
    if not replace_words:
        current=original.copy()
        for line,word in targets:
            match=_blur(current,line,word,lines)
            if not match:return None
            report['censored'].append(match)
        _save(current,destination)
        return report
    if progress:progress()
    plans=plan_edits(lines,proposal_cache=proposal_cache,diagnostic=emit,allow_model=allow_model)
    current=original.copy()
    previous_styles=[]
    # Unchanged neighbouring captions provide valuable font/style evidence,
    # especially when the target consists of one unusual word.
    for line,plan in zip(lines,plans):
        if plan['edits'] or plan['unresolved'] or len(_key(line['text']))<3 or line['confidence']<.74:
            continue
        if not any(.56<(line['box'][3]-line['box'][1])/max(1,target_line['box'][3]-target_line['box'][1])<1.75
                   for target_line,_ in targets):continue
        try:
            style=infer_style(LinePlane(original,line,lines))
            if style is not None:previous_styles.append((line,style))
        except (ValueError,OSError):pass
    for line,plan in zip(lines,plans):
        line_targets=[word for word in line['words'] if word['profane']]
        if not line_targets:
            continue
        pending=list(line_targets)
        if progress:progress()
        try:
            if line.get('occluded_fragment'):
                word=line_targets[0]
                semantic_edit=None
                if line.get('occluded_policy'):
                    # The normal semantic planner may prefer a whole-phrase
                    # idiom. This layered renderer can safely edit only the
                    # confirmed target lane; ordinary prefix pixels stay put.
                    if len(line_targets)==1 and len(plan['edits'])==1 and not plan['unresolved']:
                        edit=plan['edits'][0]
                        if edit['start']==word['start'] and edit['end']==word['end']:
                            semantic_edit=edit
                    result=_render_occluded(current,line,word,semantic_edit['replacement']) if semantic_edit else None
                else:
                    result=_render_occluded(current,line,word)
                if result:
                    current,evidence=result
                    replacement=semantic_edit['replacement'] if semantic_edit else word['obscene_phrase']['replacement']
                    report['rewritten'].append({'text':word['text'],'normalized':word.get('normalized') or word['text'],'replacement':replacement,
                                                'basis':'occluded_layered_rewrite',
                                                **({'semantic_basis':semantic_edit['basis']} if semantic_edit else {}),**evidence})
                    report['censored'].append({'text':word['text'],'normalized':word.get('normalized') or word['text'],'box':word['box']})
                    pending=[]
                else:
                    diagnostics['render_hold']+=len(line_targets)
                report['difficulty'].append({'recognition':'complex','background':'art_overlap','geometry':'occluded',
                                             'render_route':'local_foreground_layer' if result else 'local_foreground_protected_blur','box':line['box']})
                emit({'stage':'line_render','outcome':'occluded_geometry','box':line['box']})
            elif plan['edits'] and not plan['unresolved']:
                plane=LinePlane(original,line,lines,clip_adjacent_rows=not bool(line.get('front_ink')))
                # Per-animation reuse of a previously *verified* typeface.
                # Full recognition and independent output OCR still run on
                # each distinct frame; current color/contour/mask are inferred.
                style_key=(line['text'],plane.width//8,plane.height//8)
                temporal=callable(getattr(style_cache,'match',None)) and callable(getattr(style_cache,'remember',None))
                track,cached=style_cache.match(line,plan) if temporal else (None,style_cache.get(style_key) if style_cache is not None else None)
                style=infer_style(plane,reuse=cached) if cached is not None else None
                reused=style is not None
                if reused:
                    if temporal:
                        # The accepted artistic pose and letter case are a
                        # temporal reference. Keep fresh masks/fill/contour
                        # and allow the ordinary independent OCR to veto it.
                        for attribute in ('uppercase','shear'):
                            if attribute in cached:style[attribute]=cached[attribute]
                    emit({'stage':'line_style','outcome':'reuse','font':style['font'],'temporal':temporal})
                else:style=infer_style(plane)
                if style is not None and not (temporal and reused):
                    related=_related_style(line,style,previous_styles)
                    if related:
                        difference=np.linalg.norm(np.asarray(related['fill'])-np.asarray(style['fill']))
                        if difference>=55 and style['score']<.80:
                            guided=infer_style(plane,preferred=related['font'],reference_fill=related['fill'])
                            if (guided is not None and np.linalg.norm(np.asarray(guided['fill'])-np.asarray(related['fill']))<55
                                    and guided['score']>=style['score']-.20):
                                style=guided
                        elif related['font']!=style['font']:
                            style=infer_style(plane,preferred=related['font']) or style
                animation_case=None
                if temporal and style is not None:
                    prior_case=cached.get('animation_case') if cached else None
                    reference_case=style_cache.case_reference(line,tess)
                    animation_case=(prior_case or reference_case) if reused else (reference_case or prior_case)
                    if animation_case is None:
                        letters=''.join(char for char in line['text'] if char.isalpha())
                        if style.get('uppercase') is True or letters.isupper():animation_case='upper'
                        elif letters.islower():animation_case='lower'
                    style=_animation_case(style,animation_case)
                profile=assess_line_difficulty(line,lines,plane,style,plan)
                report['difficulty'].append(dict(profile,box=line['box']))
                emit({'stage':'line_difficulty','outcome':profile['render_route'],**profile})
                if style is None:
                    diagnostics['render_hold']+=len(line_targets)
                else:
                    proposed,rendered,accepted_style,reason=_render_line(plane,current,style,plan,emit)
                    if reason and reused:
                        # Shortlist miss must not turn a previously solvable
                        # frame into a blur. Retry the full font catalogue.
                        full_style=infer_style(plane)
                        if full_style is not None:
                            full_style=_animation_case(full_style,animation_case)
                            proposed,rendered,accepted_style,reason=_render_line(plane,current,full_style,plan,emit)
                    if reason:
                        diagnostics[reason]+=len(line_targets)
                    else:
                        current=proposed
                        previous_styles.append((line,accepted_style))
                        if temporal:
                            style_cache.remember(track,line,plan,accepted_style)
                        elif style_cache is not None and accepted_style['score']>=.85:
                            style_cache[style_key]={key:accepted_style[key] for key in
                                                   ('font','score','fill','stroke','texture_kind')
                                                   if key in accepted_style}
                            if len(style_cache)>24:style_cache.pop(next(iter(style_cache)))
                        for edit,evidence in rendered:
                            for word in edit['targets']:
                                record={'text':word['text'],'normalized':word.get('normalized') or word['text'],'replacement':edit['replacement'],
                                        'basis':edit['basis'],**evidence}
                                report['rewritten'].append(record)
                                report['censored'].append({'text':word['text'],'normalized':word.get('normalized') or word['text'],'box':evidence['box']})
                        pending=[]
            else:
                diagnostics['no_candidate']+=len(plan['unresolved'])
        except Exception as exc:
            diagnostics['exceptions']+=1
            emit({'stage':'line_render','outcome':'exception','error_type':type(exc).__name__})
        for word in pending:
            match=_blur(current,line,word,lines)
            if not match:
                # The legacy route is needed if no conservative glyph/word
                # region is available for a known obscenity.
                emit({'stage':'line_render','outcome':'legacy_fallback','reason':'blur_failed'})
                return None
            report['censored'].append(match)
            emit({'stage':'line_render','outcome':'blurred','word_box':word['box']})
    # Look for additional confidently read text outside the original regions.
    try:
        remaining=recognize_lines(current)
    except LineOCRError:
        remaining=[]
    for line in remaining:
        for word in line['words']:
            if not word['profane'] or not word.get('box'):
                continue
            overlaps=[record for record in report['censored'] if _overlap(word['box'],record['box'])>.45]
            if overlaps:
                # Blurred regions may still be guessed by OCR. An exact
                # original obscenity in a purported rewrite is a failed
                # replacement, however, and must be censored and reported.
                failed=[record for record in report['rewritten'] if
                        _overlap(word['box'],record['box'])>.45 and
                        _key(normalize_profanity(record.get('normalized') or record['text']))==_key(word['normalized'])]
                if not failed:continue
                match=_blur(current,line,word,remaining)
                if match:
                    for record in failed:report['rewritten'].remove(record)
                    report['censored'].append(match)
                    diagnostics['verify_hold']+=len(failed)
                    emit({'stage':'output_audit','outcome':'residual_blurred','box':word['box']})
                continue
            match=_blur(current,line,word,remaining)
            if match:
                report['censored'].append(match)
                diagnostics['detected']+=1
                diagnostics['unlocated']+=1
                emit({'stage':'output_audit','outcome':'additional_word','box':word['box']})
    diagnostics['rewritten']=len(report['rewritten'])
    report['rewrite_unresolved']=max(0,diagnostics['detected']-diagnostics['rewritten'])
    _save(current,destination)
    emit({'stage':'output','outcome':'saved','rewritten':diagnostics['rewritten'],
          'unresolved':report['rewrite_unresolved']})
    return report
