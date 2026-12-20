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

from line_ocr import recognize_lines, recognize_crop, normalize_profanity, LineOCRError
from line_semantic import plan_edits
from line_style import LinePlane, infer_style, render_span
from russian_profanity import is_profanity
from image_censor import blur_detected, tesseract_ocr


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


def _verify_line(plane, proposed, plan):
    crop=Image.fromarray(plane.warp(np.asarray(proposed.convert('RGBA'))))
    expected=_key(plan['expected'])
    replacement_keys=[_key(edit['replacement']) for edit in plan['edits']]
    preserved=[_key(w['text']) for w in plane.line['words']
               if not any(w['start']<edit['end'] and w['end']>edit['start'] for edit in plan['edits'])
               and str(w['text']).isalpha() and w.get('confidence',0)>=.65]
    source_has_noise=any(not str(w['text']).isalpha() for w in plane.line['words']
                         if not any(w['start']<edit['end'] and w['end']>edit['start'] for edit in plan['edits']))
    reads=[]
    def accepted(text,confidence):
        read=_key(text)
        bad=_contains_profanity(text)
        ratio=SequenceMatcher(None,expected,read).ratio()
        reads.append({'text':text,'confidence':confidence,'similarity':round(ratio,3),'profane':bad})
        close=(read==expected or (plane.line['uncertain'] and (preserved or source_has_noise) and ratio>=.92
               and abs(len(read)-len(expected))<=max(1,len(expected)*.035)))
        return (not bad and all(key in read for key in replacement_keys+preserved)
                and close and (confidence>=.65 or plane.line['uncertain']))
    for language in ('cyrillic','eslav'):
        try:
            text,confidence=recognize_crop(crop,language=language)
        except LineOCRError:
            continue
        if accepted(text,confidence):
            return True,reads
    try:
        words=tesseract_ocr(crop,psm='7',glyphs_if_profanity=True)
        text=' '.join(word['text'] for word in words)
        confidence=sum(word.get('confidence',0.) for word in words)/max(1,len(words))
        if accepted(text,confidence):return True,reads
    except (RuntimeError,OSError,SubprocessError):
        pass
    return False,reads


def _verify_spans(plane,proposed,plan,rendered,style,reads):
    """Recheck tiny or decorative words directly, protecting source ink."""
    for read in reads:
        normalized=_key(normalize_profanity(read['text']))
        if any(_key(normalize_profanity(word['text'])) in normalized
               for edit in plan['edits'] for word in edit['targets']):
            return False
    result=plane.warp(np.asarray(proposed.convert('RGBA')))
    source=plane.original
    changed=np.max(np.abs(result.astype(np.int16)-source.astype(np.int16)),axis=2)>28
    for word in plane.line['words']:
        if any(word['start']<edit['end'] and word['end']>edit['start'] for edit in plan['edits']):
            continue
        boxes=[box for char,box in plane.char_boxes if word['start']<=char['start'] and char['end']<=word['end']]
        for l,t,r,b in boxes:
            ink=style['mask'][t:b,l:r]>0
            if ink.any() and float(np.mean(changed[t:b,l:r][ink]))>.04:return False
    for edit,evidence in rendered:
        target=_key(edit['replacement'])
        l,t,r,b=evidence['plane_span']
        x1,y1,x2,y2=evidence['plane_new_ink']
        allowed=np.zeros((plane.height,plane.width),bool)
        margin=style['stroke']+2
        allowed[max(0,y1-margin):min(plane.height,y2+margin),
                max(0,x1-margin):min(plane.width,x2+margin)]=True
        old_ink=(style['mask']>0)
        span=np.zeros_like(old_ink)
        span[t:b,l:r]=True
        residual=old_ink&span&~allowed&~changed
        if residual.sum()>max(4,int(np.count_nonzero(old_ink&span)*.025)):
            return False
        all_edited=all(any(w['start']<item['end'] and w['end']>item['start'] for item in plan['edits'])
                       for w in plane.line['words'])
        if (all_edited or not plane.line['uncertain']) and any(read['confidence']>.72 and
                _key(read['text'])!=_key(plan['expected']) and
                len(_key(read['text']))>len(_key(plan['expected']))+(0 if all_edited else 1) for read in reads):
            return False
        regions=[(l,t,r,b),(max(l,x1-4),max(t,y1-4),min(r,x2+4),min(b,y2+4))]
        success=False
        for x,y,right,bottom in regions:
            data=result[y:bottom,x:right]
            if not data.size:continue
            candidates=[Image.fromarray(data)]
            # Use the actual composed pixels for an independent high-
            # contrast read of low-resolution outlined/transparent glyphs.
            fill=np.asarray(style['fill'],dtype=np.float32)
            distance=np.linalg.norm(data[:,:,:3].astype(np.float32)-fill,axis=2)
            mask=((distance<65)&(data[:,:,3]>100)).astype(np.uint8)*255
            if np.count_nonzero(mask)>10:
                candidates.append(Image.fromarray(mask).convert('RGB'))
            for candidate in candidates:
                if candidate.height<64:
                    candidate=candidate.resize((max(2,round(candidate.width*64/candidate.height)),64),
                                               Image.Resampling.LANCZOS)
                for language in ('cyrillic','eslav'):
                    try:text,confidence=recognize_crop(candidate,language=language)
                    except LineOCRError:continue
                    if _key(text)==target and confidence>=.55 and not _contains_profanity(text):
                        success=True;break
                if success:break
            if success:break
        if not success:return False
    return bool(rendered)


def _render_line(plane,current,style,plan,emit):
    styles=[style]+style.get('_alternatives',[])
    had_render=False
    def styled_plan(candidate):
        if candidate.get('uppercase') is not True:return plan
        edits=[dict(edit,replacement=edit['replacement'].upper()) for edit in plan['edits']]
        expected=plane.line['text']
        for edit in sorted(edits,key=lambda item:item['start'],reverse=True):
            expected=expected[:edit['start']]+edit['replacement']+expected[edit['end']:]
        return dict(plan,edits=edits,expected=expected)
    for candidate in styles:
        candidate_plan=styled_plan(candidate)
        proposed=current
        rendered=[]
        for edit in candidate_plan['edits']:
            result=render_span(plane,proposed,candidate,edit['start'],edit['end'],edit['replacement'])
            if result is None:break
            proposed,evidence=result
            rendered.append((edit,evidence))
        if len(rendered)!=len(candidate_plan['edits']):continue
        had_render=True
        verified,reads=_verify_line(plane,proposed,candidate_plan)
        if not verified:
            verified=_verify_spans(plane,proposed,candidate_plan,rendered,candidate,reads)
        emit({'stage':'line_verify','outcome':'verified' if verified else 'rejected',
              'line_box':plane.line['box'],'font':candidate['font'],'score':candidate['score'],
              'reads':[{k:v for k,v in read.items() if k!='text'} for read in reads]})
        if verified:return proposed,rendered,candidate,None
    # Individual CTC word boundaries can be too tight on connected type.
    # Reflow the entire line only with the verified complete expected text.
    untouched=[w for w in plane.line['words'] if not any(
        w['start']<edit['end'] and w['end']>edit['start'] for edit in plan['edits'])]
    for candidate in (styles[:2] if not untouched else []):
        if candidate['score']<.61:continue
        candidate_plan=styled_plan(candidate)
        full=render_span(plane,current,candidate,0,len(plane.line['text']),candidate_plan['expected'])
        if full is None:continue
        reflow,evidence=full
        had_render=True
        verified,reads=_verify_line(plane,reflow,candidate_plan)
        emit({'stage':'line_reflow','outcome':'verified' if verified else 'rejected',
              'font':candidate['font'],'line_box':plane.line['box'],
              'reads':[{k:v for k,v in read.items() if k!='text'} for read in reads]})
        if verified:return reflow,[(edit,evidence) for edit in candidate_plan['edits']],candidate,None
    return current,[],style,'verify_hold' if had_render else 'render_hold'


def _blur(current,line,word,neighbours=()):
    box=word.get('box')
    if not box:
        return None
    try:
        plane=LinePlane(current,line,neighbours)
        region=plane.span(word['start'],word['end'])
        if region is not None:
            l,t,r,b=region
            glyphs=[{'left':x1,'top':y1,'right':x2,'bottom':y2}
                    for char,(x1,y1,x2,y2) in plane.char_boxes
                    if word['start']<=char['start'] and char['end']<=word['end']]
            if glyphs:
                t=max(0,min(g['top'] for g in glyphs))
                b=min(plane.height,max(g['bottom'] for g in glyphs))
            local={'text':word.get('normalized') or word['text'],'x':l,'y':t,
                   'width':r-l,'height':b-t,'glyphs':glyphs}
            patch=Image.fromarray(plane.original.copy())
            match=blur_detected(patch,local)
            if match:
                mask=np.zeros((plane.height,plane.width),np.uint8)
                for x1,y1,x2,y2 in match['boxes']:mask[y1:y2,x1:x2]=255
                mask[~plane.valid]=0
                proposed,bounds=plane.commit(current,np.asarray(patch),mask)
                if bounds is not None:
                    current.paste(proposed)
                    return {'text':word['text'],'box':bounds,'boxes':[bounds]}
    except Exception:
        pass
    l,t,r,b=box
    glyphs=[{'left':c['box'][0],'top':c['box'][1],'right':c['box'][2],'bottom':c['box'][3]}
            for c in line.get('chars',[]) if c.get('box') and word['start']<=c['start'] and c['end']<=word['end']]
    normalized=word.get('normalized') or word['text']
    candidate={'text':normalized,'x':l,'y':t,'width':r-l,'height':b-t,'glyphs':glyphs}
    return blur_detected(current,candidate)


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


def process_line_image(source,destination,*,progress=None,proposal_cache=None,diagnostic=None,
                       cloud_vision=False,cloud_allowed=None,replace_words=True):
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
            'censored':[],'rewrite_candidates':[],'rewritten':[],
            'rewrite_diagnostics':diagnostics,'ocr_passes':{'line_ocr':len(lines)},
            'cloud_review':cloud_meta,'rewrite_unresolved':0}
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
    plans=plan_edits(lines,proposal_cache=proposal_cache,diagnostic=emit)
    current=original.copy()
    previous_styles=[]
    # Unchanged neighbouring captions provide valuable font/style evidence,
    # especially when the target consists of one unusual word.
    for line,plan in zip(lines,plans):
        if plan['edits'] or plan['unresolved'] or len(_key(line['text']))<5 or line['confidence']<.74:
            continue
        if not any(.70<(line['box'][3]-line['box'][1])/max(1,target_line['box'][3]-target_line['box'][1])<1.45
                   for target_line,_ in targets):continue
        try:
            style=infer_style(LinePlane(original,line,lines))
            if style is not None:previous_styles.append((line['box'][3]-line['box'][1],style))
        except (ValueError,OSError):pass
    for line,plan in zip(lines,plans):
        line_targets=[word for word in line['words'] if word['profane']]
        if not line_targets:
            continue
        pending=list(line_targets)
        if progress:progress()
        try:
            if plan['edits'] and not plan['unresolved']:
                plane=LinePlane(original,line,lines)
                style=infer_style(plane)
                if style is not None:
                    height=line['box'][3]-line['box'][1]
                    related=next((prior for old_height,prior in reversed(previous_styles)
                                  if .72<height/max(1,old_height)<1.40
                                  and np.linalg.norm(np.asarray(prior['fill'])-np.asarray(style['fill']))<42),None)
                    if related and related['font']!=style['font']:
                        style=infer_style(plane,preferred=related['font']) or style
                if style is None:
                    diagnostics['render_hold']+=len(line_targets)
                else:
                    proposed,rendered,accepted_style,reason=_render_line(plane,current,style,plan,emit)
                    if reason:
                        diagnostics[reason]+=len(line_targets)
                    else:
                        current=proposed
                        previous_styles.append((height,accepted_style))
                        for edit,evidence in rendered:
                            for word in edit['targets']:
                                record={'text':word['text'],'replacement':edit['replacement'],
                                        'basis':edit['basis'],**evidence}
                                report['rewritten'].append(record)
                                report['censored'].append({'text':word['text'],'box':evidence['box']})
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
                        _key(normalize_profanity(record['text']))==_key(word['normalized'])]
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
