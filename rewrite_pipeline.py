"""Local on-the-fly rewrite over the existing safe blur.

Known approvals and locally generated contextual substitutions can be used.
Any uncertain proposal or rendering error leaves the existing blur.
"""
from __future__ import annotations
import inspect,os,re,tempfile,time
from pathlib import Path
from PIL import Image,ImageOps,ImageDraw
from image_censor import censor_image
from rewrite_policy import trusted_replacement,guarded_model_replacement
from rewrite_render import infer_colour_variant,render_coloured_word,render_flat_word,render_outlined_photo_word,render_neutral_word,render_textured_word,render_transparent_outline_word,render_edge_inpaint_word,render_transparent_components_word,render_reconstructed_word,render_readable_caption,verify_rendered_word

def _unreadable_ocr_context(candidate):
 """Avoid inventing a meaning when both word and its context are OCR noise."""
 confidence=candidate.get('source_confidence')
 if not isinstance(confidence,(int,float)) or confidence>.05:return False
 from censor_rewrite import _morph
 from rewrite_policy import _recognized_profane_word,_contextual_fallback,_SHORT_CLEAN
 from russian_profanity import is_profanity
 morph=_morph()
 target=''.join(re.findall(r'[А-Яа-яЁё]+',str(candidate.get('text','')))).casefold()
 if not target or _recognized_profane_word(target,morph) or _contextual_fallback(target,target,0,morph):return False
 words=re.findall(r'[А-Яа-яЁё]+',str(candidate.get('context','')).casefold())
 unknown=[word for word in words if word!=target and word not in _SHORT_CLEAN and not is_profanity(word)
          and (not morph.word_is_known(word) or all('Abbr' in form.tag for form in morph.parse(word)))]
 return len(unknown)>=2


def unresolved_rewrite_count(report):
 """Count confirmed detections not replaced in a committed output."""
 if isinstance(report.get('rewrite_unresolved'),int):
  return max(0,report['rewrite_unresolved'])
 diagnostics=report.get('rewrite_diagnostics')
 if not isinstance(diagnostics,dict):return 0
 return max(0,int(diagnostics.get('detected',0))-int(diagnostics.get('rewritten',0)))


def _supports_metadata(fn):
 try:
  parameters=inspect.signature(fn).parameters.values()
  return any(p.name=='collect_rewrite' or p.kind==p.VAR_KEYWORD for p in parameters)
 except (ValueError,TypeError):return False

def _render_rotated_candidate(original,current,candidate,replacement,*,source_protected=(),diagnostic=None):
 """Render on the recognized, deskewed window and restore only that region."""
 try:
  info=candidate['rotation'];x,y,w,h=map(int,info['window']);border=int(info['border']);angle=float(info['angle'])
  original_size=original.size
  work_size=tuple(map(int,info.get('working_size',original_size)))
  if min(work_size)<=0 or max(work_size)>max(original_size):return None,False
  scaled=work_size!=original_size
  working_original=original.resize(work_size,Image.Resampling.LANCZOS) if scaled else original
  working_current=current.resize(work_size,Image.Resampling.LANCZOS) if scaled else current
  W,H=work_size
  if not (0<=x<x+w<=W and 0<=y<y+h<=H and 0<=border<=100 and 0<abs(angle)<=10):return None,False
  def rotate_window(image):
   padded=ImageOps.expand(image.crop((x,y,x+w,y+h)),border=border,fill=(0,0,0,0))
   return padded,padded.rotate(angle,resample=Image.Resampling.BICUBIC,expand=True,fillcolor=(0,0,0,0))
  padded,rotated=rotate_window(working_original);_,base=rotate_window(working_current)
  if list(rotated.size)!=info['scan_size'] or base.size!=rotated.size:return None,False
  c=dict(candidate);c.pop('rotation',None)
  c['blur_box']=c.get('rotated_blur_box',c['word_box'])
  if type(c.get('colour_variant')) is not int:c['colour_variant']=infer_colour_variant(rotated,c)
  renderers=[render_transparent_components_word]
  if type(c.get('colour_variant')) is int:renderers.append(render_coloured_word)
  renderers.extend((render_flat_word,render_outlined_photo_word,render_neutral_word,render_textured_word,render_transparent_outline_word,render_reconstructed_word,render_readable_caption))
  others=[b for b in c.get('protected_boxes',[]) if isinstance(b,list) and len(b)==4]
  attempted=False
  for renderer in renderers:
   rendered=renderer(rotated,base,c,replacement,other_boxes=others)
   if rendered is None:
    if diagnostic:diagnostic({'stage':'render','method':getattr(renderer,'__name__','renderer'),'outcome':'not_applicable'})
    continue
   attempted=True;proposed,evidence=rendered
   verified=verify_rendered_word(proposed,c,replacement,evidence)
   if diagnostic:diagnostic({'stage':'render','method':evidence.get('method',getattr(renderer,'__name__','renderer')),'outcome':'verified' if verified else 'ocr_rejected',**{k:evidence[k] for k in ('font','font_size','fill','stroke_width') if k in evidence}})
   if not verified:continue
   region=tuple(map(int,evidence['box']))
   mask=Image.new('L',rotated.size);ImageDraw.Draw(mask).rectangle((region[0],region[1],region[2]-1,region[3]-1),fill=255)
   restored=proposed.rotate(-angle,resample=Image.Resampling.BICUBIC,expand=False)
   restored_mask=mask.rotate(-angle,resample=Image.Resampling.BILINEAR,expand=False)
   cx,cy=rotated.width/2,rotated.height/2
   bounds=(round(cx-padded.width/2)+border,round(cy-padded.height/2)+border,round(cx-padded.width/2)+border+w,round(cy-padded.height/2)+border+h)
   restored=restored.crop(bounds);restored_mask=restored_mask.crop(bounds)
   changed_box=restored_mask.getbbox()
   if not changed_box:continue
   if scaled:
    sx,sy=original_size[0]/W,original_size[1]/H
    px,py=round(x*sx),round(y*sy)
    target_size=(round((x+w)*sx)-px,round((y+h)*sy)-py)
    restored=restored.resize(target_size,Image.Resampling.LANCZOS)
    restored_mask=restored_mask.resize(target_size,Image.Resampling.BILINEAR)
    changed_box=restored_mask.getbbox();x0,y0=px,py
   else:x0,y0=x,y
   if not changed_box:continue
   result=current.copy();result.paste(restored,(x0,y0),restored_mask)
   actual_box=[x0+changed_box[0],y0+changed_box[1],x0+changed_box[2],y0+changed_box[3]]
   if any(max(actual_box[0],b[0])<min(actual_box[2],b[2]) and max(actual_box[1],b[1])<min(actual_box[3],b[3]) for b in source_protected):continue
   evidence=dict(evidence,box=actual_box,rotation=angle)
   return (result,evidence),True
  return None,attempted
 except (KeyError,ValueError,TypeError,OSError,OverflowError):return None,False


def censor_and_rewrite(source,destination,*,censor_fn=censor_image,cloud_vision=False,cloud_allowed=None,progress=None,proposal_cache=None,diagnostic=None,line_aware=False,style_cache=None,allow_model=True):
 """Use the line-aware static route; retain the exhaustive OCR fallback."""
 if censor_fn is censor_image or line_aware:
  try:
   from line_image_pipeline import process_line_image
  except ImportError:
   if diagnostic:diagnostic({'stage':'line_ocr','outcome':'legacy_fallback','reason':'dependency_unavailable'})
  else:
   result=process_line_image(source,destination,progress=progress,proposal_cache=proposal_cache,diagnostic=diagnostic,
    cloud_vision=cloud_vision,cloud_allowed=cloud_allowed,allow_model=allow_model,**({'style_cache':style_cache} if style_cache is not None else {}))
   if result is not None:return result
 return _legacy_censor_and_rewrite(source,destination,censor_fn=censor_fn,cloud_vision=cloud_vision,
  cloud_allowed=cloud_allowed,progress=progress,proposal_cache=proposal_cache,diagnostic=diagnostic)


def _legacy_censor_and_rewrite(source,destination,*,censor_fn=censor_image,cloud_vision=False,cloud_allowed=None,progress=None,proposal_cache=None,diagnostic=None):
 """Produce baseline first, then replace only independently approved words."""
 source=Path(source);destination=Path(destination)
 started=time.monotonic()
 def emit(event):
  if diagnostic:
   diagnostic(dict(event,elapsed_s=round(time.monotonic()-started,3)))
 kwargs={}
 if cloud_vision:kwargs={'cloud_vision':True,'cloud_allowed':cloud_allowed}
 if not _supports_metadata(censor_fn):return censor_fn(source,destination,**kwargs)
 result=censor_fn(source,destination,collect_rewrite=True,**kwargs)
 candidates=result.get('rewrite_candidates',[])
 detected=result.get('censored',[])
 detected_count=len(detected) if isinstance(detected,list) else int(detected or 0)
 diagnostics={'detected':detected_count,'candidates':len(candidates),'unlocated':max(0,detected_count-len(candidates)),'no_candidate':0,'render_hold':0,'verify_hold':0,'exceptions':0,'rewritten':0}
 result['rewrite_diagnostics']=diagnostics
 emit({'stage':'ocr','outcome':'complete','detected':detected_count,'candidates':len(candidates),
       'passes':result.get('ocr_passes')})
 if diagnostics['unlocated']:emit({'stage':'geometry','outcome':'unlocated','count':diagnostics['unlocated']})
 if not candidates or not destination.is_file():
  return result
 try:
  with Image.open(source) as s:original=ImageOps.exif_transpose(s).convert('RGBA')
  with Image.open(destination) as d:current=d.convert('RGBA')
 except (OSError,ValueError):return result
 if original.size!=current.size:return result
 changed=[];all_boxes=[m.get('box') for m in result.get('censored',[]) if isinstance(m,dict) and isinstance(m.get('box'),list) and len(m['box'])==4]
 for index,c in enumerate(candidates,1):
  def event(info):emit(dict(info,candidate=index))
  try:
   event({'stage':'candidate','outcome':'started','word_box':c.get('word_box'),'blur_box':c.get('blur_box'),'protected_boxes':c.get('protected_boxes',[]),'style_reference_count':len(c.get('style_neighbors',[])),'rotated':bool(c.get('rotation'))})
   # Periods, commas and colons in a single OCR result are often picture or
   # timestamp artefacts. Preserve them only when another read confirms them.
   target=c.get('text','')
   if isinstance(target,str) and not c.get('punctuation_hint'):target=target.rstrip('.,:;')
   context=c.get('context','');key=None
   chosen=trusted_replacement(context,target)
   if not chosen and _unreadable_ocr_context(c):
    diagnostics['no_candidate']+=1
    event({'stage':'semantic','outcome':'no_candidate','reason':'unreadable_ocr_context'})
    continue
   if not chosen:
    key=(context,target) if isinstance(context,str) and isinstance(target,str) else None
    chosen=proposal_cache.get(key) if isinstance(proposal_cache,dict) and key is not None else None
    if not chosen:
     if progress:progress()
     chosen=guarded_model_replacement(context,target,diagnostic=event) if diagnostic else guarded_model_replacement(context,target)
   cached_choice=dict(chosen) if isinstance(chosen,dict) else None
   if not chosen:
    diagnostics['no_candidate']+=1
    event({'stage':'semantic','outcome':'no_candidate'})
    continue
   event({'stage':'semantic','outcome':'selected','basis':chosen.get('basis')})
   hint=c.get('punctuation_hint')
   if hint in ('!','?',',') and not re.search(r'[!?.,…:;]$',chosen['replacement']):
    chosen=dict(chosen,replacement=chosen['replacement']+hint)
   if progress:progress()
   this_box=c.get('blur_box');others=[b for b in all_boxes if b!=this_box]
   others.extend(b for b in c.get('protected_boxes',[]) if isinstance(b,list) and len(b)==4)
   if 'rotation' in c:
    accepted,rendered_any=_render_rotated_candidate(original,current,c,chosen['replacement'],source_protected=[b for b in all_boxes if b!=this_box],diagnostic=event)
    if accepted is None:
     diagnostics['verify_hold' if rendered_any else 'render_hold']+=1
     event({'stage':'candidate','outcome':'verify_hold' if rendered_any else 'render_hold'})
     continue
    current,evidence=accepted
    if key is not None and isinstance(proposal_cache,dict) and cached_choice:proposal_cache[key]=cached_choice
    changed.append({'text':c.get('text',''),'replacement':chosen['replacement'],'basis':chosen['basis'],'box':evidence['box']})
    continue
   render_candidate=dict(c)
   if type(render_candidate.get('colour_variant')) is not int:
    render_candidate['colour_variant']=infer_colour_variant(original,render_candidate)
   renderers=[render_transparent_components_word]
   if type(render_candidate.get('colour_variant')) is int:renderers.append(render_coloured_word)
   renderers.extend((render_flat_word,render_outlined_photo_word,render_neutral_word,render_textured_word,render_transparent_outline_word,render_edge_inpaint_word,render_reconstructed_word,render_readable_caption))
   accepted=None;rendered_any=False
   for renderer in renderers:
    attempt_start=time.monotonic()
    protected=others
    if renderer in (render_reconstructed_word,render_readable_caption):
     protected=others+[b for b in render_candidate.get('adjacent_boxes',[]) if isinstance(b,list) and len(b)==4]
    rendered=renderer(original,current,render_candidate,chosen['replacement'],other_boxes=protected)
    if rendered is None:
     event({'stage':'render','method':getattr(renderer,'__name__','renderer'),'outcome':'not_applicable','attempt_s':round(time.monotonic()-attempt_start,3)})
     continue
    rendered_any=True
    proposed,evidence=rendered
    verified=verify_rendered_word(proposed,render_candidate,chosen['replacement'],evidence)
    event({'stage':'render','method':evidence.get('method',getattr(renderer,'__name__','renderer')),'outcome':'verified' if verified else 'ocr_rejected','attempt_s':round(time.monotonic()-attempt_start,3),**{k:evidence[k] for k in ('font','font_size','fill','stroke_width') if k in evidence}})
    if verified:
     accepted=(proposed,evidence);break
   if accepted is None:
    diagnostics['verify_hold' if rendered_any else 'render_hold']+=1
    event({'stage':'candidate','outcome':'verify_hold' if rendered_any else 'render_hold'})
    continue
   proposed,evidence=accepted
   current=proposed
   if key is not None and isinstance(proposal_cache,dict) and cached_choice:proposal_cache[key]=cached_choice
   changed.append({'text':c.get('text',''),'replacement':chosen['replacement'],'basis':chosen['basis'],'box':evidence['box']})
  except Exception as exc:
   # No user input or provider text is logged. Preserve the proven baseline.
   diagnostics['exceptions']+=1
   event({'stage':'candidate','outcome':'exception','error_type':type(exc).__name__})
   print('rewrite candidate held:',type(exc).__name__,flush=True)
 if not changed:return result
 tmp=None
 try:
  with tempfile.NamedTemporaryFile(prefix='rewrite-output-',suffix=destination.suffix,dir=destination.parent,delete=False) as f:tmp=Path(f.name)
  if destination.suffix.lower()=='.webp':current.save(tmp,format='WEBP',lossless=True)
  elif destination.suffix.lower()=='.png':current.save(tmp,format='PNG')
  else:return result
  os.replace(tmp,destination);tmp=None
  result['rewritten']=changed
  diagnostics['rewritten']=len(changed)
  emit({'stage':'output','outcome':'saved','rewritten':len(changed)})
 except (OSError,ValueError) as exc:
  emit({'stage':'output','outcome':'save_failed','error_type':type(exc).__name__})
 finally:
  if tmp is not None:
   try:tmp.unlink(missing_ok=True)
   except OSError:pass
 return result
