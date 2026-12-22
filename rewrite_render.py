"""Conservative local rendering for a colour-isolated OCR word.

Return None when geometry, style or removal cannot be established. Callers must
retain the independently-produced blurred image on any failure. This does not
judge the semantic quality of a proposed replacement.
"""
from __future__ import annotations
import math,re,subprocess,tempfile,sys,threading
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont,ImageFilter
import numpy as np
import cv2
from russian_profanity import profanity_spans

FONT_ROOT=Path('C:/Windows/Fonts')
_EDGE_INPAINT_SLOT=threading.BoundedSemaphore(1)

def _valid_replacement(replacement):
 """Accept a bounded Russian word or caption with natural punctuation."""
 return (isinstance(replacement,str) and 0<len(replacement)<=100 and
         len(re.findall(r'[А-Яа-яЁё]+',replacement))<=14 and
         bool(re.fullmatch(r'[А-Яа-яЁё]+(?:[ ,.!?…:;–—-]+[А-Яа-яЁё]+)*[,.!?…:;]{0,3}',replacement)) and
         not profanity_spans(replacement))


def _intersects(a,b):
 return max(a[0],b[0])<min(a[2],b[2]) and max(a[1],b[1])<min(a[3],b[3])

def _has_white_word_on_dark_surroundings(source:Image.Image, word_box):
 """Detect white glyphs so a coloured photo is not mistaken for their ink.

 Compare the OCR word with its surrounding visible pixels; white paper or
 transparent areas must not be mistaken for white lettering.
 """
 try:
  x1,y1,x2,y2=map(float,word_box)
  W,H=source.size
  x1,y1,x2,y2=math.floor(x1),math.floor(y1),math.ceil(x2),math.ceil(y2)
  if not (0<=x1<x2<=W and 0<=y1<y2<=H):return False
  margin=max(3,min(15,math.ceil((y2-y1)*.23)))
  left,top,right,bottom=max(0,x1-margin),max(0,y1-margin),min(W,x2+margin),min(H,y2+margin)
  a=np.asarray(source.convert('RGBA'))[top:bottom,left:right]
  rgb=a[:,:,:3].astype(np.int16);visible=a[:,:,3]>100
  white=(rgb.min(axis=2)>=200)&((rgb.max(axis=2)-rgb.min(axis=2))<=45)&visible
  core=np.zeros(visible.shape,dtype=bool);core[y1-top:y2-top,x1-left:x2-left]=True
  rim=~core
  nc=int(np.count_nonzero(core&visible));nr=int(np.count_nonzero(rim&visible))
  if nc<30 or nr<30:return False
  return (np.count_nonzero(white&core)/nc>=.08 and
          np.count_nonzero(white&rim)/nr<.10)
 except (ValueError,TypeError,IndexError):return False


def infer_colour_variant(source:Image.Image, candidate:dict):
 """Infer a foreground hue within an OCR word when colour OCR missed it."""
 try:
  x1,y1,x2,y2=map(int,candidate['word_box'])
  W,H=source.size
  if not (0<=x1<x2<=W and 0<=y1<y2<=H):return None
  if _has_white_word_on_dark_surroundings(source,(x1,y1,x2,y2)):return None
  crop=source.convert('RGBA').crop((x1,y1,x2,y2));rgba=np.asarray(crop);hsv=np.asarray(crop.convert('HSV'))
  saturated=(hsv[:,:,1]>120)&(hsv[:,:,2]>110)&(rgba[:,:,3]>100)
  if np.count_nonzero(saturated)<max(30,int((x2-x1)*(y2-y1)*.025)):return None
  hues=hsv[:,:,0][saturated];hist=np.bincount(hues,minlength=256)
  counts=[int(sum(hist[(i+j)%256] for j in range(43))) for i in range(0,252,21)]
  best=max(range(len(counts)),key=counts.__getitem__)
  if counts[best]<.5*len(hues):return None
  return best*21
 except (ValueError,TypeError,KeyError,IndexError):return None


def render_coloured_word(source:Image.Image, blurred:Image.Image, candidate:dict, replacement:str, *, other_boxes=()):
 """Return (new image, evidence) or None; never mutate source/blurred.

 Only one upright colour-isolated word with a clearly separable foreground
 is currently supported. The changed rectangle is bounded and cannot overlap
 another censorship region. Other kinds of text remain blurred.
 """
 if source.mode!='RGBA' or blurred.mode!='RGBA' or source.size!=blurred.size:return None
 if not _valid_replacement(replacement):return None
 variant=candidate.get('colour_variant')
 if type(variant) is not int or not 0<=variant<252:return None
 try:
  x1,y1,x2,y2=map(float,candidate['word_box'])
  bl=list(map(int,candidate['blur_box']))
 except (KeyError,ValueError,TypeError):return None
 W,H=source.size;w=x2-x1;h=y2-y1
 if not (w>=24 and h>=12 and 0<=x1<x2<=W and 0<=y1<y2<=H):return None
 if _has_white_word_on_dark_surroundings(source,(x1,y1,x2,y2)):return None
 margin=max(5,min(15,math.ceil(h*.23)))
 box=[max(0,math.floor(x1)-margin),max(0,math.floor(y1)-margin),min(W,math.ceil(x2)+margin),min(H,math.ceil(y2)+margin)]
 if any(_intersects(box,other) for other in other_boxes):return None
 a=np.asarray(source);hsv=np.asarray(source.convert('HSV'));y,x=np.indices((H,W));roi=(x>=box[0])&(x<box[2])&(y>=box[1])&(y<box[3])
 dist=(hsv[:,:,0].astype(np.int16)-variant)%256
 primary=(dist<43)&(hsv[:,:,1]>100)&(hsv[:,:,2]>110)&(a[:,:,3]>100)&roi
 if np.count_nonzero(primary)<max(30,int(w*h*.025)):return None
 # Include nearby saturated outlines with a related hue. Large contiguous
 # coloured backgrounds are excluded by coverage and edge contact checks.
 selected_hue=int(np.median(hsv[:,:,0][primary]))
 hd=np.abs(hsv[:,:,0].astype(np.int16)-selected_hue);hd=np.minimum(hd,256-hd)
 coloured=(hd<=60)&(hsv[:,:,1]>100)&(hsv[:,:,2]>90)&(a[:,:,3]>80)&roi
 mask=cv2.dilate(coloured.astype('uint8'),np.ones((7,7),dtype='uint8'))>0
 mask &= roi
 if np.count_nonzero(mask)>0.78*(box[2]-box[0])*(box[3]-box[1]):return None
 fg=np.median(a[:,:,:3][primary],axis=0).astype(int).tolist()
 ring=coloured&~primary
 stroke=np.median(a[:,:,:3][ring],axis=0).astype(int).tolist() if np.count_nonzero(ring)>20 else fg
 has_stroke=np.count_nonzero(ring)>20 and sum(abs(int(fg[i])-int(stroke[i])) for i in range(3))>=80
 if not has_stroke:
  # Dark outlines must form a narrow ring near the coloured letters,
  # rather than simply being the dark photographic background.
  near=mask&~coloured&(a[:,:,3]>100)
  outside=roi&~mask&(a[:,:,3]>100)
  dark=np.max(a[:,:,:3],axis=2)<90
  if np.count_nonzero(near)>20 and np.count_nonzero(outside)>20:
   dark_near=np.mean(dark[near]);dark_outside=np.mean(dark[outside])
   has_stroke=dark_near>.20 and dark_near>dark_outside+.18
  stroke=[0,0,0] if has_stroke else fg
 mask8=mask.astype('uint8')*255
 try:
  new_rgb=cv2.inpaint(a[:,:,:3].copy(),mask8,5,cv2.INPAINT_TELEA)
  new_alpha=cv2.inpaint(a[:,:,3].copy(),mask8,5,cv2.INPAINT_TELEA)
 except cv2.error:return None
 im=Image.fromarray(np.dstack((new_rgb,new_alpha)),'RGBA');draw=ImageDraw.Draw(im)
 font_path=FONT_ROOT/('ariblk.ttf' if has_stroke else 'arialbd.ttf')
 if not font_path.is_file():return None
 stroke_width=max(1,min(7,round(h*.09))) if has_stroke else 0
 available_width=box[2]-box[0]-4;available_height=box[3]-box[1]-2
 chosen=None
 for size in range(min(140,max(12,math.ceil(h*1.25))),11,-1):
  font=ImageFont.truetype(str(font_path),size);bb=draw.textbbox((0,0),replacement,font=font,stroke_width=stroke_width)
  if bb[2]-bb[0]<=available_width and bb[3]-bb[1]<=available_height:
   chosen=(font,bb);break
 if chosen is None:return None
 font,bb=chosen
 # Reject a replacement whose letters must shrink to illegibility.
 if font.size < max(12,h*.43):return None
 tx=box[0]+(available_width-(bb[2]-bb[0]))/2+2-bb[0]
 ty=box[1]+(available_height-(bb[3]-bb[1]))/2+1-bb[1]
 draw.text((round(tx),round(ty)),replacement,font=font,fill=tuple(fg)+(255,),stroke_width=stroke_width,stroke_fill=tuple(stroke)+(255,))
 result=blurred.copy();result.paste(im.crop(tuple(box)),tuple(box))
 return result,{'method':'colour_isolated_local','box':box,'font':font_path.name,'font_size':font.size,'stroke_width':stroke_width,'fill':fg,'stroke':stroke,'masked_pixels':int(np.count_nonzero(mask))}


def render_flat_word(source:Image.Image, blurred:Image.Image, candidate:dict, replacement:str, *, other_boxes=()):
 """Replace dark letters on an opaque, consistently light background."""
 if source.mode!='RGBA' or blurred.mode!='RGBA' or source.size!=blurred.size:return None
 if not _valid_replacement(replacement):return None
 try:x1,y1,x2,y2=map(float,candidate['word_box'])
 except (KeyError,ValueError,TypeError):return None
 W,H=source.size;w=x2-x1;h=y2-y1
 if not (w>=18 and h>=10 and 0<=x1<x2<=W and 0<=y1<y2<=H):return None
 margin=max(2,min(5,math.ceil(h*.15)))
 box=[max(0,math.floor(x1)-margin),max(0,math.floor(y1)-margin),min(W,math.ceil(x2)+margin),min(H,math.ceil(y2)+margin)]
 if any(_intersects(box,other) for other in other_boxes):return None
 a=np.asarray(source);rgb=a[:,:,:3];alpha=a[:,:,3];yy,xx=np.indices((H,W));roi=(xx>=box[0])&(xx<box[2])&(yy>=box[1])&(yy<box[3]);opaque=alpha>240
 bright=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)>185
 # Require a substantial, consistently light background inside and around
 # the word. Transparent neighbours are ignored, never filled wholesale.
 local=roi&opaque
 if np.count_nonzero(local)<50 or np.count_nonzero(bright&local)/np.count_nonzero(local)<.35:return None
 rim=((xx<box[0]+2)|(xx>=box[2]-2)|(yy<box[1]+2)|(yy>=box[3]-2))&local
 if np.count_nonzero(rim)<10 or np.count_nonzero(bright&rim)/np.count_nonzero(rim)<.65:return None
 dark=(np.max(rgb,axis=2)<135)&local
 if np.count_nonzero(dark)<max(12,int(w*h*.025)) or np.count_nonzero(dark&rim)/max(1,np.count_nonzero(rim))>.1:return None
 # Dark outlines can surround coloured letters; masking only black pixels would
 # leave the original text visible. Hold when nearby saturated ink differs
 # strongly from the local background. A colour renderer may handle it instead.
 hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV);background_hue=float(np.median(hsv[:,:,0][rim]))
 distance=np.abs(hsv[:,:,0].astype('float32')-background_hue);distance=np.minimum(distance,180-distance)
 near_dark=cv2.dilate(dark.astype('uint8'),np.ones((7,7),dtype='uint8'))>0
 coloured=(hsv[:,:,1]>100)&(hsv[:,:,2]>135)&(distance>20)&near_dark&local
 if np.count_nonzero(coloured)>max(20,int(np.count_nonzero(local)*.02)):return None
 # Include the antialiased edge of the letters. The background around the
 # word already passed the light-field check, so a nearby darker contour
 # is part of the old text rather than an unrelated paper feature.
 if h>25:
  gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
  background=float(np.median(gray[bright&rim]))
  halo=(gray<min(225,background-12))&near_dark&local
  mask=cv2.dilate((dark|halo).astype('uint8'),np.ones((5,5),dtype='uint8'))>0
 else:
  mask=cv2.dilate(dark.astype('uint8'),np.ones((3,3),dtype='uint8'))>0
 mask &= local
 if np.count_nonzero(mask)>.65*np.count_nonzero(local):return None
 # Reconstruct the existing paper or background texture instead of painting
 # white rectangles. A sparse small word is rendered in a lighter rounded face.
 out=np.array(source).copy()
 try:out[:,:,:3]=cv2.inpaint(rgb,mask.astype('uint8')*255,3,cv2.INPAINT_TELEA)
 except cv2.error:return None
 im=Image.fromarray(out,'RGBA');draw=ImageDraw.Draw(im)
 sparse=np.count_nonzero(dark)/max(1,np.count_nonzero(local))<.16 and h<=25
 font_path=_match_light_font(source,candidate['word_box'],candidate.get('text',''),
     FONT_ROOT/('comic.ttf' if sparse else 'arialbd.ttf'),candidate.get('style_neighbors',()),dark_ink=True)
 if not font_path.is_file():return None
 available_width=box[2]-box[0]-2;available_height=box[3]-box[1]-2;chosen=None
 for size in range(min(140,max(12,math.ceil(h*1.35))),9,-1):
  font=ImageFont.truetype(str(font_path),size);bb=draw.textbbox((0,0),replacement,font=font)
  if bb[2]-bb[0]<=available_width and bb[3]-bb[1]<=available_height:
   chosen=(font,bb);break
 if chosen is None:return None
 font,bb=chosen
 if font.size<max(10,h*.5):return None
 tx=box[0]+(available_width-(bb[2]-bb[0]))/2+1-bb[0]
 ty=box[1]+(available_height-(bb[3]-bb[1]))/2+1-bb[1]
 draw.text((round(tx),round(ty)),replacement,font=font,fill=(0,0,0,255))
 result=blurred.copy();result.paste(im.crop(tuple(box)),tuple(box))
 return result,{'method':'flat_white_local','box':box,'font':font_path.name,'font_size':font.size,'masked_pixels':int(np.count_nonzero(mask))}


def _normalize_font_mask(bits):
 yy,xx=np.nonzero(bits)
 if len(xx)<10:return None
 trimmed=bits[min(yy):max(yy)+1,min(xx):max(xx)+1].astype('uint8')*255
 return cv2.resize(trimmed,(256,64),interpolation=cv2.INTER_AREA)>110


from functools import lru_cache

@lru_cache(maxsize=384)
def _font_template(name,text):
 try:
  face=ImageFont.truetype(str(FONT_ROOT/name),72)
  bb=face.getbbox(text);canvas=Image.new('L',(max(1,bb[2]-bb[0]+4),max(1,bb[3]-bb[1]+4)))
  ImageDraw.Draw(canvas).text((2-bb[0],2-bb[1]),text,font=face,fill=255)
  return _normalize_font_mask(np.asarray(canvas)>120)
 except (OSError,ValueError):return None


def _match_light_font(source, word_box, target, default, neighbors=(), *, dark_ink=False):
 """Match typeface to the target and readable neighbors on the same line."""
 samples=[];neighbor_slants=[]
 def add(box, text, weight):
  # Keep actual word spaces for line-level OCR and compare glyph silhouettes.
  letters=' '.join(re.findall(r'[А-Яа-яЁё]+',str(text)))
  if len(letters)<3:return
  try:
   x1,y1,x2,y2=map(float,box)
   W,H=source.size
   if x2<=x1 or y2<=y1:return
   core=np.asarray(source.crop((max(0,math.floor(x1)),max(0,math.floor(y1)),min(W,math.ceil(x2)),min(H,math.ceil(y2)))).convert('RGB'))
   if not core.size:return
   if dark_ink:core=255-core
   mask=(core.min(axis=2)>175)&((core.max(axis=2).astype(int)-core.min(axis=2))<65)
   observed=_normalize_font_mask(mask)
   if observed is None or np.mean(observed)>.75:return
   variants=[letters]
   if dark_ink and letters.islower():variants.append(letters.capitalize())
   if letters[-1:].lower()=='и':variants.append(letters[:-1]+('Й' if letters[-1].isupper() else 'й'))
   samples.append((variants,observed,weight))
   if weight>1:
    # Slant is measurable even in a small compressed serif caption, where
    # whole-word shape matching can be too weak to select a face.
    bright=(core.min(axis=2)>max(95,int(np.percentile(core.min(axis=2),90)*.55)))
    _,labels,stats,_=cv2.connectedComponentsWithStats(bright.astype('uint8'),8)
    slants=[]
    for i,(_,_,cw,ch,area) in enumerate(stats[1:],1):
     if ch<max(5,core.shape[0]*.35) or cw>ch*1.9 or area<8:continue
     yy,xx=np.nonzero(labels==i)
     if np.var(yy)<2:continue
     slants.append(float(np.mean((yy-yy.mean())*(xx-xx.mean()))/np.var(yy)))
    if len(slants)>=3:neighbor_slants.append(float(np.median(slants)))
  except (TypeError,ValueError):return
 add(word_box,target,1.0)
 for neighbor in neighbors:
  if isinstance(neighbor,dict):add(neighbor.get('box'),neighbor.get('text',''),1.8)
 if not samples:return default
 names={default.name,'arial.ttf','arialbd.ttf','ariali.ttf','arialbi.ttf','ariblk.ttf','impact.ttf',
        'georgia.ttf','georgiab.ttf','georgiaz.ttf','georgiai.ttf','times.ttf','timesbd.ttf','timesi.ttf','timesbi.ttf',
        'cambria.ttc','cambriab.ttf','cambriai.ttf','cambriaz.ttf','comic.ttf','comicbd.ttf','tahoma.ttf','tahomabd.ttf'}
 if dark_ink:
  names.update(('segoesc.ttf','segoescb.ttf','segoepr.ttf','segoeprb.ttf','Gabriola.ttf','comici.ttf','comicz.ttf','calibrii.ttf','calibriz.ttf'))
 scores={}
 for name in sorted(names):
  if not (FONT_ROOT/name).is_file():continue
  total=0.;weights=0.
  for variants,observed,weight in samples:
   best=0.
   for text in variants:
    template=_font_template(name,text)
    if template is None:continue
    overlap=np.count_nonzero(template&observed)
    score=2*overlap/max(1,np.count_nonzero(template)+np.count_nonzero(observed))
    best=max(best,score)
   if best>0:
    total+=best*weight;weights+=weight
  if weights:scores[name]=total/weights
 if not scores:return default
 measured_slant=float(np.median(neighbor_slants)) if neighbor_slants else None
 upright=measured_slant is not None and abs(measured_slant)<=.10
 italic=measured_slant is not None and measured_slant<=-.13
 companions={'georgiaz.ttf':'georgiab.ttf','georgiai.ttf':'georgia.ttf','arialbi.ttf':'arialbd.ttf',
             'ariali.ttf':'arial.ttf','timesbi.ttf':'timesbd.ttf','timesi.ttf':'times.ttf',
             'cambriaz.ttf':'cambriab.ttf','cambriai.ttf':'cambria.ttc'}
 if upright:
  scores={name:value for name,value in scores.items() if name not in companions}
 elif italic:
  italic_scores={name:value for name,value in scores.items() if name in companions}
  if italic_scores:
   winner=max(italic_scores,key=italic_scores.get)
   if italic_scores[winner]>=.42:return FONT_ROOT/winner
 best=max(scores,key=scores.get)
 threshold=(.52 if len(samples)>1 else .60) if dark_ink else (.60 if len(samples)>1 else .66)
 margin=.04 if len(samples)>1 else .07
 if scores[best]>=threshold and scores[best]>=scores.get(default.name,0)+margin:return FONT_ROOT/best
 if upright and default.name in companions and (FONT_ROOT/companions[default.name]).is_file():
  return FONT_ROOT/companions[default.name]
 if italic and default.name not in companions:
  reverse={upright_name:italic_name for italic_name,upright_name in companions.items()}
  if default.name in reverse and (FONT_ROOT/reverse[default.name]).is_file():return FONT_ROOT/reverse[default.name]
 return default


def render_neutral_word(source:Image.Image, blurred:Image.Image, candidate:dict, replacement:str, *, other_boxes=()):
 """Redraw isolated light lettering on transparency or an even dark background.

 A surrounding alpha/colour boundary and geometry gate keep neighbouring words
 and artwork out of the changed rectangle; uncertain regions return None.
 """
 if source.mode!='RGBA' or blurred.mode!='RGBA' or source.size!=blurred.size:return None
 if not _valid_replacement(replacement):return None
 try:x1,y1,x2,y2=map(float,candidate['word_box'])
 except (KeyError,ValueError,TypeError):return None
 W,H=source.size;w=x2-x1;h=y2-y1
 if not (w>=18 and h>=10 and 0<=x1<x2<=W and 0<=y1<y2<=H):return None
 margin=max(4,min(9,math.ceil(h*.12)))
 box=[max(0,math.floor(x1)-margin),max(0,math.floor(y1)-margin),min(W,math.ceil(x2)+margin),min(H,math.ceil(y2)+margin)]
 if any(_intersects(box,other) for other in other_boxes):return None
 # A longer substitute can use verified empty dark space to its right. This
 # keeps its font close to neighbouring words without touching other text.
 hint=candidate.get('line_height')
 try:
  if isinstance(hint,(int,float)) and h*.65<=hint<=h*1.45 and (FONT_ROOT/'georgiaz.ttf').is_file():
   preferred=ImageFont.truetype(str(FONT_ROOT/'georgiaz.ttf'),min(140,max(12,math.ceil(hint*1.1))))
   bb=ImageDraw.Draw(source).textbbox((0,0),replacement,font=preferred,stroke_width=2)
   need=max(0,(bb[2]-bb[0]+4)-(box[2]-box[0]))
   proposed=[box[0],box[1],min(W,box[2]+need),box[3]]
   if 0<need<=min(200,w) and proposed[2]-box[2]>=need and not any(_intersects(proposed,other) for other in other_boxes):
    extension=np.asarray(source.crop((box[2],box[1],proposed[2],box[3])))
    initial=np.asarray(source.crop(tuple(box)))
    gray_ext=cv2.cvtColor(extension[:,:,:3],cv2.COLOR_RGB2GRAY)
    rim=cv2.cvtColor(initial[:,-2:,:3],cv2.COLOR_RGB2GRAY)
    if (np.mean(extension[:,:,3]>240)>.98 and np.percentile(gray_ext,98)<105 and
        np.percentile(gray_ext,90)-np.percentile(gray_ext,10)<35 and
        abs(float(np.median(gray_ext))-float(np.median(rim)))<25):box=proposed
 except (OSError,ValueError,TypeError,cv2.error):
  pass
 a=np.array(source.crop(tuple(box))); rgb=a[:,:,:3];alpha=a[:,:,3]
 bh,bw=alpha.shape;rim=np.zeros_like(alpha,dtype=bool);rim[:2,:]=True;rim[-2:,:]=True;rim[:,:2]=True;rim[:,-2:]=True
 transparent=np.mean(alpha[rim]<20)>=.85 and np.mean(alpha<20)>=.40
 gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
 if transparent:
  # Any solid foreground touching the outside may belong to another object.
  if np.mean(alpha[rim]>80)>.12:return None
  ink=(alpha>35)
  if np.count_nonzero(ink)<max(20,int(w*h*.025)):return None
  out=a.copy();out[:,:,:]=0;method='transparent_neutral_local'
  font_path=FONT_ROOT/'arial.ttf'; fill=(255,255,255,255); stroke=(0,0,0,255);sw=max(1,min(3,round(h*.04)))
 else:
  # The neighbourhood must be consistently opaque and dark. Bright objects,
  # complex backgrounds and lettering touching the boundary stay blurred.
  if np.mean(alpha>240)<.98:return None
  bg=float(np.median(gray[rim])); spread=float(np.percentile(gray[rim],90)-np.percentile(gray[rim],10))
  textured = spread>45
  # A photographic background is eligible only when its boundary stays
  # substantially darker than the lettering and contains no bright object.
  if bg>105 or spread>75 or (textured and np.percentile(gray[rim],98)>=130):return None
  ink=(gray>max(145,bg+65))
  if np.count_nonzero(ink)<max(20,int(w*h*.025)) or np.mean(ink[rim])>.10:return None
  # On a uniform nearly-black background, include anti-aliased grey edges of
  # the old letters: retaining them makes the original word visible under
  # the replacement. Textured photos keep the more conservative threshold.
  removal=ink
  if not textured:
   # The anti-aliased boundary can be far below the bright OCR threshold,
   # particularly white lettering on blue/coloured matte backgrounds.
   radius=max(3,min(7,round(h*.15)))
   near_ink=cv2.dilate(ink.astype('uint8'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1)))>0
   removal=ink|((gray>bg+max(12,spread*.45+8))&near_ink)
  # Black outlines are distinct from a mid-tone background. Removing only
  # white fill leaves the original letters visible beneath the replacement.
  if bg>=55:
   near=cv2.dilate(ink.astype('uint8'),np.ones((11,11),dtype='uint8'))>0
   removal=removal|((gray<min(80,bg-30))&near)
  flat_background=spread<=18 and np.mean(ink[rim])<.025
  if flat_background:
   # Compression around old letters can produce dark outlines as well as
   # bright halos. Include both deviations inside the actual OCR rectangle.
   low,high=np.percentile(gray[rim],[2,98])
   core=np.zeros_like(gray,dtype=bool)
   core[max(0,math.floor(y1)-box[1]):min(bh,math.ceil(y2)-box[1]),max(0,math.floor(x1)-box[0]):min(bw,math.ceil(x2)-box[0])]=True
   removal|=core&((gray<low-4)|(gray>high+4))
  mask=cv2.dilate(removal.astype('uint8'),np.ones((3,3),dtype='uint8'))
  if np.mean(mask)>(.75 if flat_background else .65):return None
  try:clean=cv2.inpaint(rgb,mask*255,4,cv2.INPAINT_TELEA)
  except cv2.error:return None
  if flat_background:
   lower,upper=np.percentile(rgb[rim],[2,98],axis=0)
   clean[mask>0]=np.clip(clean[mask>0],np.maximum(0,lower-3),np.minimum(255,upper+3)).astype('uint8')
  out=np.dstack((clean,alpha));method='dark_neutral_local'
  upper=str(candidate.get('text','')).isupper()
  font_path=FONT_ROOT/('arialbd.ttf' if upper else 'arialbd.ttf' if textured else 'georgiaz.ttf');fill=(255,255,255,255);stroke=(0,0,0,255);sw=max(1,min(2,round(h*.035)))
  font_path=_match_light_font(source,candidate['word_box'],candidate.get('text',''),font_path,candidate.get('style_neighbors',()))
  # A visible outline needs evidence, not an automatic black border.
  if candidate.get('style_neighbors'):
   try:sw=min(sw,_reconstruction_style(source,box,[math.floor(x1),math.floor(y1),math.ceil(x2),math.ceil(y2)],candidate.get('text',''))[3])
   except (ValueError,TypeError,cv2.error):pass
  # Use actual light ink from the reference, including soft coloured whites.
  soft_radius=0.
  for neighbor in candidate.get('style_neighbors',[]):
   try:
    nb=source.crop(tuple(map(int,neighbor['box']))).convert('RGB')
    pixels=np.asarray(nb);gray_nb=cv2.cvtColor(pixels,cv2.COLOR_RGB2GRAY)
    local_bg=float(np.percentile(gray_nb,20))
    foreground=gray_nb>max(135,local_bg+45)
    if np.count_nonzero(foreground)<40:continue
    level=float(np.percentile(gray_nb[foreground],75))
    high=foreground&(gray_nb>=level)
    shade=np.median(pixels[high],axis=0).astype(int)
    if shade.min()>=145 and shade.max()-shade.min()<=65:
     fill=tuple(map(int,shade))+(255,)
     transition=gray_nb>local_bg+25
     if np.count_nonzero(transition)>40 and np.mean(gray_nb[transition]<level-15)>.55:
      soft_radius=max(.2,min(1.05,h*.025))
    break
   except (ValueError,TypeError,KeyError,cv2.error):continue
 if not font_path.is_file():return None
 im=Image.fromarray(out,'RGBA');draw=ImageDraw.Draw(im);chosen=None
 line_height=candidate.get('line_height',h)
 if not isinstance(line_height,(int,float)) or not h*.65<=line_height<=h*1.45:line_height=h
 adjacent_heights=[n['box'][3]-n['box'][1] for n in candidate.get('style_neighbors',[]) if n.get('relation')=='adjacent_line' and .65*h<=n['box'][3]-n['box'][1]<=h*1.45]
 if adjacent_heights:line_height=max(h*.88,min(line_height,float(np.median(adjacent_heights))*1.12))
 limit=math.ceil(line_height*1.1) if method=='dark_neutral_local' else math.ceil(h*1.35)
 for size in range(min(140,max(12,limit)),9,-1):
  font=ImageFont.truetype(str(font_path),size);bb=draw.textbbox((0,0),replacement,font=font,stroke_width=sw)
  if bb[2]-bb[0]<=bw-4 and bb[3]-bb[1]<=bh-4:chosen=(font,bb);break
 if chosen is None:return None
 font,bb=chosen
 if font.size<max(10,h*.43):return None
 tx=(bw-(bb[2]-bb[0]))/2-bb[0];ty=(bh-(bb[3]-bb[1]))/2-bb[1]
 if method=='dark_neutral_local' and soft_radius>0:
  overlay=Image.new('RGBA',im.size);ImageDraw.Draw(overlay).text((round(tx),round(ty)),replacement,font=font,fill=fill,stroke_width=sw,stroke_fill=stroke)
  im.alpha_composite(overlay.filter(ImageFilter.GaussianBlur(soft_radius)))
 else:
  draw.text((round(tx),round(ty)),replacement,font=font,fill=fill,stroke_width=sw,stroke_fill=stroke)
 result=blurred.copy();result.paste(im,tuple(box[:2]))
 return result,{'method':method,'box':box,'font':font_path.name,'font_size':font.size,'masked_pixels':int(np.count_nonzero(ink)),'fill':list(fill[:3])}


def render_textured_word(source:Image.Image, blurred:Image.Image, candidate:dict, replacement:str, *, other_boxes=()):
 """Redraw isolated light outlined letters on a bounded photographic region."""
 if source.mode!='RGBA' or blurred.mode!='RGBA' or source.size!=blurred.size:return None
 if not _valid_replacement(replacement):return None
 try:x1,y1,x2,y2=map(float,candidate['word_box'])
 except (KeyError,ValueError,TypeError):return None
 W,H=source.size;w=x2-x1;h=y2-y1
 if not (w>=24 and h>=12 and 0<=x1<x2<=W and 0<=y1<y2<=H):return None
 margin=max(4,min(9,math.ceil(h*.25)))
 box=[max(0,math.floor(x1)-margin),max(0,math.floor(y1)-margin),min(W,math.ceil(x2)+margin),min(H,math.ceil(y2)+margin)]
 if any(_intersects(box,other) for other in other_boxes):return None
 a=np.array(source.crop(tuple(box)));rgb=a[:,:,:3];alpha=a[:,:,3]
 if np.mean(alpha>240)<.98:return None
 hi=np.max(rgb,axis=2);lo=np.min(rgb,axis=2)
 white=(lo>=175)&((hi.astype('int16')-lo.astype('int16'))<=60)
 if np.count_nonzero(white)<max(20,int(w*h*.025)) or np.mean(white)>.45:return None
 # Thick black outline requires cleaning the full border before repainting.
 if _outlined_photo_mask(source,candidate['word_box'],other_boxes) is not None:return None
 # A connected foreground at a non-image left boundary may be another word.
 if box[0]>0 and np.mean(white[:,:2])>.12:return None
 near=cv2.dilate(white.astype('uint8'),np.ones((11,11),dtype='uint8'))>0
 dark_outline=(hi<90)&near
 mask=cv2.dilate((white|dark_outline).astype('uint8'),np.ones((3,3),dtype='uint8'))
 if np.mean(mask)>.80:
  # On a dark photographic background black pixels are often the background
  # itself rather than an outline; use the previous light-ink mask only.
  gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY);rim=np.zeros_like(gray,dtype=bool)
  rim[:2,:]=True;rim[-2:,:]=True;rim[:,:2]=True;rim[:,-2:]=True
  if np.median(gray[rim])>=90 or np.percentile(gray[rim],90)>=140:return None
  mask=cv2.dilate(white.astype('uint8'),np.ones((5,5),dtype='uint8'))
  if np.mean(mask)>.80:return None
 try:clean=cv2.inpaint(rgb,mask*255,4,cv2.INPAINT_TELEA)
 except cv2.error:return None
 out=Image.fromarray(np.dstack((clean,alpha)),'RGBA');draw=ImageDraw.Draw(out)
 # Estimate stroke weight only when multiple separate glyph-sized components
 # agree. Otherwise retain the existing outlined style.
 core=np.asarray(source.crop((int(x1),int(y1),math.ceil(x2),math.ceil(y2))).convert('RGB'))
 binary=(np.min(core,axis=2)>235).astype('uint8')
 _,_,stats,_=cv2.connectedComponentsWithStats(binary,8)
 densities=[]
 for _,_,cw,ch,area in stats[1:]:
  if area>=max(8,h*h*.06) and h*.48<=ch<=h*1.35 and cw<=h*1.4:
   densities.append(float(area)/(cw*ch))
 thin=len(densities)>=3 and float(np.median(densities))<.43
 # Compression erodes bright pixels at small sizes: a second threshold can
 # distinguish medium-weight white letters from truly thin lettering.
 medium=False
 if thin:
  soft=(np.min(core,axis=2)>175).astype('uint8')
  _,_,soft_stats,_=cv2.connectedComponentsWithStats(soft,8)
  soft_density=[float(area)/(cw*ch) for _,_,cw,ch,area in soft_stats[1:]
                if area>=max(8,h*h*.06) and h*.48<=ch<=h*1.35 and cw<=h*1.4]
  medium=len(soft_density)>=3 and .46<=float(np.median(soft_density))<.62
  if medium:thin=False
 font_path=FONT_ROOT/('arialbd.ttf' if medium else 'arial.ttf' if thin else 'impact.ttf' if str(candidate.get('text','')).isupper() else 'arialbd.ttf')
 font_path=_match_light_font(source,candidate['word_box'],candidate.get('text',''),font_path,candidate.get('style_neighbors',()))
 if not font_path.is_file():return None
 neighbours=[b for b in other_boxes if len(b)==4 and b[2]<=x1 and abs(b[3]-y2)<=h*.5 and x1-b[2]<=h*2]
 left_inset=2
 if neighbours:left_inset=max(left_inset,math.ceil(max(b[2] for b in neighbours)-box[0]+max(7,h*.18)))
 available_width=out.width-left_inset-2;available_height=out.height-2;stroke=_reconstruction_style(source,box,[math.floor(x1),math.floor(y1),math.ceil(x2),math.ceil(y2)],candidate.get('text',''))[3];chosen=None
 if available_width<=4:return None
 line_height=candidate.get('line_height',h)
 if not isinstance(line_height,(int,float)) or not h*.65<=line_height<=h*1.5:line_height=h
 for size in range(min(140,max(12,math.ceil(line_height*1.15))),9,-1):
  font=ImageFont.truetype(str(font_path),size);bb=draw.textbbox((0,0),replacement,font=font,stroke_width=stroke)
  if bb[2]-bb[0]<=available_width and bb[3]-bb[1]<=available_height:chosen=(font,bb);break
 if chosen is None:return None
 font,bb=chosen
 if font.size<max(10,h*.43):return None
 x=left_inset+(available_width-(bb[2]-bb[0]))/2-bb[0];y=(out.height-(bb[3]-bb[1]))/2-bb[1]
 # Align with a separate neighbouring word on the same baseline when known.
 if neighbours:
  bottom=max(neighbours,key=lambda b:b[2])[3]-box[1]
  y=max(-bb[1],min(out.height-bb[3],bottom-bb[3]))
 draw.text((round(x),round(y)),replacement,font=font,fill=(255,255,255,255),stroke_width=stroke,stroke_fill=(0,0,0,255))
 result=blurred.copy();result.paste(out,tuple(box[:2]))
 return result,{'method':'textured_light_local','box':box,'font':font_path.name,'font_size':font.size,'masked_pixels':int(np.count_nonzero(mask))}


def render_transparent_outline_word(source:Image.Image, blurred:Image.Image, candidate:dict, replacement:str, *, other_boxes=()):
 """Replace isolated dark lettering outlined in white on transparency."""
 if source.mode!='RGBA' or blurred.mode!='RGBA' or source.size!=blurred.size:return None
 if not _valid_replacement(replacement):return None
 try:x1,y1,x2,y2=map(float,candidate['word_box'])
 except (KeyError,ValueError,TypeError):return None
 W,H=source.size;w=x2-x1;h=y2-y1
 if not (w>=24 and h>=12 and 0<=x1<x2<=W and 0<=y1<y2<=H):return None
 margin=max(2,min(5,math.ceil(h*.12))); horizontal_margin=max(4,min(9,math.ceil(h*.2)))
 box=[max(0,math.floor(x1)-horizontal_margin),max(0,math.floor(y1)-margin),min(W,math.ceil(x2)+horizontal_margin),min(H,math.ceil(y2)+margin)]
 # Keep nearby OCR lines outside the edit, allowing at most a tiny overlap
 # from imprecise OCR bounding boxes. Small fragments inside the word are
 # normally duplicate glyph reads and do not define a separate text line.
 for other in other_boxes:
  try:ox1,oy1,ox2,oy2=map(float,other)
  except (TypeError,ValueError):return None
  if ox2<=box[0] or ox1>=box[2]:continue
  if (ox2-ox1)<=w*.1 and (oy2-oy1)<=h*.3 and ox1>=x1 and ox2<=x2:continue
  if oy2<=y1 and oy2>box[1]:box[1]=math.ceil(oy2)
  elif oy1>=y2-max(2,h*.06) and oy1<box[3]:box[3]=math.floor(oy1)
  elif _intersects(box,other):return None
 if box[1]>y1 or box[3]<y2-max(2,h*.06) or box[2]-box[0]<w:return None
 a=np.array(source.crop(tuple(box)));rgb=a[:,:,:3];alpha=a[:,:,3]
 if np.mean(alpha<20)<.1:return None
 dark=(np.max(rgb,axis=2)<90)&(alpha>180);light=(np.min(rgb,axis=2)>175)&(alpha>180)
 if min(np.count_nonzero(dark),np.count_nonzero(light))<max(20,int(w*h*.025)):return None
 # Foreground crossing either side may belong to a neighbouring word.
 if np.mean(alpha[:,:2]>80)>.12 or np.mean(alpha[:,-2:]>80)>.12:return None
 out=Image.new('RGBA',(box[2]-box[0],box[3]-box[1]),(0,0,0,0));draw=ImageDraw.Draw(out)
 inside=cv2.distanceTransform((alpha>80).astype('uint8'),cv2.DIST_L2,5)
 opaque=alpha>180
 if not np.any(opaque):return None
 inner=opaque&(inside>=float(np.percentile(inside[opaque],65)))
 light_fill=np.count_nonzero(light&inner)>np.count_nonzero(dark&inner)
 font_path=(_match_light_font(source,candidate['word_box'],candidate.get('text',''),FONT_ROOT/'arialbd.ttf',candidate.get('style_neighbors',())) if light_fill else FONT_ROOT/'ariblk.ttf')
 fill=(255,255,255,255) if light_fill else (0,0,0,255)
 outline=(0,0,0,255) if light_fill else (255,255,255,255)
 if not font_path.is_file():return None
 stroke=max(1,min(4,round(h*.065)));chosen=None
 line_height=candidate.get('line_height',h)
 if not isinstance(line_height,(int,float)) or not h*.65<=line_height<=h*1.5:line_height=h
 for size in range(min(140,max(12,math.ceil(max(h,line_height)*1.25))),9,-1):
  font=ImageFont.truetype(str(font_path),size);bb=draw.textbbox((0,0),replacement,font=font,stroke_width=stroke)
  if bb[2]-bb[0]<=out.width-4 and bb[3]-bb[1]<=out.height-2:chosen=(font,bb);break
 if chosen is None:return None
 font,bb=chosen
 if font.size<max(10,h*.43):return None
 tx=(out.width-(bb[2]-bb[0]))/2-bb[0];ty=(out.height-(bb[3]-bb[1]))/2-bb[1]
 draw.text((round(tx),round(ty)),replacement,font=font,fill=fill,stroke_width=stroke,stroke_fill=outline)
 result=blurred.copy();result.paste(out,tuple(box[:2]))
 return result,{'method':'transparent_dark_outline_local','box':box,'font':font_path.name,'font_size':font.size,'fill':list(fill[:3])}


def _edge_word_independently_confirmed(source:Image.Image, box, word_box, token:str):
 """Require two local OCR reads to agree on exactly one target word."""
 from PIL import ImageOps
 from image_censor import tesseract_ocr
 try:
  gray=np.asarray(source.crop(tuple(box)).convert('L'))
  expected=token.casefold().replace('ё','е').replace('й','и')
  if not expected:return False
  for threshold in (215,235):
   prepared=Image.fromarray((gray<threshold).astype('uint8')*255)
   prepared=prepared.resize((prepared.width*2,prepared.height*2),Image.Resampling.NEAREST)
   prepared=ImageOps.expand(prepared,border=36,fill='white')
   result=tesseract_ocr(prepared,psm='7',glyphs_if_profanity=True)
   words=[]
   for word in result:
    for value in re.findall(r'[А-Яа-яЁёA-Za-z0-9]+',str(word.get('text',''))):words.append((value,word))
   if len(words)!=1 or words[0][0].casefold().replace('ё','е').replace('й','и')!=expected:return False
   item=words[0][1];rx=box[0]+(float(item['x'])-36)/2;ry=box[1]+(float(item['y'])-36)/2
   rw=float(item['width'])/2;rh=float(item['height'])/2
   x1,y1,x2,y2=map(float,word_box);w=x2-x1;h=y2-y1
   if not (.75*w<=rw<=1.25*w and .65*h<=rh<=1.3*h):return False
   if abs((rx+rw/2)-(x1+x2)/2)>max(6,w*.12) or abs((ry+rh/2)-(y1+y2)/2)>max(6,h*.16):return False
  return True
 except (OSError,ValueError,TypeError,KeyError,cv2.error,RuntimeError,subprocess.SubprocessError):return False


def render_edge_inpaint_word(source:Image.Image, blurred:Image.Image, candidate:dict, replacement:str, *, other_boxes=()):
 """Locally restore an isolated, bright edge word using cached LaMa weights."""
 if source.mode!='RGBA' or blurred.mode!='RGBA' or source.size!=blurred.size:return None
 if not _valid_replacement(replacement):return None
 tokens=re.findall(r'[А-Яа-яЁё]+',str(candidate.get('text','')))
 if len(tokens)!=1:return None
 spans=profanity_spans(tokens[0])
 if len(spans)!=1 or spans[0][0]!=0 or spans[0][1]!=len(tokens[0]):return None
 try:x1,y1,x2,y2=map(float,candidate['word_box'])
 except (KeyError,ValueError,TypeError):return None
 W,H=source.size;w=x2-x1;h=y2-y1
 if not (w>=24 and h>=12 and max(W,H)<=1200 and 0<=x1<x2<=W and 0<=y1<y2<=H):return None
 if min(y1,H-y2)>max(8,h*.2):return None
 margin=max(4,min(12,math.ceil(h*.19)))
 box=[max(0,math.floor(x1)-margin),max(0,math.floor(y1)-margin),min(W,math.ceil(x2)+margin),min(H,math.ceil(y2)+margin)]
 if (box[2]-box[0])*(box[3]-box[1])>W*H*.15 or any(_intersects(box,other) for other in other_boxes):return None
 if w/(h*len(tokens[0]))>.8 or not _edge_word_independently_confirmed(source,box,candidate['word_box'],tokens[0]):return None
 region=np.asarray(source.crop(tuple(box)));rgb=region[:,:,:3];alpha=region[:,:,3]
 if not np.all(alpha==255):return None
 gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
 if np.mean(gray>200)<.08 or np.mean(gray<100)<.01:return None
 # Keep coloured picture pixels untouched by reconstruction. A coloured
 # component in the margin may be a neighbour and makes the edit ambiguous.
 hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
 saturated=(hsv[:,:,1]>100)&(hsv[:,:,2]>110)
 inside=np.zeros_like(saturated,dtype=bool)
 inside[max(0,math.floor(y1)-box[1]):min(gray.shape[0],math.ceil(y2)-box[1]),max(0,math.floor(x1)-box[0]):min(gray.shape[1],math.ceil(x2)-box[0])]=True
 margin_colour=(saturated&~inside).astype('uint8')
 _,_,components,_=cv2.connectedComponentsWithStats(margin_colour,8)
 for cx,cy,cw,ch,area in components[1:]:
  if area<4:continue
  touches_edge=(cx==0 or cy==0 or cx+cw>=gray.shape[1] or cy+ch>=gray.shape[0])
  if not touches_edge or area<=max(25,int(gray.size*.003)):return None
 protected_colour=cv2.dilate(saturated.astype('uint8'),np.ones((3,3),dtype='uint8'))>0
 region_mask=(~protected_colour).astype('uint8')*255
 padding=max(120,math.ceil(h*2.7));cropbox=[max(0,box[0]-padding),max(0,box[1]-padding),min(W,box[2]+padding),min(H,box[3]+padding)]
 crop=source.crop(tuple(cropbox)).convert('RGB');mask=Image.new('L',crop.size,0)
 mask.paste(Image.fromarray(region_mask),(box[0]-cropbox[0],box[1]-cropbox[1]))
 helper=Path(__file__).resolve().parent/'inpaint_local.py'
 if not _EDGE_INPAINT_SLOT.acquire(timeout=60):return None
 try:
  with tempfile.TemporaryDirectory(prefix='bot-inpaint-',dir=helper.parent) as temp:
   folder=Path(temp);inp=folder/'input.png';bitmap=folder/'mask.png';output=folder/'output.png'
   crop.save(inp);mask.save(bitmap)
   subprocess.run([sys.executable,str(helper),str(inp),str(bitmap),str(output)],check=True,timeout=60,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
   with Image.open(output) as generated:clean=generated.convert('RGB')
 except (OSError,ValueError,subprocess.SubprocessError):return None
 finally:_EDGE_INPAINT_SLOT.release()
 if clean.size!=crop.size:return None
 generated=clean.crop((box[0]-cropbox[0],box[1]-cropbox[1],box[2]-cropbox[0],box[3]-cropbox[1])).convert('RGBA')
 region=source.crop(tuple(box));region.paste(generated,(0,0),Image.fromarray(region_mask))
 draw=ImageDraw.Draw(region);font_path=FONT_ROOT/'impact.ttf';chosen=None
 if not font_path.is_file():return None
 stroke=max(1,min(3,round(h*.07)))
 target_left=math.floor(x1)-box[0];target_top=math.floor(y1)-box[1]
 target_width=math.ceil(x2)-math.floor(x1);target_height=math.ceil(y2)-math.floor(y1)
 for size in range(min(140,max(12,math.ceil(h*1.1))),9,-1):
  font=ImageFont.truetype(str(font_path),size);bb=draw.textbbox((0,0),replacement,font=font,stroke_width=stroke)
  if bb[2]-bb[0]<=target_width-4 and bb[3]-bb[1]<=target_height-2:chosen=(font,bb);break
 if chosen is None:return None
 font,bb=chosen
 if font.size<max(10,h*.43):return None
 tx=target_left+(target_width-(bb[2]-bb[0]))/2-bb[0];ty=target_top+(target_height-(bb[3]-bb[1]))/2-bb[1]
 draw.text((round(tx),round(ty)),replacement,font=font,fill=(255,255,255,255),stroke_width=stroke,stroke_fill=(0,0,0,255))
 result=blurred.copy();result.paste(region,tuple(box[:2]))
 return result,{'method':'inpaint_light_local','box':box,'font':font_path.name,'font_size':font.size}


def _baseline_repair_mask(shape, box, candidate, other_boxes=()):
 """Restore pixels from this word's original blur footprint only."""
 mask=np.zeros(shape,dtype=bool)
 blurred=candidate.get('blur_box')
 if isinstance(blurred,(list,tuple)) and len(blurred)==4:
  x1,y1,x2,y2=max(0,math.floor(blurred[0])-box[0]),max(0,math.floor(blurred[1])-box[1]),min(shape[1],math.ceil(blurred[2])-box[0]),min(shape[0],math.ceil(blurred[3])-box[1])
  if x1<x2 and y1<y2:mask[y1:y2,x1:x2]=True
 for b in other_boxes:
  if not _intersects(box,b):continue
  x1,y1,x2,y2=max(0,math.floor(b[0])-box[0]),max(0,math.floor(b[1])-box[1]),min(shape[1],math.ceil(b[2])-box[0]),min(shape[0],math.ceil(b[3])-box[1])
  if x1<x2 and y1<y2:mask[y1:y2,x1:x2]=False
 return mask


def _restore_blur_footprint(source, blurred, candidate, other_boxes):
 """Restore the complete fallback footprint before the verified glyph edit."""
 result=blurred.copy()
 bounds=candidate.get('blur_box')
 if isinstance(bounds,(list,tuple)) and len(bounds)==4:
  l,t,r,b=bounds
  box=[max(0,math.floor(l)),max(0,math.floor(t)),min(source.width,math.ceil(r)),min(source.height,math.ceil(b))]
  if box[0]<box[2] and box[1]<box[3]:
   mask=_baseline_repair_mask((box[3]-box[1],box[2]-box[0]),box,candidate,other_boxes)
   result.paste(source.crop(tuple(box)),tuple(box[:2]),Image.fromarray(mask.astype('uint8')*255))
 return result


def render_transparent_components_word(source, blurred, candidate, replacement, *, other_boxes=()):
 """Remove isolated text components without erasing crossing artwork or lines."""
 if source.mode!='RGBA' or blurred.mode!='RGBA' or source.size!=blurred.size:return None
 if not _valid_replacement(replacement):return None
 if not profanity_spans(str(candidate.get('text',''))):return None
 try:
  W,H=source.size
  x1,y1,x2,y2=map(float,candidate['word_box'])
  x1,y1,x2,y2=max(0,math.floor(x1)),max(0,math.floor(y1)),min(W,math.ceil(x2)),min(H,math.ceil(y2))
  w,h=x2-x1,y2-y1
  if w<10 or h<7:return None
  pixels=np.asarray(source);alpha=pixels[:,:,3]
  if np.mean(alpha[y1:y2,x1:x2]<35)<.18:return None
  _,labels,stats,centers=cv2.connectedComponentsWithStats((alpha>35).astype('uint8'),8)
  inside=labels[y1:y2,x1:x2];counts=np.bincount(inside.ravel(),minlength=len(stats))
  selected=[]
  for i in np.flatnonzero(counts[1:])+1:
   _,_,cw,ch,area=stats[i]
   cx,cy=centers[i]
   if counts[i]>=max(5,int(area*.65)) and x1<=cx<x2 and y1<=cy<y2 and cw<=w*1.25 and ch<=h*1.25:selected.append(i)
  if not selected:return None
  target=np.isin(labels,selected)
  if np.count_nonzero(target)<max(20,int(w*h*.035)):return None
  # Only the selected components and their antialiased edge can be erased.
  border=cv2.dilate(target.astype('uint8'),np.ones((3,3),dtype='uint8')).astype(bool)
  removal=target|(border&(labels==0))
  yy,xx=np.nonzero(removal)
  box=[max(0,min(x1,int(xx.min()))-3),max(0,min(y1,int(yy.min()))-3),
       min(W,max(x2,int(xx.max())+1)+3),min(H,max(y2,int(yy.max())+1)+3)]
  a=np.array(source.crop(tuple(box)))
  erase=removal[box[1]:box[3],box[0]:box[2]].copy()
  protected=np.zeros_like(erase)
  for other in other_boxes:
   if not _intersects(box,other):continue
   l,t,r,d=max(0,math.floor(other[0])-box[0]),max(0,math.floor(other[1])-box[1]),min(erase.shape[1],math.ceil(other[2])-box[0]),min(erase.shape[0],math.ceil(other[3])-box[1])
   if l>=r or t>=d:continue
   protected[t:d,l:r]=True
  # OCR boxes may overlap through empty pixels between rows; only actual
  # selected foreground in a protected region can make the edit unsafe.
  if np.count_nonzero(erase&protected&(a[:,:,3]>35))>max(5,np.count_nonzero(erase)*.025):return None
  erase&=~protected
  a[erase]=0
  rgb=pixels[:,:,:3][target].astype(np.int16)
  hsv=np.asarray(source.convert('HSV'))[target]
  coloured=(hsv[:,1]>115)&(hsv[:,2]>75)
  white=(rgb.min(axis=1)>180)&((rgb.max(axis=1)-rgb.min(axis=1))<65)
  dark=rgb.max(axis=1)<90
  if np.mean(coloured)>.12:
   fill=np.median(rgb[coloured],axis=0).astype(int);stroke=(0,0,0,255)
   font=FONT_ROOT/'comic.ttf' if np.mean(dark)>.08 else FONT_ROOT/'arial.ttf'
   width=max(1,min(5,round(h*.045))) if np.mean(dark)>.08 else 0
  elif np.mean(dark)>.15 and np.mean(white)>.12:
   dist=cv2.distanceTransform(target.astype('uint8'),cv2.DIST_L2,5)[target]
   interior=dist>=float(np.percentile(dist,65))
   fill=np.array([0,0,0]) if np.mean(dark[interior])>=np.mean(white[interior]) else np.array([255,255,255])
   stroke=(255,255,255,255) if fill[0]==0 else (0,0,0,255)
   font=FONT_ROOT/'ariblk.ttf' if fill[0]==0 else _match_light_font(source,candidate['word_box'],candidate['text'],FONT_ROOT/'arialbd.ttf',candidate.get('style_neighbors',()))
   width=max(1,min(5,round(h*.055)))
  else:
   fill=np.median(rgb,axis=0).astype(int);stroke=(0,0,0,255);font=FONT_ROOT/'arialbd.ttf';width=0
  canvas=Image.fromarray(a,'RGBA')
  # Drawing is confined to the original word space. An independently
  # selected neighbouring component is never removed or overpainted.
  retain=a[:,:,3]>35
  for size in range(min(160,max(12,math.ceil(h*1.25))),7,-1):
   face=ImageFont.truetype(str(font),size)
   layer=Image.new('RGBA',canvas.size);draw=ImageDraw.Draw(layer)
   bb=draw.textbbox((0,0),replacement,font=face,stroke_width=width)
   tw,th=bb[2]-bb[0],bb[3]-bb[1]
   if tw>canvas.width-4 or th>min(h*1.05,canvas.height-2):continue
   tx=(canvas.width-tw)/2-bb[0];ty=(canvas.height-th)/2-bb[1]
   draw.text((round(tx),round(ty)),replacement,font=face,fill=tuple(map(int,fill))+(255,),stroke_width=width,stroke_fill=stroke)
   new_pixels=np.asarray(layer.getchannel('A'))>35
   if np.any(retain&new_pixels) or np.any(protected&new_pixels):continue
   canvas.alpha_composite(layer)
   result=_restore_blur_footprint(source,blurred,candidate,other_boxes)
   result.paste(canvas,tuple(box[:2]),Image.fromarray((erase|new_pixels|_baseline_repair_mask(erase.shape,box,candidate,other_boxes)).astype('uint8')*255))
   # Verify only the newly occupied glyph region; neighboring artwork may
   # legitimately be in the surrounding crop.
   ly,lx=np.nonzero(new_pixels)
   verification=[box[0]+int(lx.min()),box[1]+int(ly.min()),box[0]+int(lx.max())+1,box[1]+int(ly.max())+1]
   return result,{'method':'transparent_component_local','box':box,'verify_box':verification,'font':font.name,'font_size':size,'fill':list(map(int,fill)),'stroke_width':width}
  return None
 except (OSError,ValueError,TypeError,KeyError,cv2.error):return None


def _reconstruct_region(source, box, padding, local_mask=None):
 """Erase the complete word rectangle, using local reconstruction on photos."""
 W,H=source.size
 left,top,right,bottom=box
 area=source.crop(tuple(box))
 rgba=np.asarray(area)
 if local_mask is None and np.mean(rgba[:,:,3]<=20)>.08:
  # A transparent crop can contain nearby artwork. Use the independent
  # component renderer instead of erasing a rectangular portion of it.
  return None
 cropbox=(max(0,left-padding),max(0,top-padding),
          min(W,right+padding),min(H,bottom+padding))
 crop=source.crop(cropbox)
 local=(left-cropbox[0],top-cropbox[1],right-cropbox[0],bottom-cropbox[1])
 bitmap=Image.new('L',crop.size,0)
 if local_mask is None:ImageDraw.Draw(bitmap).rectangle((local[0],local[1],local[2]-1,local[3]-1),fill=255)
 else:bitmap.paste(Image.fromarray(local_mask.astype('uint8')*255),(local[0],local[1]))
 pixels=np.asarray(crop)
 mask=np.asarray(bitmap)
 generated=None
 if max(crop.size)<=1200 and np.mean(pixels[:,:,3]>240)>.98:
  helper=Path(__file__).resolve().parent/'inpaint_local.py'
  if _EDGE_INPAINT_SLOT.acquire(timeout=60):
   try:
    with tempfile.TemporaryDirectory(prefix='bot-inpaint-',dir=helper.parent) as temp:
     folder=Path(temp);inp=folder/'input.png';mp=folder/'mask.png';output=folder/'output.png'
     crop.convert('RGB').save(inp);bitmap.save(mp)
     subprocess.run([sys.executable,str(helper),str(inp),str(mp),str(output)],
                    check=True,timeout=60,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
     with Image.open(output) as image:generated=image.convert('RGB')
   except (OSError,ValueError,subprocess.SubprocessError):pass
   finally:_EDGE_INPAINT_SLOT.release()
 if generated is None or generated.size!=crop.size:
  try:generated=Image.fromarray(cv2.inpaint(pixels[:,:,:3].copy(),mask.copy(),5,cv2.INPAINT_TELEA))
  except cv2.error:return None
 try:
  alpha=cv2.inpaint(pixels[:,:,3].copy(),mask.copy(),5,cv2.INPAINT_TELEA)
 except cv2.error:return None
 generated.putalpha(Image.fromarray(alpha))
 region=generated.crop(local)
 if local_mask is not None:
  result=source.crop(tuple(box));result.paste(region,(0,0),Image.fromarray(local_mask.astype('uint8')*255));return result
 return region


def _reconstruction_style(source, box, word_box, target):
 """Estimate ink from contrast against the area surrounding the OCR word."""
 region=np.asarray(source.crop(tuple(box)))
 rgb=region[:,:,:3].astype(np.int16);alpha=region[:,:,3]
 x1,y1,x2,y2=word_box
 core=np.asarray(source.crop((x1,y1,x2,y2)))
 core_rgb=core[:,:,:3].astype(np.int16);visible=core[:,:,3]>100
 rim=np.ones(alpha.shape,dtype=bool)
 rim[y1-box[1]:y2-box[1],x1-box[0]:x2-box[0]]=False
 border=rgb[rim&(alpha>100)]
 if len(border)<8:border=rgb[alpha>100]
 background=np.median(border,axis=0) if len(border) else np.array([120,120,120])
 bright=(core_rgb.min(axis=2)>175)&((core_rgb.max(axis=2)-core_rgb.min(axis=2))<65)&visible
 dark=(core_rgb.max(axis=2)<90)&visible
 rim_bright=float(np.mean((border.min(axis=1)>175)&((border.max(axis=1)-border.min(axis=1))<65))) if len(border) else 0
 rim_dark=float(np.mean(border.max(axis=1)<90)) if len(border) else 0
 bright_score=float(np.mean(bright))-rim_bright
 dark_score=float(np.mean(dark))-rim_dark
 if bright_score>.04 and (bright_score>=dark_score or (bright_score>.065 and rim_bright<.12)):
  ink=bright
 elif dark_score>.04:
  ink=dark
 else:
  distance=np.linalg.norm(core_rgb-background,axis=2)
  ink=(distance>=max(45,float(np.percentile(distance[visible],75)) if visible.any() else 45))&visible
 fill=np.median(core_rgb[ink],axis=0).astype(int) if np.count_nonzero(ink)>=10 else np.array([255]*3 if np.mean(background)<145 else [0]*3)
 if np.linalg.norm(fill-background)<65:fill=np.array([255]*3 if np.mean(background)<145 else [0]*3)
 h=y2-y1
 # High-confidence thin strokes remain thin; the default is a broad readable sans.
 binary=ink.astype('uint8');_,_,stats,_=cv2.connectedComponentsWithStats(binary,8)
 density=[float(a)/(w*hh) for _,_,w,hh,a in stats[1:] if a>=max(8,h*h*.05) and h*.4<=hh<=h*1.3 and w<=h*1.4]
 thin=len(density)>=3 and float(np.median(density))<.43
 font=FONT_ROOT/('arial.ttf' if thin else 'arialbd.ttf')
 stroke=(0,0,0,255) if np.mean(fill)>145 else (255,255,255,255)
 edge=cv2.dilate(ink.astype('uint8'),np.ones((5,5),dtype='uint8')).astype(bool)&~ink&visible
 outline=(core_rgb.max(axis=2)<90) if np.mean(fill)>145 else (core_rgb.min(axis=2)>175)
 rim_outline=rim_dark if np.mean(fill)>145 else rim_bright
 outlined=bool(np.count_nonzero(edge)>10 and np.mean(outline[edge])>=max(.12,rim_outline+.06))
 width=max(1,min(3,round(h*.04))) if outlined else 0
 return font,tuple(map(int,fill))+(255,),stroke,width,tuple(map(int,background))


def _outlined_photo_mask(source, word_box, other_boxes=()):
 """Find thick dark stroke components enclosing light glyphs in a photo."""
 W,H=source.size
 x1,y1,x2,y2=map(float,word_box);w,h=x2-x1,y2-y1
 if w<20 or h<15:return None
 margin=max(5,min(35,math.ceil(h*.25)))
 box=[max(0,math.floor(x1)-margin),max(0,math.floor(y1)-margin),min(W,math.ceil(x2)+margin),min(H,math.ceil(y2)+margin)]
 a=np.asarray(source.crop(tuple(box)));rgb=a[:,:,:3]
 if np.mean(a[:,:,3]>240)<.98:return None
 dark=rgb.max(axis=2)<80
 white=(rgb.min(axis=2)>175)&((rgb.max(axis=2).astype(int)-rgb.min(axis=2))<65)
 core=np.zeros_like(dark)
 core[max(0,math.floor(y1)-box[1]):min(core.shape[0],math.ceil(y2)-box[1]),max(0,math.floor(x1)-box[0]):min(core.shape[1],math.ceil(x2)-box[0])]=True
 contours,_=cv2.findContours(dark.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
 selected=np.zeros_like(dark)
 stroke_sizes=[]
 for contour in contours:
  filled=np.zeros_like(dark,dtype='uint8');cv2.drawContours(filled,[contour],-1,1,-1)
  mask=filled.astype(bool);area=np.count_nonzero(mask)
  if area<50 or np.count_nonzero(mask&core)<area*.65:continue
  if np.count_nonzero(mask&white)<max(20,area*.07) or np.count_nonzero(mask&dark)<area*.3:continue
  yy,xx=np.nonzero(mask);bounds=[box[0]+int(xx.min()),box[1]+int(yy.min()),box[0]+int(xx.max())+1,box[1]+int(yy.max())+1]
  if any(_intersects(bounds,b) for b in other_boxes):continue
  # A contour truncated by a non-image boundary is ambiguous.
  if (xx.min()==0 and box[0]>0) or (xx.max()==mask.shape[1]-1 and box[2]<W) or (yy.min()==0 and box[1]>0) or (yy.max()==mask.shape[0]-1 and box[3]<H):continue
  selected|=mask
  dist=cv2.distanceTransform((mask&dark).astype('uint8'),cv2.DIST_L2,5)
  stroke_sizes.append(float(np.percentile(dist[mask&dark],85))*2)
 if not stroke_sizes or np.count_nonzero(selected&white)<max(20,np.count_nonzero(white&core)*.88):
  # Thick connected borders can merge into dark photographic areas.
  # Bound the repair by the distance from the actual light glyph pixels.
  ink=white&core
  if ink.sum()<max(20,w*h*.035):return None
  radius=max(4,min(35,round(h*.28)))
  near=cv2.dilate(ink.astype('uint8'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(radius*2+1,radius*2+1))).astype(bool)
  surrounding=near&~ink
  # In a genuinely outlined word black concentrates within the OCR box.
  # A dark photo background has equal or higher dark density around it.
  if np.mean(dark[surrounding])<.36:return None
  if np.mean(dark[core])-np.mean(dark[~core])<.08:return None
  dist=cv2.distanceTransform(dark.astype('uint8'),cv2.DIST_L2,5)
  strength=float(np.percentile(dist[dark&surrounding],80))*2
  if strength<max(3,h*.06):return None
  selected=ink|(near&dark);stroke_sizes=[strength]
 selected=cv2.dilate(selected.astype('uint8'),np.ones((5,5),dtype='uint8')).astype(bool)
 for b in other_boxes:
  if not _intersects(box,b):continue
  left,top,right,bottom=max(0,math.floor(b[0])-box[0]),max(0,math.floor(b[1])-box[1]),min(selected.shape[1],math.ceil(b[2])-box[0]),min(selected.shape[0],math.ceil(b[3])-box[1])
  if np.count_nonzero(white[top:bottom,left:right]&core[top:bottom,left:right])>2:return None
  selected[top:bottom,left:right]=False
 if np.count_nonzero(selected&white&core)<max(20,np.count_nonzero(white&core)*.88):return None
 return box,selected,max(stroke_sizes)


def render_outlined_photo_word(source,blurred,candidate,replacement,*,other_boxes=()):
 """Remove the entire thick black border and match its style, not just white fill."""
 if source.mode!='RGBA' or blurred.mode!='RGBA' or source.size!=blurred.size:return None
 if not _valid_replacement(replacement):return None
 if not profanity_spans(str(candidate.get('text',''))):return None
 try:
  geometry=_outlined_photo_mask(source,candidate['word_box'],other_boxes)
  if geometry is None:return None
  box,mask,thickness=geometry
  x1,y1,x2,y2=map(float,candidate['word_box']);h=y2-y1
  region=_reconstruct_region(source,box,max(60,math.ceil(h*2)),local_mask=mask)
  if region is None:return None
  # The reconstruction can retain small isolated pieces of the old dark
  # outline. Remove only dark islands associated with the original mask.
  cleaned=np.array(region);dark=cleaned[:,:,:3].max(axis=2)<80
  _,labels,stats,_=cv2.connectedComponentsWithStats(dark.astype('uint8'),8)
  near_mask=cv2.dilate(mask.astype('uint8'),np.ones((7,7),dtype='uint8')).astype(bool)
  residues=np.zeros_like(mask)
  for i,(cx,cy,cw,ch,area) in enumerate(stats[1:],1):
   if area<4 or area>h*h*.28 or cx==0 or cy==0 or cx+cw>=mask.shape[1] or cy+ch>=mask.shape[0]:continue
   component=labels==i
   if np.count_nonzero(component&near_mask)>=area*.65:residues|=component
  if residues.any():
   residues=cv2.dilate(residues.astype('uint8'),np.ones((5,5),dtype='uint8')).astype(bool)
   cleaned[:,:,:3]=cv2.inpaint(cleaned[:,:,:3].copy(),residues.astype('uint8')*255,4,cv2.INPAINT_TELEA)
   region=Image.fromarray(cleaned,'RGBA');mask|=residues
  font=_match_light_font(source,candidate['word_box'],candidate['text'],FONT_ROOT/'arialbd.ttf',candidate.get('style_neighbors',()))
  draw=ImageDraw.Draw(region);sw=max(2,min(16,round(thickness)))
  yy,xx=np.nonzero(mask)
  bounds=(int(xx.min()),int(yy.min()),int(xx.max())+1,int(yy.max())+1)
  for size in range(min(160,max(12,math.ceil(h*1.25))),9,-1):
   face=ImageFont.truetype(str(font),size)
   stroke=max(2,min(sw,round(size*.17)))
   bb=draw.textbbox((0,0),replacement,font=face,stroke_width=stroke)
   if bb[2]-bb[0]>bounds[2]-bounds[0] or bb[3]-bb[1]>bounds[3]-bounds[1]:continue
   tx=(bounds[0]+bounds[2]-(bb[2]-bb[0]))/2-bb[0]
   ty=(bounds[1]+bounds[3]-(bb[3]-bb[1]))/2-bb[1]
   overlay=Image.new('RGBA',region.size);ImageDraw.Draw(overlay).text((round(tx),round(ty)),replacement,font=face,fill=(255,255,255,255),stroke_width=stroke,stroke_fill=(0,0,0,255))
   ink=np.asarray(overlay.getchannel('A'))>0
   region.alpha_composite(overlay)
   result=_restore_blur_footprint(source,blurred,candidate,other_boxes)
   result.paste(region,tuple(box[:2]),Image.fromarray((mask|ink|_baseline_repair_mask(mask.shape,box,candidate,other_boxes)).astype('uint8')*255))
   ly,lx=np.nonzero(ink);verification=[box[0]+int(lx.min()),box[1]+int(ly.min()),box[0]+int(lx.max())+1,box[1]+int(ly.max())+1]
   return result,{'method':'outlined_photo_local','box':box,'verify_box':verification,'font':font.name,'font_size':size,'stroke_width':stroke}
  return None
 except (OSError,ValueError,TypeError,KeyError,cv2.error):return None


def render_reconstructed_word(source, blurred, candidate, replacement, *, other_boxes=(), panel=False):
 """Fallback for varied photographic, transparent and outlined typography.

 Remove every old glyph inside the trusted word rectangle before redrawing.
 A final opaque caption is available when reconstruction cannot be verified.
 """
 if source.mode!='RGBA' or blurred.mode!='RGBA' or source.size!=blurred.size:return None
 if not _valid_replacement(replacement):return None
 if not profanity_spans(str(candidate.get('text',''))):return None
 try:
  x1,y1,x2,y2=map(float,candidate['word_box'])
  W,H=source.size
  x1,y1,x2,y2=max(0,math.floor(x1)),max(0,math.floor(y1)),min(W,math.ceil(x2)),min(H,math.ceil(y2))
  w,h=x2-x1,y2-y1
  if w<10 or h<7 or w*h>W*H*.45:return None
  pixels=np.asarray(source.crop((x1,y1,x2,y2)))
  if np.max(np.std(pixels.astype(float),axis=(0,1)))<10:return None
  core=[x1,y1,x2,y2];margin=max(2,min(14,math.ceil(h*.15)))
  required=list(core)
  b=candidate.get('blur_box')
  if isinstance(b,(list,tuple)) and len(b)==4:
   required=[max(0,min(x1,int(b[0]))),max(0,min(y1,int(b[1]))),min(W,max(x2,int(b[2]))),min(H,max(y2,int(b[3])))]
  box=[max(0,required[0]-margin),max(0,required[1]-margin),min(W,required[2]+margin),min(H,required[3]+margin)]
  for neighbour in other_boxes:
   if not _intersects(box,neighbour):continue
   if _intersects(required,neighbour):return None
   if neighbour[2]<=required[0]:box[0]=max(box[0],math.ceil(neighbour[2]))
   elif neighbour[0]>=required[2]:box[2]=min(box[2],math.floor(neighbour[0]))
   elif neighbour[3]<=required[1]:box[1]=max(box[1],math.ceil(neighbour[3]))
   elif neighbour[1]>=required[3]:box[3]=min(box[3],math.floor(neighbour[1]))
   else:return None
  font,fill,stroke,sw,background=_reconstruction_style(source,box,core,candidate.get('text',''))
  if panel:
   if np.mean(np.asarray(source.crop(tuple(box)))[:,:,3]<35)>.08:return None
   # The final fallback is a readable, matching-colour caption; by fully
   # covering the original word it cannot leave any of its glyphs visible.
   if abs(sum(fill[:3])/3-sum(background)/3)<85:background=(20,20,20) if sum(fill[:3])>380 else (245,245,245)
   region=Image.new('RGBA',(box[2]-box[0],box[3]-box[1]),background+(255,))
  else:
   region=_reconstruct_region(source,box,max(48,math.ceil(h*2.5)))
   if region is None:return None
  draw=ImageDraw.Draw(region);chosen=None
  for size in range(min(180,max(10,math.ceil(h*1.35))),6,-1):
   face=ImageFont.truetype(str(font),size)
   bb=draw.textbbox((0,0),replacement,font=face,stroke_width=sw)
   if bb[2]-bb[0]<=region.width-4 and bb[3]-bb[1]<=min(region.height-2,math.ceil(h*1.04)):
    chosen=(face,bb);break
  if chosen is None:return None
  face,bb=chosen
  if face.size<max(7,h*.4):return None
  tx=(region.width-(bb[2]-bb[0]))/2-bb[0]
  ty=(region.height-(bb[3]-bb[1]))/2-bb[1]
  draw.text((round(tx),round(ty)),replacement,font=face,fill=fill,stroke_width=sw,stroke_fill=stroke)
  result=blurred.copy();result.paste(region,tuple(box[:2]))
  evidence={'method':'reconstructed_caption_local' if panel else 'reconstructed_word_local',
            'box':box,'font':font.name,'font_size':face.size,'fill':list(fill[:3]),'stroke_width':sw}
  if panel:
   evidence['caption_proof']={'background':list(background),'stroke':list(stroke[:3]),'xy':[round(tx),round(ty)]}
  return result,evidence
 except (OSError,ValueError,TypeError,KeyError,cv2.error):return None


def render_readable_caption(source, blurred, candidate, replacement, *, other_boxes=()):
 return render_reconstructed_word(source,blurred,candidate,replacement,other_boxes=other_boxes,panel=True)


def _verify_opaque_caption(image, candidate, replacement, evidence):
 """Rebuild a controlled opaque caption and require pixel-exact text coverage.

 This remains a fallback when OCR cannot recognize a tiny but deterministic
 local rendering. It never certifies inpainted or partially transparent text.
 """
 try:
  if not _valid_replacement(replacement):return False
  proof=evidence.get('caption_proof')
  if not isinstance(proof,dict):return False
  box=tuple(map(int,evidence['box']));l,t,r,b=box;W,H=image.size
  if not (0<=l<r<=W and 0<=t<b<=H):return False
  for key in ('word_box','blur_box'):
   x1,y1,x2,y2=map(float,candidate[key])
   if not (l<=max(0,math.floor(x1)) and t<=max(0,math.floor(y1)) and
           r>=min(W,math.ceil(x2)) and b>=min(H,math.ceil(y2))):return False
  name=evidence['font']
  if Path(name).name!=name:return False
  font=ImageFont.truetype(str(FONT_ROOT/name),int(evidence['font_size']))
  fill=tuple(map(int,evidence['fill']));bg=tuple(map(int,proof['background']))
  stroke=tuple(map(int,proof['stroke']));sw=int(evidence['stroke_width'])
  if any(len(c)!=3 or min(c)<0 or max(c)>255 for c in (fill,bg,stroke)):return False
  contrast=lambda c:sum(v*k for v,k in zip(c,(.299,.587,.114)))
  if abs(contrast(fill)-contrast(bg))<90:return False
  patch=Image.new('RGBA',(r-l,b-t),bg+(255,));draw=ImageDraw.Draw(patch)
  xy=tuple(map(int,proof['xy']))
  bb=draw.textbbox(xy,replacement,font=font,stroke_width=sw)
  if bb[0]<0 or bb[1]<0 or bb[2]>patch.width or bb[3]>patch.height or bb[3]-bb[1]<10:return False
  draw.text(xy,replacement,font=font,fill=fill+(255,),stroke_width=sw,stroke_fill=stroke+(255,))
  return image.convert('RGBA').crop(box).tobytes()==patch.tobytes()
 except (KeyError,ValueError,TypeError,OSError,OverflowError):return False


def verify_rendered_word(image:Image.Image, candidate:dict, replacement:str, evidence:dict):
 """Fail closed unless OCR reads exactly the proposed text in its changed region."""
 from PIL import ImageOps
 from image_censor import tesseract_ocr
 try:
  box=tuple(map(int,evidence.get('verify_box',evidence['box']))); method=evidence['method']
  crop=image.convert('RGBA').crop(box)
  if method=='colour_isolated_local':
   variant=candidate['colour_variant']
   if type(variant) is not int:return False
   rgba=np.asarray(crop);hsv=np.asarray(crop.convert('HSV'))
   dist=(hsv[:,:,0].astype(np.int16)-variant)%256
   ink=(dist<43)&(hsv[:,:,1]>100)&(hsv[:,:,2]>110)&(rgba[:,:,3]>100)
   prepared=Image.fromarray((~ink).astype('uint8')*255)
  elif method=='transparent_neutral_local':
   alpha=np.asarray(crop.getchannel('A')); prepared=Image.fromarray((alpha<=35).astype('uint8')*255)
  elif method=='transparent_dark_outline_local':
   prepared=Image.new('RGB',crop.size,'white');prepared.paste(crop,(0,0),crop.getchannel('A'))
  elif method in ('dark_neutral_local','textured_light_local','inpaint_light_local','outlined_photo_local'):
   gray=np.asarray(crop.convert('L')); prepared=Image.fromarray((gray<145).astype('uint8')*255)
  elif method=='transparent_component_local':
   rgba=np.asarray(crop);prepared=Image.fromarray((rgba[:,:,3]<=35).astype('uint8')*255)
  elif method in ('flat_white_local','reconstructed_word_local','reconstructed_caption_local'):
   prepared=Image.new('RGB',crop.size,'white');prepared.paste(crop,(0,0),crop.getchannel('A'))
  else:return False
  # Small outlined letters are sometimes misread after one threshold. Try a
  # bounded set of contrast levels while retaining exact text matching.
  variants=[prepared]
  if method in ('textured_light_local','inpaint_light_local','outlined_photo_local'):
   variants=[Image.fromarray((gray<level).astype('uint8')*255) for level in (145,175,195,220)]
  if method=='transparent_component_local':
   # Hue contrast and black/white outline are both available for OCR.
   flat=Image.new('RGB',crop.size,'white');flat.paste(crop,(0,0),crop.getchannel('A'));variants=[prepared,flat]
   gray=np.asarray(flat.convert('L'));variants.extend(Image.fromarray((gray>level).astype('uint8')*255) for level in (80,120,160,200))
   hs=np.asarray(crop.convert('HSV'));visible=rgba[:,:,3]>90
   for level in (70,100,130):
    ink=(hs[:,:,1]>level)&(hs[:,:,2]>75)&visible
    if np.count_nonzero(ink)>20:variants.append(Image.fromarray((~ink).astype('uint8')*255))
  if method in ('reconstructed_word_local','reconstructed_caption_local'):
   gray=np.asarray(prepared.convert('L'));variants=[prepared]+[Image.fromarray((gray<level).astype('uint8')*255) for level in (115,145,175,195,220)]+[Image.fromarray((gray>=level).astype('uint8')*255) for level in (115,145,175,195,220)]
  if method in ('transparent_component_local','transparent_neutral_local','transparent_dark_outline_local'):
   # Silhouettes of outlined letters can merge across words. Independently
   # read the actual light/dark ink, preserving all letters of the phrase.
   a=np.asarray(crop);visible=a[:,:,3]>90
   for level in (175,205):
    light=(a[:,:,:3].min(axis=2)>level)&visible
    if np.count_nonzero(light)>20:variants.append(Image.fromarray((~light).astype('uint8')*255))
   dark=(a[:,:,:3].max(axis=2)<90)&visible
   if np.count_nonzero(dark)>20:variants.append(Image.fromarray((~dark).astype('uint8')*255))
  # A fully opaque, deterministic panel has a stronger coverage proof than
  # an OCR reading of a small sticker. Preserve normal verification for all
  # other renderers.
  if method=='reconstructed_caption_local' and _verify_opaque_caption(image,candidate,replacement,evidence):return True
  normalized=lambda value: ''.join(re.findall(r'[а-яё]',str(value).casefold())).replace('ё','е')
  expected=normalized(replacement)
  if not expected:return False
  for prepared in variants:
   if method in ('textured_light_local','inpaint_light_local','outlined_photo_local','reconstructed_word_local','reconstructed_caption_local','transparent_component_local','transparent_neutral_local','transparent_dark_outline_local'):prepared=prepared.resize((prepared.width*2,prepared.height*2),Image.Resampling.NEAREST)
   prepared=ImageOps.expand(prepared,border=48,fill='white')
   result=tesseract_ocr(prepared,psm='7',glyphs_if_profanity=True)
   observed=''.join(normalized(word.get('text','')) for word in result)
   if observed==expected and not any(profanity_spans(word.get('text','')) for word in result):return True
  return False
 except (OSError,ValueError,TypeError,KeyError,cv2.error,RuntimeError,subprocess.SubprocessError):return False
