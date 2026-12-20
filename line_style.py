"""Fit the source caption's typeface, ink and baseline, then replace full spans."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import os
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from fontTools.ttLib import TTFont


_WINDOWS_FACES = (
    'arial', 'arialbd', 'arialbi', 'ariali', 'ariblk', 'impact', 'georgia',
    'georgiab', 'georgiai', 'georgiaz', 'times', 'timesbd', 'timesi', 'timesbi',
    'calibri', 'calibrib', 'calibrii', 'calibriz', 'cambria', 'cambriab',
    'cambriai', 'cambriaz', 'comic', 'comicbd', 'comici', 'comicz', 'tahoma',
    'tahomabd', 'segoeui', 'segoeuib', 'segoeuii', 'segoeuiz', 'segoesc',
    'segoescb', 'segoepr', 'segoeprb', 'Gabriola', 'consola', 'consolab',
    'MTCORSVA', 'PRISTINA', 'BRUSHSCI', 'RAGE', 'VIVALDII',
    'verdana', 'verdanab', 'verdanai', 'verdanaz', 'trebuc', 'trebucbd',
    'trebucit', 'trebucbi', 'cour', 'courbd', 'couri', 'courbi',
)


@lru_cache(maxsize=1)
def fonts():
    root = Path(__file__).parent
    win = Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts'
    candidates = [win / (name + '.ttf') for name in _WINDOWS_FACES]
    candidates += sorted((root / 'fonts').rglob('*.ttf'))
    candidates += [Path('/usr/share/fonts/truetype/dejavu') / n for n in
                   ('DejaVuSans.ttf', 'DejaVuSans-Bold.ttf', 'DejaVuSerif.ttf',
                    'DejaVuSerif-Bold.ttf', 'DejaVuSans-Oblique.ttf')]
    result = {}
    for path in candidates:
        if not path.is_file():
            continue
        try:
            with TTFont(str(path), lazy=True, fontNumber=0) as font:
                cmap = font.getBestCmap()
                if not all(ord(char) in cmap for char in 'АБГЖЙЦЩЪЫЭЮЯабгжйцщъыэюяЁё'):
                    continue
                weights = (400, 600, 700) if 'fvar' in font else (None,)
            for weight in weights:
                name = path.name if weight is None else f'{path.stem.split("[")[0]}:{weight}'
                result[name] = (path, weight)
        except (OSError, ValueError, KeyError):
            continue
    return result


@lru_cache(maxsize=256)
def face(name, size):
    path, weight = fonts()[name]
    font = ImageFont.truetype(str(path), size)
    if weight is not None:
        font.set_variation_by_axes([weight])
    return font


def glyph_mask(name, text):
    font = face(name, 100)
    left, top, right, bottom = font.getbbox(text)
    canvas = Image.new('L', (max(1, right-left+8), max(1, bottom-top+8)))
    ImageDraw.Draw(canvas).text((4-left, 4-top), text, font=font, fill=255)
    return np.asarray(canvas)


def tight(mask):
    y, x = np.where(mask > 110)
    if len(x) < 3:
        return None
    box = int(x.min()), int(y.min()), int(x.max()+1), int(y.max()+1)
    l, t, r, b = box
    return mask[t:b, l:r], box


def _normalized(mask):
    crop = tight(mask)
    if crop is None:
        return None
    data, _ = crop
    return cv2.resize(data, (32, 48), interpolation=cv2.INTER_AREA).astype(np.float32)/255, data.shape[1]/data.shape[0]


def _shear(mask,amount):
    if abs(amount)<.015:return mask
    h,w=mask.shape
    border=int(math.ceil(abs(amount)*h))+2
    matrix=np.float32([[1,-amount,border if amount>=0 else 0],[0,1,0]])
    result=cv2.warpAffine(mask,matrix,(w+border,h),flags=cv2.INTER_LINEAR)
    cropped=tight(result)
    return cropped[0] if cropped else mask


@lru_cache(maxsize=4096)
def _template(name, char):
    return _normalized(glyph_mask(name, char))


def _dice(a, b):
    return float(2*np.minimum(a, b).sum()/max(1.e-6, float(a.sum()+b.sum())))


def _edge_descriptor(shape):
    gx=cv2.Sobel(shape,cv2.CV_32F,1,0,ksize=3)
    gy=cv2.Sobel(shape,cv2.CV_32F,0,1,ksize=3)
    magnitude,angle=cv2.cartToPolar(gx,gy,angleInDegrees=True)
    direction=((angle%180)/22.5).astype(np.int32)%8
    result=[]
    for y in range(0,shape.shape[0],12):
        for x in range(0,shape.shape[1],8):
            hist=np.bincount(direction[y:y+12,x:x+8].ravel(),
                             weights=magnitude[y:y+12,x:x+8].ravel(),minlength=8)
            result.extend(hist/(np.linalg.norm(hist)+1.e-6))
    result=np.asarray(result,np.float32)
    return result/(np.linalg.norm(result)+1.e-6)


@lru_cache(maxsize=4096)
def _template_edges(name,char):
    data=_template(name,char)
    return _edge_descriptor(data[0]) if data is not None else None


def _bounds(points, width, height):
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    l, t = np.floor(points.min(axis=0)).astype(int)
    r, b = np.ceil(points.max(axis=0)).astype(int)
    return max(0,l), max(0,t), min(width,r), min(height,b)


def _warp_rgba(array,matrix,size,border_mode):
    """Interpolate colour in premultiplied space, including WebP alpha."""
    if array[:,:,3].min()==255 and border_mode==cv2.BORDER_REPLICATE:
        return cv2.warpPerspective(array,matrix,size,flags=cv2.INTER_LINEAR,borderMode=border_mode)
    values=array.astype(np.float32)/255
    values[:,:,:3]*=values[:,:,3:4]
    warped=cv2.warpPerspective(values,matrix,size,flags=cv2.INTER_LINEAR,borderMode=border_mode)
    alpha=warped[:,:,3:4]
    warped[:,:,:3]=np.divide(warped[:,:,:3],alpha,out=np.zeros_like(warped[:,:,:3]),where=alpha>.003)
    return np.round(np.clip(warped,0.,1.)*255).astype(np.uint8)


class LinePlane:
    """Rectify the entire detector polygon, preserving the original coordinates."""
    def __init__(self, source, line, neighbours=()):
        self.source = np.asarray(source.convert('RGBA'))
        self.line = line
        polygon = np.asarray(line['polygon'], dtype=np.float32)
        if polygon.shape != (4,2):
            l,t,r,b = line['box']
            polygon = np.float32([[l,t],[r,t],[r,b],[l,b]])
        width = max(4, round(max(np.linalg.norm(polygon[1]-polygon[0]), np.linalg.norm(polygon[2]-polygon[3]))))
        height = max(4, round(max(np.linalg.norm(polygon[3]-polygon[0]), np.linalg.norm(polygon[2]-polygon[1]))))
        self.pad = max(3, min(12, round(height*.12)))
        p = self.pad
        self.width, self.height = width+2*p, height+2*p
        destination = np.float32([[p,p],[p+width-1,p],[p+width-1,p+height-1],[p,p+height-1]])
        self.matrix = cv2.getPerspectiveTransform(polygon, destination)
        self.inverse = cv2.getPerspectiveTransform(destination, polygon)
        self.original = self.warp(self.source)
        self.valid=cv2.warpPerspective(np.ones(self.source.shape[:2],np.uint8),self.matrix,
                                       (self.width,self.height),flags=cv2.INTER_NEAREST)>0
        # Detector boxes may overlap for tightly stacked labels. Separate
        # their actual lanes at the midpoint of the two line centres.
        centre=self.height/2
        lane=np.ones((self.height,self.width),np.uint8)
        for neighbour in neighbours:
            if neighbour is line:continue
            x1,y1,x2,y2=neighbour['box']
            other_polygon=neighbour.get('polygon')
            if other_polygon is None or len(other_polygon)!=4:
                other_polygon=[[x1,y1],[x2,y1],[x2,y2],[x1,y2]]
            converted=cv2.perspectiveTransform(np.float32([other_polygon]),self.matrix)[0]
            low=converted.min(axis=0);high=converted.max(axis=0)
            common=max(0,min(self.width,high[0])-max(0,low[0]))
            other_centre=float((low[1]+high[1])/2)
            separation=abs(other_centre-centre)
            other_height=float(high[1]-low[1])
            if (common<.35*min(width,float(high[0]-low[0])) or separation<.50*min(height,other_height)
                    or separation>1.5*max(height,other_height)):continue
            boundary=max(0,min(self.height,round((centre+other_centre)/2)))
            if other_centre>centre:lane[boundary:]=0
            else:lane[:boundary]=0
        self.valid&=lane>0
        self.source_valid=cv2.warpPerspective(lane,self.inverse,
            (self.source.shape[1],self.source.shape[0]),flags=cv2.INTER_NEAREST)>0
        self.background_cache={}
        self.alpha_labels=None
        self.alpha_stats=None
        self.caption_components=set()
        if float(np.mean(self.source[:,:,3]<24))>.03:
            _,labels,stats,_=cv2.connectedComponentsWithStats((self.source[:,:,3]>24).astype(np.uint8),8)
            zones=np.zeros(self.source.shape[:2],np.uint8)
            for item in (neighbours or [line]):
                points=item.get('polygon')
                if points is None or len(points)!=4:
                    x1,y1,x2,y2=item['box'];points=[[x1,y1],[x2,y1],[x2,y2],[x1,y2]]
                cv2.fillPoly(zones,[np.round(np.asarray(points)).astype(np.int32)],255)
            zones=cv2.dilate(zones,np.ones((7,7),np.uint8))
            counts=np.bincount(labels[zones>0],minlength=len(stats))
            self.caption_components={index for index in range(1,len(stats))
                                     if counts[index]>.62*stats[index,4] and stats[index,4]<zones.size*.35}
            self.alpha_labels=cv2.warpPerspective(labels.astype(np.float32),self.matrix,
                (self.width,self.height),flags=cv2.INTER_NEAREST).astype(np.int32)
            self.alpha_stats=stats
        self.char_boxes = []
        for char in line.get('chars', []):
            if not char.get('box'):
                continue
            poly = char.get('polygon')
            if poly is None or len(poly) != 4:
                l,t,r,b = char['box']
                poly = [[l,t],[r,t],[r,b],[l,b]]
            converted = cv2.perspectiveTransform(np.float32([poly]), self.matrix)[0]
            box = _bounds(converted, self.width, self.height)
            self.char_boxes.append((char, box))

    def warp(self, array):
        return _warp_rgba(array,self.matrix,(self.width,self.height),cv2.BORDER_REPLICATE)

    def span(self, start, end):
        selected = [box for char,box in self.char_boxes if char['start']>=start and char['end']<=end]
        before = [box for char,box in self.char_boxes if char['end']<=start]
        after = [box for char,box in self.char_boxes if char['start']>=end]
        if not selected and not (start==0 and end==len(self.line['text'])):
            return None
        left = min((b[0] for b in selected), default=self.pad)
        right = max((b[2] for b in selected), default=self.width-self.pad)
        # CTC cell edges can be inside an actual terminal glyph. Midpoints
        # protect neighbouring words; terminal words use the outer detector.
        l = max(0, (max(b[2] for b in before)+left)//2) if before else 0
        r = min(self.width, (min(b[0] for b in after)+right+1)//2) if after else self.width
        if r-l < 3:
            return None
        return l,0,r,self.height

    def commit(self, current, patch, edit_mask):
        h,w = self.source.shape[:2]
        # Only pixels actually painted or removed are mapped back. The
        # interpolation of unchanged pixels is never copied to the source.
        restored = _warp_rgba(patch,self.inverse,(w,h),cv2.BORDER_CONSTANT)
        mask = (cv2.warpPerspective(edit_mask, self.inverse, (w,h), flags=cv2.INTER_NEAREST)>0)&self.source_valid
        result = np.array(current.convert('RGBA'))
        result[mask] = restored[mask]
        yy,xx = np.where(mask)
        if not len(xx):
            return current, None
        return Image.fromarray(result), [int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)]


def _ink_candidates(rgba):
    rgb = rgba[:,:,:3]
    valid = rgba[:,:,3]>100
    if not valid.any():
        return []
    v = rgb.astype(np.int16)
    low, high = v.min(axis=2), v.max(axis=2)
    masks = [('white',(low>170)&valid), ('black',(high<100)&valid)]
    # Quantised palette retains saturated ink and muted captions. Shape
    # matching chooses which cluster is writing, even on a coloured photo.
    quantized = (rgb[valid]//32).astype(np.int32)
    keys,counts = np.unique(quantized[:,0]*64+quantized[:,1]*8+quantized[:,2],return_counts=True)
    gradient=cv2.Canny(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),45,100)>0
    edged=valid&cv2.dilate(gradient.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
    if edged.any():
        q=(rgb[edged]//32).astype(np.int32)
        edge_keys,edge_counts=np.unique(q[:,0]*64+q[:,1]*8+q[:,2],return_counts=True)
        palette=list(dict.fromkeys([*keys[np.argsort(counts)[-10:]],*edge_keys[np.argsort(edge_counts)[-8:]]]))
    else:palette=keys[np.argsort(counts)[-10:]]
    for key in palette:
        color=np.array([(key//64)*32+16,((key//8)%8)*32+16,(key%8)*32+16])
        delta=np.max(np.abs(v-color),axis=2)
        masks.append((str(int(key)),(delta<47)&valid))
    if (rgba[:,:,3]<30).mean()>.04:
        masks.append(('alpha',valid))
    result=[]
    for name,mask in masks:
        # Background patches often dominate a quantised palette on photos.
        # Exclude connected slabs, while retaining cursive, connected letters.
        count,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),8)
        total=mask.size
        h,w=mask.shape
        for index,(x,y,cw,ch,area) in enumerate(stats[1:],1):
            solid=area/max(1,cw*ch)
            border=(x==0 or y==0 or x+cw==w or y+ch==h)
            if area>total*.23 or (border and solid>.58 and area>total*.035) or (
                    area>total*.06 and ch>h*.87 and solid>.55):
                mask[labels==index]=False
        coverage=float(np.mean(mask))
        if .012<=coverage<=.53:
            result.append((name,mask.astype(np.uint8)*255))
    # A narrow coloured outline can contain nearly all of a tiny letter's
    # visible pixels. Recover the consistent ink inside the contour instead
    # of choosing the outline itself as the fill colour.
    inner_candidates=[]
    for name,outer in result:
        if name=='alpha':continue
        closed=cv2.morphologyEx(outer,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        contours,_=cv2.findContours(closed,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        filled=np.zeros_like(outer)
        cv2.drawContours(filled,contours,-1,255,cv2.FILLED)
        inside=(filled>0)&~(outer>0)&valid
        if inside.sum()<max(8,(outer>0).sum()*.07):continue
        source_pixels=rgb[inside]
        q=(source_pixels//24).astype(np.int32)
        packed=q[:,0]*144+q[:,1]*12+q[:,2]
        keys,counts=np.unique(packed,return_counts=True)
        outer_columns=max(1,int(np.count_nonzero(np.any(outer>0,axis=0))))
        outer_color=np.median(rgb[outer>0],axis=0)
        for key in keys[np.argsort(counts)[-3:]]:
            colour=np.median(source_pixels[packed==key],axis=0)
            if np.linalg.norm(colour-outer_color)<62:continue
            core=inside&(np.max(np.abs(v-colour),axis=2)<53)
            columns=int(np.count_nonzero(np.any(core,axis=0)))
            if columns/outer_columns<.55 or core.sum()<max(10,(outer>0).sum()*.09):continue
            inner_candidates.append(('inner_'+name,core.astype(np.uint8)*255))
            break
    result.extend(inner_candidates)
    return result


def _ink_topology(candidates,rgba):
    """Distinguish a letter's solid fill from the surrounding outline."""
    adjustments={name:0. for name,_ in candidates}
    colors={name:np.median(rgba[:,:,:3][mask>0],axis=0) for name,mask in candidates}
    for name,mask in candidates:
        if name=='alpha':continue
        contours,_=cv2.findContours(mask.copy(),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        filled=np.zeros_like(mask)
        cv2.drawContours(filled,contours,-1,255,cv2.FILLED)
        holes=(filled>0)&~(mask>0)
        if not holes.any():continue
        mask_mass=max(1,int(np.count_nonzero(mask)))
        for other,other_mask in candidates:
            if other==name or other=='alpha':continue
            if np.linalg.norm(colors[name]-colors[other])<85:continue
            mass=int(np.count_nonzero(other_mask))
            # Small dark counters (О, Р, В) inside light letters are
            # background. A real inset fill occupies a substantial part of
            # the enclosing strokes across the caption.
            saturated=(np.ptp(colors[name])>65 and np.ptp(colors[other])>65)
            transparent=float(np.mean(rgba[:,:,3]<24))>.08
            minratio=.12 if saturated or transparent else .33
            if not max(minratio*mask_mass,mask.size*(.018 if saturated or transparent else .045))<=mass<=1.6*mask_mass:continue
            enclosed=float(np.count_nonzero(holes&(other_mask>0)))/mass
            if enclosed>.48:
                benefit=min(.28,enclosed*.33)
                adjustments[name]=min(adjustments[name],-benefit)
                adjustments[other]=max(adjustments[other],benefit*.55)
    if 'alpha' in adjustments:
        adjustments['alpha']-=.20
    for name in tuple(adjustments):
        if name.startswith('inner_'):
            adjustments[name]=max(.12,adjustments[name])
            outer=name[6:]
            if outer in adjustments:adjustments[outer]=min(-.16,adjustments[outer])
    return adjustments


def _shape_observations(plane, mask):
    obs=[]
    for char,(l,t,r,b) in plane.char_boxes:
        token=char['text']
        if len(token)!=1 or not token.isalpha() or char.get('confidence',0)<.42 or r-l<3:
            continue
        data=_normalized(mask[t:b,l:r])
        if data and .08<float(np.mean(data[0]))<.88:
            obs.append((token,*data,_edge_descriptor(data[0])))
    if len(obs)>14:
        obs=[obs[i] for i in np.linspace(0,len(obs)-1,14).astype(int)]
    return obs


def _glyph_coverage(plane,mask, start=0, end=None):
    end=len(plane.line['text']) if end is None else end
    expected=[]
    for char,(l,t,r,b) in plane.char_boxes:
        if not (start<=char['start'] and char['end']<=end and char['text'].isalpha()):continue
        if r-l<2 or b-t<3:continue
        area=(r-l)*(b-t)
        amount=int(np.count_nonzero(mask[t:b,l:r]))
        expected.append(amount>=max(2,area*.018))
    return float(np.mean(expected)) if expected else 1.


@lru_cache(maxsize=128)
def _line_template(name,text):
    data=tight(glyph_mask(name,text))
    return data[0] if data else None


def _rank(plane, mask, observed, name, line_crop, *, include_words=True):
    scores=[]
    widths=[]
    for token,shape,aspect,edges in observed:
        template=_template(name,token)
        if template is None:
            continue
        mat,ideal=template
        descriptor=_template_edges(name,token)
        edge_score=float(np.dot(edges,descriptor)) if descriptor is not None else 0.
        occupancy=abs(float(np.mean(mat))-float(np.mean(shape)))
        scores.append(.78*_dice(mat,shape)+.22*edge_score-.17*occupancy)
        widths.append(math.log(max(.001,aspect/ideal)))
    line_score=0.
    if line_crop is not None:
        template=_line_template(name,plane.line['text'])
        if template is not None:
            rendered=cv2.resize(template,(line_crop.shape[1],line_crop.shape[0]),interpolation=cv2.INTER_AREA)
            line_score=_dice(rendered.astype(np.float32)/255,line_crop.astype(np.float32)/255)
    word_scores=[]
    for word in (plane.line.get('words',[]) if include_words else ()):
        text=word['text']
        if len(text)<3 or not all(char.isalpha() for char in text):
            continue
        bounds=plane.span(word['start'],word['end'])
        if not bounds:
            continue
        l,t,r,b=bounds
        data=tight(_letter_band(mask[t:b,l:r]))
        template=_line_template(name,text)
        if data is None or template is None:
            continue
        crop=data[0]
        predicted=cv2.resize(template,(crop.shape[1],crop.shape[0]),interpolation=cv2.INTER_AREA)
        word_scores.append(_dice(predicted.astype(np.float32)/255,crop.astype(np.float32)/255))
    if word_scores:
        line_score=.25*line_score+.75*float(np.median(word_scores))
    if scores:
        med=float(np.median(widths))
        dispersion=float(np.median(np.abs(np.asarray(widths)-med)))
        glyph_score=float(np.mean(scores))-.14*dispersion
        stretch=math.exp(med)
        stretch_penalty=.055*max(0.,abs(med)-.20)
        glyph_weight=.40 if len(scores)>=5 else .28
        return (1-glyph_weight)*line_score+glyph_weight*glyph_score-stretch_penalty, stretch
    return line_score*.88, 1.


def _estimate_shear(plane,mask,font):
    samples=[]
    for word in plane.line['words']:
        text=word['text']
        if len(text)<4 or not text.isalpha():continue
        bounds=plane.span(word['start'],word['end'])
        if not bounds:continue
        l,t,r,b=bounds
        observed=tight(_letter_band(mask[t:b,l:r]))
        template=_line_template(font,text)
        if observed is not None and template is not None:
            samples.append((observed[0],template))
    if not samples:return 0.
    scores=[]
    for amount in (0.,-.35,-.24,-.12,.12,.24,.35,.48):
        similarity=[]
        for observed,template in samples:
            predicted=cv2.resize(_shear(template,amount),(observed.shape[1],observed.shape[0]),
                                 interpolation=cv2.INTER_AREA)
            similarity.append(_dice(predicted.astype(np.float32)/255,observed.astype(np.float32)/255))
        scores.append((float(np.median(similarity))-.025*abs(amount),amount))
    best=max(scores)
    return best[1] if best[0]>scores[0][0]+.018 else 0.


def _calibrate_layout(plane,mask,font):
    """Estimate baseline and point size from repeated original glyph heights."""
    measurements=[]
    typeface=face(font,100)
    for char,(l,t,r,b) in plane.char_boxes:
        token=char['text']
        if len(token)!=1 or not token.isalpha() or char.get('confidence',0)<.62:continue
        data=tight(mask[t:b,l:r])
        reference=tight(glyph_mask(font,token))
        if not data or not reference:continue
        observed,(x1,y1,x2,y2)=data
        if observed.shape[0]<5 or observed.shape[1]<2:continue
        scale=observed.shape[0]/max(1,reference[0].shape[0])
        if not .025<=scale<=3.:continue
        bbox=typeface.getbbox(token,anchor='ls')
        baseline=t+y2-bbox[3]*scale
        measurements.append((scale,baseline,observed.shape[1]/max(1,reference[0].shape[1])))
    if len(measurements)<3:return None
    data=np.asarray(measurements)
    scale=float(np.median(data[:,0]))
    good=data[(data[:,0]>=scale*.66)&(data[:,0]<=scale*1.50)]
    if len(good)<3:return None
    baseline=float(np.median(good[:,1]))
    if np.median(np.abs(good[:,1]-baseline))>max(3,scale*12):return None
    return {'scale':float(np.median(good[:,0])),'baseline':baseline,
            'xscale':float(np.median(good[:,2])),'references':len(good)}


def _vertical_slant(shape):
    contour=cv2.Canny((shape*255).astype(np.uint8),45,120)
    segments=cv2.HoughLinesP(contour,1,np.pi/180,7,minLineLength=9,maxLineGap=3)
    if segments is None:return []
    slopes=[]
    for x1,y1,x2,y2 in segments[:,0]:
        dy=y2-y1
        if abs(dy)>=9 and abs((x2-x1)/dy)<.58:
            slopes.append(-(x2-x1)/dy)
    return slopes


def _ink_radius(mask):
    """Measure stroke thickness with real zero pixels beyond the tight glyph.

    Without this border the distance transform overestimates thick block
    fonts. Supersampling retains fractional corrections for small captions.
    """
    expanded=cv2.resize(mask,(0,0),fx=3,fy=3,interpolation=cv2.INTER_LINEAR)
    binary=np.pad((expanded>110).astype(np.uint8),3)
    distances=cv2.distanceTransform(binary,cv2.DIST_L2,5)
    positive=distances[distances>0]
    return float(np.quantile(positive,.70)/3) if positive.size else 0.


def _calibrate_weight(plane,mask,font):
    """Estimate a shared weight correction from observed glyphs at source scale."""
    deltas=[]
    for char,(l,t,r,b) in plane.char_boxes:
        token=char['text']
        if len(token)!=1 or not token.isalpha() or char.get('confidence',0)<.58:
            continue
        observed=tight(mask[t:b,l:r])
        reference=tight(glyph_mask(font,token))
        if observed is None or reference is None:
            continue
        actual=observed[0]
        ideal=reference[0]
        height,width=actual.shape
        if width<3 or height<6:
            continue
        predicted=cv2.resize(ideal,(width,height),interpolation=cv2.INTER_AREA)
        if _dice(actual.astype(np.float32)/255,predicted.astype(np.float32)/255)<.56:
            continue
        actual_radius=_ink_radius(actual)
        predicted_radius=_ink_radius(predicted)
        if not min(actual_radius,predicted_radius):
            continue
        # The correction is measured in font-size units (the face at 100),
        # not in a glyph's stretched 32x48 template coordinates.
        scale=height/max(1,ideal.shape[0])
        delta=(actual_radius-predicted_radius)/max(.04,scale)
        deltas.append(float(np.clip(delta,-4.,4.)))
    if len(deltas)<3:
        return 0.,len(deltas)
    return float(np.median(deltas)),len(deltas)


def _adjust_weight(template,delta):
    """Apply fractional emboldening to every glyph using one shared radius."""
    radius=round(abs(delta)*3)
    if radius<1:
        return template
    expanded=cv2.resize(template,(0,0),fx=3,fy=3,interpolation=cv2.INTER_LINEAR)
    pad=radius+2
    padded=np.pad(expanded,pad)
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1))
    changed=cv2.dilate(padded,kernel) if delta>0 else cv2.erode(padded,kernel)
    if delta<0:
        # Keep a question mark's dot, an i-breve or a tiny comma alive.
        count,labels,stats,_=cv2.connectedComponentsWithStats((padded>110).astype(np.uint8),8)
        for index in range(1,count):
            x,y,w,h,area=stats[index]
            region=labels[y:y+h,x:x+w]==index
            result=changed[y:y+h,x:x+w]
            if np.count_nonzero((result>110)&region)<max(1,area*.48):
                original=padded[y:y+h,x:x+w]
                result[region]=np.maximum(result[region],original[region])
    result=cv2.resize(changed[pad:-pad,pad:-pad],(template.shape[1],template.shape[0]),
                      interpolation=cv2.INTER_AREA)
    if np.count_nonzero(result>110)<np.count_nonzero(template>110)*.60:
        return template
    return result


def _glyph_traits(plane,mask,font):
    observed_slants=[]
    template_slants=[]
    upright_scores=[]
    lowercase_scores=[]
    for token,shape,_,_ in _shape_observations(plane,mask):
        data=_template(font,token)
        if data is None:continue
        template,_=data
        if token.casefold() in 'бвгдежзийклмнпртуфцчшщьы':
            observed_slants.extend(_vertical_slant(shape))
            template_slants.extend(_vertical_slant(template))
        if token.casefold() in 'абвгдежзийклмнопртуфцчшщьы':
            upper=_template(font,token.upper())
            lower=_template(font,token.lower())
            if upper is not None and lower is not None and _dice(upper[0],lower[0])<.87:
                upright_scores.append(_dice(shape,upper[0]))
                lowercase_scores.append(_dice(shape,lower[0]))
    slant=0.
    if len(observed_slants)>=5 and len(template_slants)>=5:
        slant=float(np.clip(np.median(observed_slants)-np.median(template_slants),-.35,.42))
    uppercase=None
    if len(upright_scores)>=3:
        difference=float(np.median(np.asarray(upright_scores)-np.asarray(lowercase_scores)))
        if abs(difference)>.10:uppercase=difference>0
    return slant,uppercase


def _source_glyph_support(plane,style,start,end):
    """Localise actual glyph edges when text and artwork share an ink colour."""
    layout=style.get('layout')
    if not layout:return None
    expected=np.zeros((plane.height,plane.width),np.uint8)
    observed=(style['mask']>0).astype(np.float32)
    typeface=face(style['font'],100)
    matched=0
    count=0
    for char,(l,t,r,b) in plane.char_boxes:
        if not (start<=char['start'] and char['end']<=end and char['text'].strip()):continue
        token=char['text']
        data=tight(glyph_mask(style['font'],token))
        if not data:continue
        count+=1
        ref=_shear(data[0],style.get('shear',0.))
        height=max(3,round(ref.shape[0]*layout['scale']))
        width=max(2,round(ref.shape[1]*layout['xscale']))
        if width>plane.width or height>plane.height:
            expected[t:b,l:r]=255;continue
        glyph=cv2.resize(ref,(width,height),interpolation=cv2.INTER_AREA).astype(np.float32)/255
        centre=(l+r)/2
        bbox=typeface.getbbox(token,anchor='ls')
        y=round(layout['baseline']+bbox[1]*layout['scale'])
        x=round(centre-width/2)
        margin=max(2,min(8,round(height*.16)))
        x1=max(0,x-margin);y1=max(0,y-margin)
        x2=min(plane.width,x+width+margin);y2=min(plane.height,y+height+margin)
        search=observed[y1:y2,x1:x2]
        if search.shape[0]<height or search.shape[1]<width:
            expected[t:b,l:r]=255;continue
        correlation=cv2.matchTemplate(search,glyph,cv2.TM_CCORR_NORMED)
        _,score,_,location=cv2.minMaxLoc(correlation)
        px,py=x1+location[0],y1+location[1]
        actual=observed[py:py+height,px:px+width]
        if score<.53 or _dice(actual,glyph)<.44:
            expected[t:b,l:r]=255;continue
        region=np.zeros_like(expected)
        region[py:py+height,px:px+width]=(glyph>.18).astype(np.uint8)*255
        expected=np.maximum(expected,cv2.dilate(region,np.ones((5,5),np.uint8)))
        matched+=1
    return expected if count>=4 and matched>=max(3,count*.60) else None


def _outline(plane, mask, ink_color):
    rgba=plane.original
    rgb=rgba[:,:,:3].astype(np.int16)
    ink=mask>0
    if not ink.any():
        return 0,None
    radius=max(1,min(8,round(plane.height*.09)))
    distance=cv2.distanceTransform((~ink).astype(np.uint8),cv2.DIST_L2,5)
    wide=(distance>0)&(distance<=radius+.5)
    ring=wide&~ink&(rgba[:,:,3]>130)
    if not ring.any():
        return 0,None
    # Estimate outline colour from the first pixels outside the fill; use
    # distinct dark/light or saturated clusters, avoiding the mixed median.
    samples=rgb[ring]
    candidates=[np.median(samples,axis=0)]
    for selector in (samples.max(axis=1)<100,samples.min(axis=1)>170):
        if selector.sum()>=max(4,len(samples)*.12):
            candidates.append(np.median(samples[selector],axis=0))
    # Coloured outlines also have a repeated palette colour; include the
    # most frequent quantised clusters from the near-edge band.
    q=(samples//32).astype(np.int32)
    keys,counts=np.unique(q[:,0]*64+q[:,1]*8+q[:,2],return_counts=True)
    for key in keys[np.argsort(counts)[-4:]]:
        cluster=samples[(q[:,0]*64+q[:,1]*8+q[:,2])==key]
        if len(cluster)>3:candidates.append(np.median(cluster,axis=0))
    far=(~wide)&(rgba[:,:,3]>130)
    best=(0.,0,None)
    for other in candidates:
        contrast=np.linalg.norm(other-np.asarray(ink_color))
        if contrast<75:
            continue
        match=(np.linalg.norm(rgb-other,axis=2)<65)&(rgba[:,:,3]>130)
        far_share=float(np.mean(match[far])) if far.any() else 0.
        shares=[]
        for thickness in range(1,radius+1):
            annulus=(distance>thickness-.5)&(distance<=thickness+.5)&plane.valid
            if annulus.any():shares.append((float(np.mean(match[annulus])),thickness))
        if not shares:continue
        near_share,_=max(shares)
        if near_share<.29 or near_share<far_share+.10:continue
        # A true stroke repeats around separate glyphs. A patch of the
        # photographed background next to a few letters is insufficient.
        local_shares=[]
        near_band=(distance>0)&(distance<=min(radius,3)+.5)&plane.valid
        for char,(l,t,r,b) in plane.char_boxes:
            if not char['text'].isalpha() or char.get('confidence',0)<.50:continue
            region=near_band[t:b,l:r]
            if region.sum()>=5:local_shares.append(float(np.mean(match[t:b,l:r][region])))
        if len(local_shares)>=4 and (np.median(local_shares)<.34 or np.mean(np.asarray(local_shares)>.25)<.68):
            continue
        threshold=max(.18,far_share+.10,near_share*.49)
        supported=[]
        for share,width in shares:
            if share>=threshold:supported.append(width)
            elif supported:break
            elif width>2:break
        if not supported:continue
        width=max(supported)
        fill_distance=cv2.distanceTransform(ink.astype(np.uint8),cv2.DIST_L2,5)
        typical=float(np.quantile(fill_distance[ink],.75))
        if near_share<.80:width=min(width,max(1,round(typical*1.8)))
        score=(near_share-far_share)*min(1.5,contrast/180.)
        if score>best[0]:best=(score,width,tuple(map(int,other)))
    if best[1]:
        return best[1],best[2]
    return 0,None


def _letter_band(core):
    """Keep the repeated baseline and discard isolated artwork/timestamp ink."""
    count,labels,stats,_=cv2.connectedComponentsWithStats(core,8)
    if count<4:
        return core
    mass=max(1,int(np.count_nonzero(core)))
    substantial=[(idx,x,y,w,h,area) for idx,(x,y,w,h,area) in enumerate(stats[1:],1)
                 if area>=max(5,mass*.014) and h>=max(4,core.shape[0]*.15)]
    if len(substantial)<3:
        return core
    height=float(np.median([row[4] for row in substantial]))
    top=float(np.median([row[2] for row in substantial]))
    bottom=float(np.median([row[2]+row[4] for row in substantial]))
    low=max(0,math.floor(top-height*.85))
    high=min(core.shape[0],math.ceil(bottom+height*.48))
    cleaned=core.copy()
    for idx,(x,y,w,h,area) in enumerate(stats[1:],1):
        if y+h<low or y>high:
            cleaned[labels==idx]=0
    # A letter that touches a timestamp or scenic highlight can become a
    # single component. Constrain only the anomalous vertical extension.
    cleaned[:low]=0
    cleaned[high:]=0
    return cleaned


def infer_style(plane, preferred=None):
    catalog=fonts()
    if not catalog:
        return None
    choices=[]
    cached={}
    input_pixels=plane.original.copy()
    input_pixels[~plane.valid,3]=0
    candidates=_ink_candidates(input_pixels)
    topology=_ink_topology(candidates,input_pixels)
    for name, mask in candidates:
        data=tight(mask)
        if data is None or data[0].shape[0]<5:
            continue
        crop,_=data
        band=tight(_letter_band(mask))
        if band:crop=band[0]
        observations=_shape_observations(plane,mask)
        # Mask pixels touching the rectangular crop border indicate scenery
        # rather than lettering. Thin edge-clipped glyphs are still allowed.
        edge=np.concatenate((mask[0],mask[-1],mask[:,0],mask[:,-1]))
        coverage=float(np.mean(mask>0))
        penalty=.20*float(np.mean(edge>0))+.30*max(0.,coverage-.20)
        penalty+=.38*(1.-_glyph_coverage(plane,mask))
        rgb=plane.original[:,:,:3].astype(np.float32)
        fill=np.median(rgb[mask>0],axis=0)
        border=(cv2.dilate(mask,np.ones((3,3),np.uint8))>0)&~(mask>0)
        contrast=float(np.median(np.linalg.norm(rgb[border]-fill,axis=1))) if border.any() else 0.
        # A fill cluster that has a crisp edge in many letters is more
        # plausible than a large dark patch around white lettering.
        contrast_bonus=.30*min(1.,contrast/150.)+topology.get(name,0.)
        cached[name]=(observations,crop,contrast_bonus-penalty)
        coarse=[]
        for font in catalog:
            score,stretch=_rank(plane,mask,observations,font,crop,include_words=False)
            coarse.append((score,font,stretch))
        shortlist=sorted(coarse,reverse=True)[:12]
        if preferred and preferred in catalog and all(f!=preferred for _,f,_ in shortlist):
            shortlist.append(next(row for row in coarse if row[1]==preferred))
        for _,font,_ in shortlist:
            score,stretch=_rank(plane,mask,observations,font,crop)
            choices.append((score-penalty+contrast_bonus,font,name,stretch,mask))
    if not choices:
        return None
    choices.sort(key=lambda c:c[0], reverse=True)
    score,font,_,stretch,mask=choices[0]
    if preferred:
        alternative=next((choice for choice in choices if choice[1]==preferred),None)
        reliable=sum(char['text'].isalpha() and char.get('confidence',0)>=.65
                     for char in plane.line.get('chars',[]))
        tolerance=.18 if plane.line.get('uncertain') and reliable<4 else .13
        if alternative and alternative[0]>=score-tolerance:
            best_fill=np.median(plane.original[:,:,:3][mask>0],axis=0)
            alternate_fill=np.median(plane.original[:,:,:3][alternative[-1]>0],axis=0)
            if np.linalg.norm(best_fill-alternate_fill)<55:
                # The caller selects a geometrically related row of similar
                # colour. Its reliable typeface is stronger evidence when the
                # affected row's OCR contains few trustworthy letters.
                score,font,_,stretch,mask=alternative
    if score<.43:
        return None
    def profile(choice):
        rank,typeface,_,deformation,ink_mask=choice
        fill=tuple(map(int,np.median(plane.original[:,:,:3][ink_mask>0],axis=0)))
        stroke,outline=_outline(plane,ink_mask,fill)
        observed_slant,uppercase=_glyph_traits(plane,ink_mask,typeface)
        weight_delta,weight_references=_calibrate_weight(plane,ink_mask,typeface)
        shear=_estimate_shear(plane,ink_mask,typeface)
        if abs(shear)<.08 and abs(observed_slant)>.11:shear=observed_slant
        unique={}
        for value,key,_,_,_ in choices:unique.setdefault(key,round(value,3))
        return {'font':typeface,'score':float(rank),'stretch':float(deformation),'mask':ink_mask,
                'fill':fill,'stroke':stroke,'outline':outline,
                'shear':shear,'boldness':weight_delta*.48,'uppercase':uppercase,
                'weight_delta_em':weight_delta,'weight_references':weight_references,
                'layout':_calibrate_layout(plane,ink_mask,typeface),
                'ranking':list(unique.items())[:8]}
    selected=profile((score,font,'',stretch,mask))
    alternatives=[]
    used={font}
    for choice in choices:
        if choice[1] in used or choice[0]<score-.12:continue
        alternative=profile(choice)
        if np.linalg.norm(np.asarray(alternative['fill'])-np.asarray(selected['fill']))>70:continue
        alternatives.append(alternative)
        used.add(choice[1])
        if len(alternatives)>=3:break
    selected['_alternatives']=alternatives
    return selected


def _scaled_outline_width(stroke, fit_scale):
    """Retain a visible contour without over-weighting a much smaller row."""
    if not stroke:
        return 0
    scaled = stroke * fit_scale
    # When a caption shrinks substantially, upward rounding would add
    # a disproportionately heavy border around its reduced glyphs.
    rounded = round(scaled) if fit_scale < .70 else int(np.ceil(scaled-1e-6))
    return max(1, rounded)


def render_span(plane, current, style, start, end, replacement):
    box=plane.span(start,end)
    if box is None or not replacement.strip():
        return None
    l,t,r,b=box
    whole_row=start==0 and end==len(plane.line['text'])
    # Move the lexical boundary to a nearby valley between actual glyphs.
    # CTC boxes describe time steps, so their midpoint alone can clip the
    # adjacent letter when text is tightly condensed.
    column=(style['mask']>0).sum(axis=0)
    distance=max(2,min(12,round(plane.height*.17)))
    if l>0:
        candidates=range(max(1,l-distance),min(r-3,l+distance+1))
        l=min(candidates,key=lambda x:(column[x]+abs(x-l)*.45,abs(x-l)),default=l)
    if r<plane.width:
        candidates=range(max(l+3,r-distance),min(plane.width-1,r+distance+1))
        r=min(candidates,key=lambda x:(column[x]+abs(x-r)*.45,abs(x-r)),default=r)
    source=plane.original[t:b,l:r]
    core=style['mask'][t:b,l:r].copy()
    # On a word that crosses a coloured background (or sticker artwork),
    # thresholding can lose a subset of glyphs. Recover same-colour ink in
    # those particular character cells instead of shrinking the old span.
    rgb=plane.original[t:b,l:r,:3].astype(np.int16)
    distance=np.linalg.norm(rgb-np.asarray(style['fill']),axis=2)
    direct=(distance<65)&(plane.original[t:b,l:r,3]>90)&plane.valid[t:b,l:r]
    target_boxes=[]
    alphabet_boxes=[]
    for char,(x1,y1,x2,y2) in plane.char_boxes:
        token=char['text']
        if not (start<=char['start'] and char['end']<=end and
                (token.strip() if whole_row else token.isalpha())):continue
        a,c=max(0,x1-l),min(r-l,x2-l)
        u,v=max(0,y1-t),min(b-t,y2-t)
        if a>=c or u>=v:continue
        target_boxes.append((a,u,c,v))
        if token.isalpha():alphabet_boxes.append((a,u,c,v))
        existing=core[u:v,a:c]
        extra=direct[u:v,a:c]
        minimum=3 if token.isalpha() else 1
        if np.count_nonzero(existing)<max(minimum,existing.size*.025) and .005<float(np.mean(extra))<.55:
            existing[extra]=255
    reliable_text=not plane.line.get('uncertain',False) and all(
        str(w.get('normalized',w['text'])).casefold().replace('ё','е')==w['text'].casefold().replace('ё','е')
        for w in plane.line['words'] if w['start']<end and w['end']>start)
    if plane.alpha_labels is not None and reliable_text:
        support=_source_glyph_support(plane,style,start,end)
        if support is not None:
            constrained=cv2.bitwise_and(core,support[t:b,l:r])
            if whole_row:
                # A source component that matches a glyph is removed in its
                # entirety. Cropping its pixels to a slightly off-centre
                # CTC cell would leave the right half of О or a final dot.
                count,labels,stats,_=cv2.connectedComponentsWithStats(core,8)
                for idx,(cx,cy,cw,ch,area) in enumerate(stats[1:],1):
                    component=labels==idx
                    matched=int(np.count_nonzero(component&(constrained>0)))
                    small=area<=max(8,int(plane.height**2*.09))
                    in_caption=any(a<=cx+cw and cx<=c and u<=cy+ch and cy<=v
                                   for a,u,c,v in target_boxes)
                    if (matched>=max(2,area*.17) and area<=core.size*.27) or (small and in_caption):
                        constrained[component]=255
            if np.count_nonzero(constrained)>.65*np.count_nonzero(core):core=constrained
    core=_letter_band(core)
    font=face(style['font'],100)
    old_bbox=font.getbbox(plane.line['text'][start:end],anchor='ls')
    new_bbox=font.getbbox(replacement,anchor='ls')
    layout=style.get('layout')
    if layout:
        margin=max(2,round(layout['scale']*9))
        estimated_top=round(layout['baseline']+old_bbox[1]*layout['scale'])-t
        estimated_bottom=round(layout['baseline']+old_bbox[3]*layout['scale'])-t
        core[:max(0,estimated_top-margin)]=0
        core[min(core.shape[0],max(0,estimated_bottom+margin)):]=0
    old=tight(core)
    if old is None:
        return None
    _,(lx,ly,rx,by)=old
    old_w,old_h=rx-lx,by-ly
    if old_h<5 or old_w<4:
        return None
    if len(alphabet_boxes)>=4:
        complete=sum(np.count_nonzero(core[u:v,a:c])>=max(2,(v-u)*(c-a)*.014)
                     for a,u,c,v in alphabet_boxes)/len(alphabet_boxes)
        detected_width=max(c for _,_,c,_ in alphabet_boxes)-min(a for a,_,_,_ in alphabet_boxes)
        if complete<.72 or old_w<detected_width*.67:return None
    # Near glyph edges include antialias and any outline. Ink removal is
    # constrained to the complete lexical span, with no rectangular fill.
    radius=max(2,style['stroke']+2,min(6,round(old_h*.095)))
    removal=cv2.dilate(core,np.ones((2*radius+1,2*radius+1),np.uint8))
    isolated=np.zeros_like(removal)
    retained_art=np.zeros_like(removal,dtype=bool)
    if float(np.mean(source[:,:,3]<24))>.14:
        labels=plane.alpha_labels[t:b,l:r] if plane.alpha_labels is not None else None
        stats=plane.alpha_stats
        solid=(source[:,:,3]>24).astype(np.uint8)
        if labels is None:
            _,labels,stats,_=cv2.connectedComponentsWithStats(solid,8)
        near=cv2.dilate(core,np.ones((2*radius+1,2*radius+1),np.uint8))>0
        letters=np.zeros_like(core,dtype=bool)
        for a,u,c,v in target_boxes:letters[u:v,a:c]=True
        all_targeted=all(w['start']>=start and w['end']<=end for w in plane.line['words'])
        for idx in np.unique(labels):
            if idx==0:continue
            _,_,cw,ch,area=stats[idx]
            component=labels==idx
            hit=int(np.count_nonzero(component&(core>0)))
            covered=int(np.count_nonzero(component&near))/max(1,area)
            local_area=max(1,int(component.sum()))
            local_near=int(np.count_nonzero(component&near))/local_area
            if idx in plane.caption_components and hit>=max(3,local_area*.10) and local_near>.55:
                # A continuous white outline can connect several caption
                # rows. Its text cluster is safe to remove only inside the
                # selected lexical span and the rectified line lane.
                isolated[component&near&plane.valid[t:b,l:r]]=255
            elif (all_targeted and idx in plane.caption_components and target_boxes
                  and int(np.count_nonzero(component&letters))>=local_area*.80
                  and ch<=max(old_h*1.35,8) and cw<=max(old_h*1.65,8)):
                # An OCR lookalike or shadow can leave one terminal glyph
                # absent from a colour cluster. A small isolated caption
                # component within the full lexical geometry still belongs
                # to the old word.
                isolated[component&letters&plane.valid[t:b,l:r]]=255
            elif hit>=max(2,area*.18) and covered>.80 and area<=solid.size*.60 and not (
                    cw>solid.shape[1]*.92 and ch>solid.shape[0]*.85):
                isolated[component]=255
            else:
                # Large connected artwork extends beyond the word crop.
                # Keep its original opacity; isolated letter removal may
                # never turn a shoe, face or illustration transparent.
                retained_art|=component
        if isolated.any():
            isolated=cv2.dilate(isolated,np.ones((3,3),np.uint8))
            isolated[retained_art]=0
            removal=np.maximum(removal,isolated)
    warped=plane.warp(np.asarray(current.convert('RGBA')))
    patch=warped[t:b,l:r].copy()
    rgb=cv2.inpaint(patch[:,:,:3].copy(),removal,3,cv2.INPAINT_TELEA)
    # Complex photographic backgrounds benefit from the existing local
    # reconstruction model. Run it on the original image with surrounding
    # context, then copy only the verified glyph removal mask back.
    textured=patch[:,:,:3][removal==0]
    weights=Path.home()/'.cache'/'torch'/'hub'/'checkpoints'/'big-lama.pt'
    if (len(textured)>40 and patch[:,:,3].min()>245 and old_h>=36 and style['score']<.83
            and float(np.mean(np.std(textured.astype(np.float32),axis=0)))>40
            and float(np.mean(removal>0))>.18 and weights.is_file()):
        key=(l,t,r,b,removal.tobytes())
        if key not in plane.background_cache:
            from rewrite_render import _reconstruct_region
            whole=np.zeros((plane.height,plane.width),np.uint8)
            whole[t:b,l:r]=removal
            sh,sw=plane.source.shape[:2]
            mapped=cv2.warpPerspective(whole,plane.inverse,(sw,sh),flags=cv2.INTER_NEAREST)>0
            yy,xx=np.where(mapped)
            restored=None
            if len(xx):
                bounds=(int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1))
                x1,y1,x2,y2=bounds
                region=_reconstruct_region(Image.fromarray(plane.source),bounds,max(32,old_h*2),
                                           mapped[y1:y2,x1:x2])
                if region is not None:
                    canvas=plane.source.copy()
                    canvas[y1:y2,x1:x2]=np.asarray(region)
                    restored=plane.warp(canvas)[t:b,l:r,:3].copy()
            plane.background_cache[key]=restored
        restored=plane.background_cache[key]
        if restored is not None:rgb[removal>0]=restored[removal>0]
    alpha=patch[:,:,3].copy()
    if alpha.min()!=255:
        premultiplied=np.round(patch[:,:,:3].astype(np.float32)*(alpha[:,:,None]/255.)).astype(np.uint8)
        premultiplied=cv2.inpaint(premultiplied,removal,3,cv2.INPAINT_TELEA)
        alpha=cv2.inpaint(alpha,removal,3,cv2.INPAINT_TELEA)
        alpha[isolated>0]=0
        alpha[retained_art]=patch[:,:,3][retained_art]
        rgb=np.round(np.clip(np.divide(premultiplied.astype(np.float32)*255,alpha[:,:,None],
            out=np.zeros_like(premultiplied,dtype=np.float32),where=alpha[:,:,None]>0),0,255)).astype(np.uint8)
    # Measure natural width from the original full words, not letter count.
    old_template=tight(glyph_mask(style['font'],plane.line['text'][start:end]))
    new_template=tight(glyph_mask(style['font'],replacement))
    if not new_template or not old_template:
        return None
    old_shape,new_shape=old_template[0],new_template[0]
    if style.get('shear'):
        old_shape=_shear(old_shape,style['shear'])
        new_shape=_shear(new_shape,style['shear'])
    scale=layout['scale'] if layout else old_h/max(1,old_shape.shape[0])
    # The source glyph calibration is independent of a text/artwork
    # connected component. Bound exceptional scale estimates to the actual
    # height of the old word instead of expanding into the next line.
    scale=min(scale,old_h/max(1,old_shape.shape[0])*1.10)
    natural=old_w*new_shape.shape[1]/max(1,old_shape.shape[1])
    stroke=style['stroke']
    # The complete row is one typographic unit. Its measured source width
    # and point size determine the new line's natural proportions. Longer
    # phrases first use the detector padding and then scale both axes
    # together; the same inter-letter spacing and weight apply to all words.
    margin=min(plane.pad,max(2,round(old_h*.12))) if whole_row else 0
    left_limit=max(0,lx-margin)
    right_limit=min(r-l,rx+margin)
    available=max(3,right_limit-left_limit)
    fit_scale=min(1.,available/max(1,natural)) if whole_row else 1.
    initial_height=new_shape.shape[0]*scale
    if whole_row:
        fit_scale=min(fit_scale,(b-t)/max(1,initial_height))
    target_w=max(3,min(available,round(natural*fit_scale)))
    target_h=max(1,min(b-t,round(initial_height*fit_scale)))
    if whole_row:
        stroke=_scaled_outline_width(style['stroke'],fit_scale)
    # Center the new row in the old ink area. Keep the original baseline
    # when no reduction is needed; uniform scaling keeps the glyph aspect.
    x=max(left_limit,min(right_limit-target_w,round((lx+rx-target_w)/2)))
    baseline=layout['baseline']-t if layout else by-old_bbox[3]*scale
    effective_scale=scale*fit_scale
    y=max(0,min(b-t-target_h,round(baseline+new_bbox[1]*effective_scale)))
    valid_rows=np.where(np.mean(plane.valid[t:b,l+x:l+x+target_w],axis=1)>.96)[0]
    if len(valid_rows):
        row_height=int(valid_rows[-1]-valid_rows[0]+1)
        if whole_row and row_height<target_h:
            uniform=row_height/max(1,target_h)
            target_w=max(3,round(target_w*uniform))
            target_h=row_height
            fit_scale*=uniform
            effective_scale*=uniform
            stroke=_scaled_outline_width(style['stroke'],fit_scale)
            x=max(left_limit,min(right_limit-target_w,round((lx+rx-target_w)/2)))
        else:
            target_h=max(1,min(target_h,row_height))
        y=max(int(valid_rows[0]),min(y,max(int(valid_rows[0]),int(valid_rows[-1])+1-target_h)))
    target_h=max(1,min(target_h,b-t-y))
    if target_h<4:
        return None
    template=cv2.resize(new_shape,(target_w,target_h),interpolation=cv2.INTER_AREA)
    weight_delta=style.get('weight_delta_em',0.)*effective_scale
    layer=np.zeros(core.shape,dtype=np.uint8)
    layer[y:y+target_h,x:x+target_w]=template
    if abs(weight_delta)>=1/6:
        layer=_adjust_weight(layer,weight_delta)
    outline=np.zeros_like(layer)
    if stroke and style['outline']:
        kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*stroke+1,2*stroke+1))
        outline=cv2.dilate(layer,kernel)
    restored=np.dstack((rgb,alpha))
    image=Image.fromarray(restored,'RGBA')
    for mask,color in ((outline,style['outline']), (layer,style['fill'])):
        if color is None or not mask.any():
            continue
        paint=Image.new('RGBA',image.size,(*color,255))
        paint.putalpha(Image.fromarray(mask))
        image=Image.alpha_composite(image,paint)
    warped[t:b,l:r]=np.asarray(image)
    edits=np.zeros((plane.height,plane.width),np.uint8)
    edits[t:b,l:r]=np.maximum(removal,np.maximum(outline,layer))
    proposed,changed=plane.commit(current,warped,edits)
    if changed is None:
        return None
    evidence={key:style[key] for key in ('font','score','stretch','fill','stroke','outline','ranking','shear','layout','boldness')}
    evidence.update(box=changed,method='line_style_glyph_fit',width_ratio=round(target_w/max(1,natural),3),
                    whole_row=whole_row,fit_scale=round(fit_scale,3),rendered_stroke=stroke,
                    weight_delta_px=round(weight_delta,3),weight_references=style.get('weight_references',0))
    evidence['plane_span']=[int(l),int(t),int(r),int(b)]
    evidence['plane_new_ink']=[int(l+x),int(t+y),int(l+x+target_w),int(t+y+target_h)]
    return proposed,evidence

