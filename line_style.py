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
    def __init__(self, source, line, neighbours=(), horizontal_padding=(0, 0), *, clip_adjacent_rows=True):
        self.source = np.asarray(source.convert('RGBA'))
        self.line = line
        self.neighbours = tuple(neighbours)
        self.horizontal_padding = tuple(map(int, horizontal_padding))
        polygon = np.asarray(line['polygon'], dtype=np.float32)
        if polygon.shape != (4,2):
            l,t,r,b = line['box']
            polygon = np.float32([[l,t],[r,t],[r,b],[l,b]])
        width = max(4, round(max(np.linalg.norm(polygon[1]-polygon[0]), np.linalg.norm(polygon[2]-polygon[3]))))
        height = max(4, round(max(np.linalg.norm(polygon[3]-polygon[0]), np.linalg.norm(polygon[2]-polygon[1]))))
        self.pad = max(3, min(12, round(height*.12)))
        p = self.pad
        extra_left,extra_right=self.horizontal_padding
        self.base_left=extra_left
        self.base_right=extra_left+width+2*p
        self.width,self.height=width+2*p+extra_left+extra_right,height+2*p
        origin=p+extra_left
        destination=np.float32([[origin,p],[origin+width-1,p],
                                [origin+width-1,p+height-1],[origin,p+height-1]])
        self.matrix = cv2.getPerspectiveTransform(polygon, destination)
        self.inverse = cv2.getPerspectiveTransform(destination, polygon)
        self.original = self.warp(self.source)
        self.valid=cv2.warpPerspective(np.ones(self.source.shape[:2],np.uint8),self.matrix,
                                       (self.width,self.height),flags=cv2.INTER_NEAREST)>0
        # Detector boxes may overlap for tightly stacked labels. Separate
        # their actual lanes at the midpoint of the two line centres.
        centre=self.height/2
        lane=np.ones((self.height,self.width),np.uint8)
        for neighbour in self.neighbours:
            if neighbour is line:continue
            x1,y1,x2,y2=neighbour['box']
            other_polygon=neighbour.get('polygon')
            if other_polygon is None or len(other_polygon)!=4:
                other_polygon=[[x1,y1],[x2,y1],[x2,y2],[x1,y2]]
            converted=cv2.perspectiveTransform(np.float32([other_polygon]),self.matrix)[0]
            if not clip_adjacent_rows:
                # Censorship must cover the detected line, even when a
                # neighbouring timestamp or caption crosses its lower edge.
                # Reserve the neighbour only in the added padding, where
                # there is no evidence for the original target glyphs.
                protected=np.zeros_like(lane)
                cv2.fillPoly(protected,[np.round(converted).astype(np.int32)],255)
                protected[p:p+height,origin:origin+width]=0
                lane[protected>0]=0
                continue
            if extra_left or extra_right:
                # Reserve other recognized text even when the new horizontal
                # strip reaches a separate caption at the same height.
                protected=np.zeros_like(lane)
                cv2.fillPoly(protected,[np.round(converted).astype(np.int32)],255)
                protected=cv2.dilate(protected,np.ones((5,5),np.uint8))
                protected[:,self.base_left:self.base_right]=0
                lane[protected>0]=0
            low=converted.min(axis=0);high=converted.max(axis=0)
            common=max(0,min(self.base_right,high[0])-max(self.base_left,low[0]))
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
        left = min((b[0] for b in selected), default=self.base_left+self.pad)
        right = max((b[2] for b in selected), default=self.base_right-self.pad)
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


def _outline_legacy(plane, mask, ink_color):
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



def _outline_radial(plane, mask, ink_color):
    """Measure an outline as a repeated radial colour band around glyph ink."""
    rgba = plane.original
    rgb = rgba[:,:,:3].astype(np.int16)
    alpha = rgba[:,:,3]
    valid = plane.valid
    ink = (mask>0)&valid
    if not ink.any():
        return 0,None
    # The palette mask can contain blended edge pixels. A core colour mask
    # provides a more faithful place to measure the start of the stroke.
    color = np.asarray(ink_color)
    fill_delta = np.linalg.norm(rgb-color,axis=2)
    refined = ink & (fill_delta < 52)
    if refined.sum() >= .65*ink.sum() and refined.sum()>=8 and np.any(refined,axis=0).sum()>=.88*np.any(ink,axis=0).sum():
        ink = refined
    height = max(5,int(np.ptp(np.where(ink)[0])+1))
    radius = max(2,min(12,round(height*.16)))
    distance = cv2.distanceTransform((~ink).astype(np.uint8),cv2.DIST_L2,5)
    ring = (distance>0)&(distance<=radius+.5)&valid&(alpha>125)
    if not ring.any():
        return 0,None
    samples = rgb[ring]
    candidates = []
    # Narrow palette modes avoid choosing a median between fill antialiasing,
    # genuine stroke and picture colours.
    q = samples//16
    packed=q[:,0]*256+q[:,1]*16+q[:,2]
    keys,counts=np.unique(packed,return_counts=True)
    for code in keys[np.argsort(counts)[-10:]]:
        group=samples[packed==code]
        if len(group)<4:
            continue
        mode=np.median(group,axis=0)
        close=samples[np.linalg.norm(samples-mode,axis=1)<30]
        candidates.append(np.median(close,axis=0))
    for selector in (samples.max(axis=1)<100,samples.min(axis=1)>170):
        if selector.sum()>=max(4,len(samples)*.08):
            candidates.append(np.median(samples[selector],axis=0))
    candidates.append(np.median(samples,axis=0))
    annuli=[(distance>width-.5)&(distance<=width+.5)&valid for width in range(1,radius+1)]
    far=(distance>radius+.5)&(distance<=radius+max(3,radius)+.5)&valid
    transparent = float(np.mean(alpha[valid]<100))>.12
    best=None
    for other in candidates:
        contrast=float(np.linalg.norm(other-color))
        if contrast<55:
            continue
        tolerance=max(24,min(64,contrast*.37))
        match=(np.linalg.norm(rgb-other,axis=2)<tolerance)&(alpha>125)
        shares=np.array([float(np.mean(match[band])) if band.any() else 0. for band in annuli])
        peak=float(shares[:min(4,len(shares))].max())
        far_share=float(np.mean(match[far])) if far.any() else 0.
        if peak<.27 or peak<far_share+.13:
            continue
        # A real contour must form a near-to-far transition for many letters.
        # Transparent pixels count as absence of the contour even when the
        # remainder of the image contains identically coloured artwork.
        threshold=max(.16,far_share+.08,peak*.45)
        supported=[]
        for i,share in enumerate(shares,1):
            if share>=threshold:
                supported.append(i)
            elif supported or i>2:
                break
        if not supported:
            continue
        width=max(supported)
        near=(distance>0)&(distance<=width+.5)&valid
        outside=(distance>width+1)&(distance<=width+max(3,width+1)+.5)&valid
        local=[]
        local_gain=[]
        for char,(l,t,r,b) in plane.char_boxes:
            if not char['text'].isalpha() or char.get('confidence',0)<.5:
                continue
            x1,y1=max(0,l-radius),max(0,t-radius)
            x2,y2=min(plane.width,r+radius),min(plane.height,b+radius)
            nr=near[y1:y2,x1:x2]; fr=outside[y1:y2,x1:x2]
            if nr.sum()<6:
                continue
            near_ch=float(np.mean(match[y1:y2,x1:x2][nr]))
            local.append(near_ch)
            if fr.sum()>=6:
                local_gain.append(near_ch-float(np.mean(match[y1:y2,x1:x2][fr])))
        if len(local)>=4 and (np.median(local)<.25 or np.mean(np.asarray(local)>.20)<.60):
            continue
        # Opaque pictures require separation from neighbouring background;
        # alpha silhouettes have independent contour evidence.
        if not transparent and len(local_gain)>=3 and np.median(local_gain)<.10:
            continue
        mid=float(np.mean(match[near]))
        beyond=float(np.mean(match[outside])) if outside.any() else far_share
        if mid-beyond<(.10 if transparent else .13):
            continue
        score=(.6*(peak-far_share)+.4*(mid-beyond))*min(1.6,contrast/130.)
        if best is None or score>best[0]:
            best=(score,width,tuple(map(int,other)))
    return (best[1],best[2]) if best else (0,None)

def _outline_local_support(plane, ink, color, width, distance):
    rgb=plane.original[:,:,:3].astype(np.int16)
    alpha=plane.original[:,:,3]
    match=(np.linalg.norm(rgb-np.asarray(color),axis=2)<55)&(alpha>130)
    near=(distance>0)&(distance<=width+.5)&plane.valid
    far=(distance>width+1)&(distance<=width+max(3,width+1)+.5)&plane.valid
    gain=[]
    for char,(l,t,r,b) in plane.char_boxes:
        if not char['text'].isalpha() or char.get('confidence',0)<.5:
            continue
        pad=max(3,width+2)
        x1,y1=max(0,l-pad),max(0,t-pad)
        x2,y2=min(plane.width,r+pad),min(plane.height,b+pad)
        n,f=near[y1:y2,x1:x2],far[y1:y2,x1:x2]
        if n.sum()<5 or f.sum()<6:
            continue
        m=match[y1:y2,x1:x2]
        gain.append(float(m[n].mean()-m[f].mean()))
    return (float(np.median(gain)) if gain else 0.,len(gain))

def _outline_refined_color(plane, ink, color, width, ink_color, distance):
    # Recover a saturated core from observed contour pixels, without
    # manufacturing an RGB value absent from the source image.
    rgb=plane.original[:,:,:3].astype(np.float32)
    alpha=plane.original[:,:,3]
    near=(distance>0)&(distance<=width+.5)&plane.valid&(alpha>160)
    chosen=np.asarray(color,dtype=np.float32)
    fill=np.asarray(ink_color,dtype=np.float32)
    close=near&(np.linalg.norm(rgb-chosen,axis=2)<83)
    samples=rgb[close]
    if len(samples)<18:
        return color
    # The outer edge antialias tends to blend the contour into either
    # fill or background. Prefer a robust high-contrast portion of the
    # local stroke band, rather than a single extreme pixel.
    contrast=np.linalg.norm(samples-fill,axis=1)
    core=samples[contrast>=np.quantile(contrast,.70)]
    if len(core)<6:
        return color
    refined=np.median(core,axis=0)
    if np.linalg.norm(refined-chosen)>65:
        return color
    # Reject isolated palette extremes: require repeated support in the
    # actual stroke band of several characters where available.
    stable=(np.linalg.norm(rgb-refined,axis=2)<40)&(alpha>130)
    local=[]
    for char,(l,t,r,b) in plane.char_boxes:
        if not char['text'].isalpha() or char.get('confidence',0)<.5:
            continue
        x1,y1=max(0,l-width),max(0,t-width)
        x2,y2=min(plane.width,r+width),min(plane.height,b+width)
        region=near[y1:y2,x1:x2]
        if region.sum()>=5:
            local.append(float(np.mean(stable[y1:y2,x1:x2][region])))
    if len(local)>=4 and (np.median(local)<.10 or np.mean(np.asarray(local)>.07)<.55):
        return color
    return tuple(map(int,refined))

def _outline(plane, mask, ink_color):
    # Keep the existing high-confidence contour geometry; radial evidence
    # recovers an otherwise invisible alpha outline or vetoes an opaque
    # photo patch that has no repeated near-to-far transition.
    base_width,base_color=_outline_legacy(plane,mask,ink_color)
    proposed_width,proposed_color=_outline_radial(plane,mask,ink_color)
    ink=(mask>0)&plane.valid
    if not ink.any():
        return 0,None
    distance=cv2.distanceTransform((~ink).astype(np.uint8),cv2.DIST_L2,5)
    transparent=float(np.mean(plane.original[:,:,3][plane.valid]<100))>.12
    if base_width:
        if not proposed_width and not transparent:
            gain,count=_outline_local_support(plane,ink,base_color,base_width,distance)
            if count>=3 and gain<.09:
                return 0,None
        if proposed_width and not transparent and np.linalg.norm(np.asarray(base_color)-np.asarray(proposed_color))<65 and abs(proposed_width-base_width)>=2:
            old_gain,old_n=_outline_local_support(plane,ink,base_color,base_width,distance)
            new_gain,new_n=_outline_local_support(plane,ink,proposed_color,proposed_width,distance)
            if min(old_n,new_n)>=3 and new_gain>old_gain+.10:
                base_width,base_color=proposed_width,proposed_color
        # Thick outlines need not be reinforced merely because the fill
        # was blurred by the source encoding; preserve width in agreement.
        width,color=base_width,base_color
    elif proposed_width:
        gain,count=_outline_local_support(plane,ink,proposed_color,proposed_width,distance)
        if transparent:
            # Thin transparent borders are frequently represented by a
            # 1–2px blended band. Keep radius from expanding into halo.
            width,color=proposed_width,proposed_color
            if width==2 and float(np.mean(plane.original[:,:,3][distance>width+1]<100))>.5:
                width=1
        elif count>=4 and gain>.22 and np.linalg.norm(np.asarray(ink_color)-np.asarray(proposed_color))>=115:
            width,color=proposed_width,proposed_color
        else:
            return 0,None
    else:
        return 0,None
    return width,_outline_refined_color(plane,ink,color,width,ink_color,distance)


def _soft_shadow(plane, mask, fill, width, color):
    """Distinguish a diffuse dark halo from a flat, opaque stroke."""
    if width < 4 or color is None or min(fill) < 205 or not 50 < np.mean(color) < 165:
        return False
    ink=mask>0
    distance=cv2.distanceTransform((~ink).astype(np.uint8),cv2.DIST_L2,5)
    valid=plane.valid & (plane.original[:,:,3]>235)
    gray=cv2.cvtColor(plane.original[:,:,:3],cv2.COLOR_RGB2GRAY)
    # A hard outline stays nearly flat until its outer edge, a shadow
    # fades progressively within the measured radius.
    profile=[]
    for r in range(2,width+1):
        band=gray[valid & (distance>r-.6) & (distance<=r+.4)]
        if len(band)<20:return False
        profile.append(float(np.median(band)))
    steps=np.diff(profile)
    return bool(profile[-1]-profile[0]>18 and np.min(steps)>=-5
                and np.max(steps)<.74*(profile[-1]-profile[0]))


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


def _repeated_glyph_band(plane, mask):
    """Exclude caption-coloured artwork when independent glyphs share a baseline.

    Transparent illustrations can include white hands, eyes, or outlines touching
    a caption. A detector rectangle covers their pixels as well. Tight agreement
    of several separate glyph components is stronger evidence of the text band
    than the vertical extent of every similarly coloured pixel.
    """
    if plane.alpha_labels is None or sum(c.isalpha() for c in plane.line['text'])<5:
        return mask
    count,labels,stats,_=cv2.connectedComponentsWithStats(mask,8)
    if count<6:
        return mask
    glyphs=[(i,x,y,w,h,area) for i,(x,y,w,h,area) in enumerate(stats[1:],1)
            if h>=max(8,plane.height*.27) and area>=max(10,h*h*.10)]
    best=[]
    for _,_,top,_,height,_ in glyphs:
        group=[row for row in glyphs if abs(row[2]-top)<=max(2,height*.10)
               and abs(row[2]+row[4]-top-height)<=max(2,height*.12)]
        if len(group)>len(best):
            best=group
    letters=sum(c.isalpha() for c in plane.line['text'])
    if len(best)<max(4,math.ceil(letters*.60)):
        return mask
    top=round(float(np.median([row[2] for row in best])))
    bottom=round(float(np.median([row[2]+row[4] for row in best])))
    height=bottom-top
    if height<8 or top<height*.22:
        return mask
    above=mask[:max(0,top-round(height*.24))]
    if np.count_nonzero(above)<max(12,np.count_nonzero(mask)*.035):
        return mask
    # Keep detached diacritics on the relevant recognized character, as well
    # as punctuation near the baseline. Do not copy entire artwork components
    # extending into the area from above.
    accent_boxes=[box for char,box in plane.char_boxes if char['text'].casefold() in ('й','ё')]
    cleaned=mask.copy()
    top_limit=max(0,top-round(height*.12))
    bottom_limit=min(mask.shape[0],bottom+round(height*.16))
    for i,(x,y,w,h,area) in enumerate(stats[1:],1):
        component=labels==i
        if y>=top_limit and y+h<=bottom_limit:
            continue
        accent=(y+h<=top+round(height*.09) and y>=top-round(height*.34)
                and h<=height*.30 and w<=height*.72
                and any(max(0,min(x+w,r)-max(x,l))>=w*.55 for l,_,r,_ in accent_boxes))
        if accent:
            continue
        if y<top_limit and y+h<bottom-round(height*.17):
            cleaned[component]=0
        else:
            outside=component.copy()
            outside[top_limit:bottom_limit]=False
            cleaned[outside]=0
    if np.count_nonzero(cleaned)<np.count_nonzero(mask)*.55:
        return mask
    excluded=(mask>0)&(cleaned==0)
    # Only remove a matching-colour component when it belongs to artwork
    # beyond the detected caption zones. Isolated caption alpha components
    # may contain ascenders, diacritics and ordinary glyph fragments.
    artwork=(plane.alpha_labels>0)&~np.isin(plane.alpha_labels,list(plane.caption_components))
    excluded_count=np.count_nonzero(excluded)
    if not excluded_count or np.count_nonzero(excluded&artwork)<.80*excluded_count:
        return mask
    cleaned[excluded&~artwork]=mask[excluded&~artwork]
    return cleaned

# Extra display faces are consulted only when source ink shows a relevant
# texture or a weak match to the ordinary catalogue.
_BRUSH_FONTS=('MisterBrush.ttf','CorrectionBrush.ttf')
_DISTRESSED_FONTS=('RubikDistressed-Regular.ttf','RubikDirt-Regular.ttf','RubikWetPaint-Regular.ttf')
_EXTRA_HANDWRITING=('Pangolin-Regular.ttf','AmaticSC-Bold.ttf','AmaticSC-Regular.ttf')
_EXTRA_FONTS=frozenset(_BRUSH_FONTS+_DISTRESSED_FONTS+_EXTRA_HANDWRITING)


def _ink_profile(mask):
    data=tight(mask)
    if data is None or min(data[0].shape)<3:
        return None
    crop=data[0]
    width=max(3,round(crop.shape[1]*96/crop.shape[0]))
    binary=np.pad((cv2.resize(crop,(width,96),interpolation=cv2.INTER_AREA)>110).astype(np.uint8),7)
    area=np.count_nonzero(binary)
    if not area:
        return None
    distances=cv2.distanceTransform(binary,cv2.DIST_L2,5)
    roughness=[]
    for size in (3,5):
        kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(size,size))
        opened=cv2.morphologyEx(binary,cv2.MORPH_OPEN,kernel)
        closed=cv2.morphologyEx(binary,cv2.MORPH_CLOSE,kernel)
        roughness.append(float((np.count_nonzero(opened!=binary)+np.count_nonzero(closed!=binary))/area))
    return {'radius':float(np.quantile(distances[distances>0],.70)),
            'fine':roughness[0],'coarse':roughness[1]}


def _calligraphic_face(mask, text, catalog):
    """Match a long, thin capital swash independently of unreliable CTC cells."""
    if not text[:1].isupper() or not any(c.islower() for c in text):
        return None

    def traits(ink):
        data=tight(ink)
        if not data:return None
        crop=data[0]
        h,w=crop.shape
        top=crop[:max(1,round(h*.15)),:max(1,round(w*.38))]>110
        profile=_ink_profile(crop)
        return (np.count_nonzero(top.any(0))/h,float(top.mean()),profile['radius']) if profile else None

    source=traits(mask)
    if source is None or source[0]<.70 or source[1]>.35 or source[2]>3.5:
        return None
    distances=[]
    for name in ('GreatVibes-Regular.ttf','MarckScript-Regular.ttf','BadScript-Regular.ttf',
                 'CormorantInfant-Italic:400','Lobster-Regular.ttf','Caveat:400'):
        if name not in catalog:continue
        candidate=traits(glyph_mask(name,text))
        if candidate:
            delta=abs(source[0]-candidate[0])+abs(source[1]-candidate[1])+.025*abs(source[2]-candidate[2])
            distances.append((delta,name))
    if not distances:return None
    distance,name=min(distances)
    return (name,1.-distance) if distance<.25 else None


def _specialized_style(plane,choices,cached,catalog):
    """Use measured edge texture and stroke width, not just filled silhouettes."""
    score,font,name,_,mask=choices[0]
    if plane.alpha_labels is None or len(plane.line['text'])<3 or score>=.86:
        return choices,'standard',None
    observed,crop,adjustment=cached[name]
    if crop.shape[0]<42 or _glyph_coverage(plane,mask)<.75:
        return choices,'standard',None
    ink=_ink_profile(crop)
    if ink is None:
        return choices,'standard',None
    alpha=plane.original[:,:,3]
    if float(np.mean(alpha<24))<.08:
        return choices,'standard',ink
    kind='standard'
    if ink['fine']>=.019 and ink['coarse']>=.060 and ink['radius']>=3.3:
        kind='distressed' if ink['fine']>=.070 else 'brush'
        pool=_DISTRESSED_FONTS if kind=='distressed' else _BRUSH_FONTS
    elif score<.80 and ink['radius']<=3.35:
        kind='thin_stroke'
        pool=tuple(dict.fromkeys(_EXTRA_HANDWRITING+tuple(
            face_name for face_name in catalog
            if any(k in face_name.casefold() for k in ('neucha','caveat','badscript','balsamiq','comic','segoesc','segoepr')))))
    else:
        return choices,kind,ink
    ranked=[]
    for candidate in pool:
        if candidate not in catalog:
            continue
        shape,stretch=_rank(plane,mask,observed,candidate,crop)
        raw=shape+adjustment
        if raw<max(.48,score-.16):
            continue
        template=_line_template(candidate,plane.line['text'])
        if template is None:
            continue
        candidate_ink=_ink_profile(cv2.resize(template,(crop.shape[1],crop.shape[0]),interpolation=cv2.INTER_AREA))
        if candidate_ink is None:
            continue
        # Discrepancies in thickness are visible even when the letter shape
        # score alone favours a geometric face. The source scale is fixed.
        penalty=.055*abs(candidate_ink['radius']-ink['radius'])
        penalty+=.35*abs(candidate_ink['coarse']-ink['coarse'])
        ranked.append((raw-penalty,(raw,candidate,name,stretch,mask)))
    if not ranked:
        return choices,'standard',ink
    ranked.sort(key=lambda item:item[0],reverse=True)
    selected=ranked[0][1]
    if kind=='thin_stroke':
        old_template=_line_template(font,plane.line['text'])
        if old_template is not None:
            old_ink=_ink_profile(cv2.resize(old_template,(crop.shape[1],crop.shape[0]),interpolation=cv2.INTER_AREA))
            if old_ink is not None:
                old_score=score-.055*abs(old_ink['radius']-ink['radius'])-.35*abs(old_ink['coarse']-ink['coarse'])
                if ranked[0][0]<old_score+.015:
                    return choices,'standard',ink
    ordered=[row for _,row in ranked]
    used={(row[1],row[2]) for row in ordered}
    return ordered+[row for row in choices if (row[1],row[2]) not in used],kind,ink


def _match_specialized_weight(layer, source):
    """Match the visible stroke after final horizontal fitting."""
    original=_ink_profile(source)
    rendered=_ink_profile(layer)
    data=tight(layer)
    if original is None or rendered is None or data is None:
        return layer,0.
    error=original['radius']-rendered['radius']
    height=data[0].shape[0]
    if abs(error)<.55 or height<24:
        return layer,0.
    delta=float(np.clip(error*height/96.,-height*.025,height*.035))
    changed=_adjust_weight(layer,delta)
    profile=_ink_profile(changed)
    if profile is None or abs(original['radius']-profile['radius'])>=abs(error)-.15:
        return layer,0.
    old_binary=(layer>110).astype(np.uint8)
    new_binary=(changed>110).astype(np.uint8)
    old_area=np.count_nonzero(old_binary)
    new_area=np.count_nonzero(new_binary)
    count,_=cv2.connectedComponents(old_binary,8)
    next_count,_=cv2.connectedComponents(new_binary,8)
    if not .75*old_area<=new_area<=1.40*old_area or next_count-1<.85*(count-1):
        return layer,0.
    return changed,delta


def _brush_texture(layer,source_ink,text):
    """Add bounded irregularity to the new brush edge; no old glyph pixels copied."""
    if source_ink is None:
        return layer
    ink=_ink_profile(layer)
    if ink is None or ink['fine']>=source_ink['fine']*.85:
        return layer
    data=tight(layer)
    if data is None or data[0].shape[0]<45:
        return layer
    height=data[0].shape[0]
    binary=(layer>110).astype(np.uint8)
    inside=cv2.distanceTransform(np.pad(binary,3),cv2.DIST_L2,5)[3:-3,3:-3]
    outside=cv2.distanceTransform(np.pad(1-binary,3,constant_values=1),cv2.DIST_L2,5)[3:-3,3:-3]
    signed=inside-outside
    seed=sum((i+1)*ord(c) for i,c in enumerate(text))%2**32
    rng=np.random.default_rng(seed)
    scale=max(1.,height/96.)
    rough=np.clip(source_ink['fine']-ink['fine'],0,.10)
    amplitude=min(3.2,scale*(1.+rough*32))
    noise=rng.normal(0,1,size=layer.shape).astype(np.float32)
    sigma=max(.35,.52*scale)
    noise=cv2.GaussianBlur(noise,(0,0),sigma)
    sd=float(noise.std())
    if sd<1e-6:
        return layer
    edge=np.abs(signed)<amplitude*2
    changed=layer.copy()
    perturbed=np.clip((signed+noise/sd*amplitude+.5)*255,0,255).astype(np.uint8)
    changed[edge]=perturbed[edge]
    new=(changed>110)
    old=binary>0
    overlap=np.count_nonzero(new&old)/max(1,np.count_nonzero(new|old))
    if overlap<.90 or np.count_nonzero(new)<.92*np.count_nonzero(old):
        return layer
    return changed

def _side_art_bounds(plane, mask):
    """Keep isolated artwork outside the confirmed handwritten glyph lane."""
    boxes=[box for char,box in plane.char_boxes if char['text'].strip()]
    if plane.alpha_labels is None or len(boxes)<4:
        return mask,None
    left=min(box[0] for box in boxes)
    right=max(box[2] for box in boxes)
    gap=max(4,round(plane.height*.09))
    safety=max(3,round(plane.height*.035))
    _,_,stats,_=cv2.connectedComponentsWithStats(mask,8)
    l,r=0,plane.width
    for x,y,w,h,area in stats[1:]:
        if area<max(8,plane.height*.15) or h<gap*.65:
            continue
        if x+w<left-gap:
            l=max(l,int(x+w+safety))
        elif x>right+gap:
            r=min(r,int(x-safety))
    if l==0 and r==plane.width:
        return mask,None
    limited=mask.copy()
    limited[:,:l]=0
    limited[:,r:]=0
    if np.count_nonzero(limited)<.90*np.count_nonzero(mask):
        return mask,None
    return limited,(l,r)


def infer_style(plane, preferred=None, reference_fill=None, reuse=None):
    complete_catalog=fonts()
    catalog={name:value for name,value in complete_catalog.items() if name not in _EXTRA_FONTS}
    if reuse is not None:
        name=reuse.get('font')
        if name not in complete_catalog:return None
        catalog={name:complete_catalog[name]}
    if not catalog:
        return None
    choices=[]
    cached={}
    input_pixels=plane.original.copy()
    input_pixels[~plane.valid,3]=0
    candidates=_ink_candidates(input_pixels)
    front=plane.line.get('front_ink')
    if front:
        rgb=input_pixels[:,:,:3].astype(np.int16)
        candidate=(rgb[:,:,0]>front['red'])&(rgb[:,:,1]>front['green'])&(
            rgb[:,:,0]-rgb[:,:,2]>front['chroma'])&(input_pixels[:,:,3]>100)
        l,t,r,b=front['box']
        corners=cv2.perspectiveTransform(np.float32([[[l,t],[r,t],[r,b],[l,b]]]),plane.matrix)[0]
        inside=np.zeros(candidate.shape,np.uint8)
        cv2.fillPoly(inside,[np.round(corners).astype(np.int32)],255)
        candidate&=inside>0
        if .006<=np.mean(candidate)<=.65:
            candidates=[('confirmed_front',candidate.astype(np.uint8)*255)]
    # Local morphological contrast recovers thin text on changing photographic
    # backgrounds, including a clipped caption at the image boundary.
    # Only a strong shape match can outrank ordinary palette candidates.
    if not front and np.mean(input_pixels[:,:,3]>100)>.65:
        grey=cv2.cvtColor(input_pixels[:,:,:3],cv2.COLOR_RGB2GRAY)
        diameter=max(7,min(41,round(plane.height*.27)|1))
        kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(diameter,diameter))
        for name,operation,polarity in (('dark_local',cv2.MORPH_BLACKHAT,grey<100),
                                        ('light_local',cv2.MORPH_TOPHAT,grey>185)):
            contrast=cv2.morphologyEx(grey,operation,kernel)
            candidate=(contrast>35)&polarity&(input_pixels[:,:,3]>100)
            _,labels,stats,_=cv2.connectedComponentsWithStats(candidate.astype(np.uint8),8)
            for index,(x,y,w,h,area) in enumerate(stats[1:],1):
                density=area/max(1,w*h)
                if area>candidate.size*.10 or (area>candidate.size*.035 and density>.67 and h>plane.height*.78):
                    candidate[labels==index]=False
            amount=float(np.mean(candidate))
            if .018<=amount<=.38:
                candidates.append((name,candidate.astype(np.uint8)*255))
    topology=_ink_topology([(name,mask) for name,mask in candidates if not name.endswith('_local')],input_pixels)
    for name, mask in candidates:
        if name.endswith('_local') and choices and max(c[0] for c in choices)>=.90:continue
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
        local_catalog=catalog
        if name.endswith('_local') and choices:
            initial=max(choices,key=lambda item:item[0])
            initial_fill=np.median(plane.original[:,:,:3][initial[-1]>0],axis=0)
            # Luminance-based segmentation is meant to recover black/white
            # ink over photos. With colored lettering it can mix the border
            # into the fill; keep the independently ranked original family.
            if np.ptp(initial_fill)>55:local_catalog={initial[1]:catalog[initial[1]]}
        for font in local_catalog:
            score,stretch=_rank(plane,mask,observations,font,crop,include_words=False)
            coarse.append((score,font,stretch))
        shortlist=sorted(coarse,reverse=True)[:12]
        if preferred and preferred in local_catalog and all(f!=preferred for _,f,_ in shortlist):
            shortlist.append(next(row for row in coarse if row[1]==preferred))
        for _,font,_ in shortlist:
            score,stretch=_rank(plane,mask,observations,font,crop)
            choices.append((score-penalty+contrast_bonus,font,name,stretch,mask))
    if not choices:
        return None
    choices.sort(key=lambda c:c[0], reverse=True)
    texture_kind='standard'
    source_ink=None
    if reuse is None and not front:
        choices,texture_kind,source_ink=_specialized_style(plane,choices,cached,complete_catalog)
    elif reuse is not None:
        texture_kind=reuse.get('texture_kind','standard')
        source_ink=_ink_profile(choices[0][-1]) if texture_kind!='standard' else None
    score,font,_,stretch,mask=choices[0]
    calligraphic=None
    calligraphic_score=None
    if reuse is None and front and front['kind']=='script' and choices[0][2]=='confirmed_front':
        match=_calligraphic_face(mask,plane.line['text'],catalog)
        if match:calligraphic,calligraphic_score=match
    if reference_fill is not None and texture_kind=='standard':
        # A nearby or visually comparable row supplies a second measurement
        # of the ink. Prefer a supported same-color glyph mask if the weak
        # isolated row chose a photographic background cluster.
        compatible=[]
        for choice in choices:
            if choice[0]<score-.20:continue
            candidate_fill=np.median(plane.original[:,:,:3][choice[-1]>0],axis=0)
            if np.linalg.norm(candidate_fill-np.asarray(reference_fill))<55 and _glyph_coverage(plane,choice[-1])>=.75:
                compatible.append(choice)
        if compatible:
            score,font,_,stretch,mask=compatible[0]
    if preferred and texture_kind=='standard':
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
    if calligraphic is not None:
        font=calligraphic
        score=calligraphic_score
        measured=_rank(plane,mask,[],font,tight(mask)[0],include_words=False)
        stretch=measured[1]
    def profile(choice):
        rank,typeface,_,deformation,ink_mask=choice
        observed_mask=ink_mask
        if not front:ink_mask=_repeated_glyph_band(plane,ink_mask)
        side_bounds=None
        if texture_kind=='thin_stroke':
            ink_mask,side_bounds=_side_art_bounds(plane,ink_mask)
        artwork_mask_refined=ink_mask is not observed_mask
        pixels=plane.original[:,:,:3]
        fill=tuple(map(int,np.median(pixels[ink_mask>0],axis=0)))
        # Small, antialiased letters on soft backgrounds contain mixed
        # foreground/background pixels. Estimate the stable high-contrast
        # core instead of dimming the entire replacement to the mixed median.
        if rank<.92 and plane.original[:,:,3].min()>245 and np.mean(ink_mask>0)<.16:
            gray=cv2.cvtColor(pixels,cv2.COLOR_RGB2GRAY)
            edges=cv2.Canny(gray,24,64)
            support=cv2.dilate(ink_mask,np.ones((7,7),np.uint8))
            ring=(cv2.dilate(support,np.ones((9,9),np.uint8))>0)&(support==0)
            if ring.any() and np.mean(edges[ring]>0)<.13:
                backdrop=cv2.inpaint(pixels.copy(),support,3,cv2.INPAINT_TELEA)
                actual=pixels[ink_mask>0].astype(np.float32)
                delta=np.linalg.norm(actual-backdrop[ink_mask>0],axis=1)
                strong=actual[delta>=np.quantile(delta,.65)]
                peak=np.median(strong,axis=0)
                if 15<np.linalg.norm(peak-np.asarray(fill))<75:
                    fill=tuple(map(int,peak))
        stroke,outline=_outline(plane,ink_mask,fill)
        observed_slant,uppercase=_glyph_traits(plane,ink_mask,typeface)
        weight_delta,weight_references=_calibrate_weight(plane,ink_mask,typeface)
        shear=_estimate_shear(plane,ink_mask,typeface)
        if abs(shear)<.08 and abs(observed_slant)>.11:shear=observed_slant
        unique={}
        if typeface==calligraphic:unique[typeface]=round(rank,3)
        for value,key,_,_,_ in choices:unique.setdefault(key,round(value,3))
        if front:
            stroke,outline=0,None
            if front['kind']=='display' or typeface==calligraphic:shear=0.
            if typeface==calligraphic:weight_delta=0.
        return {'font':typeface,'score':float(rank),'stretch':float(deformation),'mask':ink_mask,
                'fill':fill,'stroke':stroke,'outline':outline,
                'soft_shadow':_soft_shadow(plane,ink_mask,fill,stroke,outline),
                'artwork_mask_refined':artwork_mask_refined,'side_bounds':side_bounds,
                'texture_kind':texture_kind,'ink_profile':source_ink,
                'shear':shear,'boldness':weight_delta*.48,'uppercase':uppercase,
                'weight_delta_em':weight_delta,'weight_references':weight_references,
                'layout':_calibrate_layout(plane,ink_mask,typeface),
                'ranking':list(unique.items())[:8],
                'front_display':bool(front and front['kind']=='display'),
                'front_script':bool(front and front['kind']=='script')}
    selected=profile((score,font,'',stretch,mask))
    if front and front['kind']=='script':
        selected['stroke']=0
        selected['outline']=None
    elif front and front['kind']=='display':
        selected['front_display']=True
        selected['stroke']=0
        selected['outline']=None
        selected['shear']=0.
    if reuse is None and not selected['stroke'] and score<.90:
        # A highly antialiased colored outline may be visible on a local
        # contrast mask even when the direct palette core missed it. Retain
        # the selected face and its geometry; corroborate only the outline.
        for choice in choices:
            if choice[1]!=font or not choice[2].endswith('_local') or choice[0]<score-.12:continue
            extra=profile(choice)
            if (extra['stroke'] and extra['outline'] is not None
                    and np.linalg.norm(np.asarray(extra['fill'])-np.asarray(selected['fill']))<55
                    and np.linalg.norm(np.asarray(extra['outline'])-np.asarray(selected['fill']))>90):
                selected['stroke'],selected['outline']=extra['stroke'],extra['outline']
                break
    if reuse is not None:
        # The previous accepted face is only a shortlist. Re-estimate its
        # fill, contour, weight, baseline and glyph support from this frame.
        if (selected['score']<reuse['score']-.14 or _glyph_coverage(plane,mask)<.85
                or np.linalg.norm(np.asarray(selected['fill'])-np.asarray(reuse['fill']))>40
                or abs(selected['stroke']-reuse['stroke'])>max(2,reuse['stroke']*.5)):
            return None
        selected['_alternatives']=[]
        return selected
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
    # Decorative capitals can be legible to people and still confusable
    # (for example Г and Т). Keep a wider but color-consistent shortlist
    # for retry only when a short complete caption fails independent OCR.
    if len(''.join(c for c in plane.line['text'] if c.isalnum()))<=5:
        verification=[]
        for choice in choices:
            if choice[1] in used or choice[0]<score-.25:continue
            extra=profile(choice)
            if np.linalg.norm(np.asarray(extra['fill'])-np.asarray(selected['fill']))>45:continue
            verification.append(extra)
            used.add(choice[1])
            if len(verification)>=3:break
        selected['_verification_alternatives']=verification
    return selected


def expand_line_for_text(plane, style, text):
    """Add horizontal room only to the render plane, never the source mask."""
    if style.get('side_bounds') or style.get('front_display') or style.get('front_script'):
        return plane,style
    measured=tight(_letter_band(style['mask']))
    original=tight(glyph_mask(style['font'],plane.line['text']))
    replacement=tight(glyph_mask(style['font'],text))
    if measured is None or original is None or replacement is None:
        return plane,style
    old_shape,new_shape=original[0],replacement[0]
    if style.get('shear'):
        old_shape=_shear(old_shape,style['shear'])
        new_shape=_shear(new_shape,style['shear'])
    old_width=measured[0].shape[1]
    expected=old_width*new_shape.shape[1]/max(1,old_shape.shape[1])
    deficit=expected-old_width
    # If the phrase already fits at source height with only a mild,
    # uniform width change, keep the old caption footprint.
    available=old_width+2*min(plane.pad,max(2,round(measured[0].shape[0]*.12)))
    if deficit<=max(5.,plane.pad*1.5) or expected<=available/.88:
        return plane,style
    # Request enough room on each side so an image edge on one side does
    # not force shrinking when the other side is available.
    extra=min(round(deficit+style['stroke']+4),
              max(plane.pad,round(old_width*.85+measured[0].shape[0])))
    if extra<=0:
        return plane,style
    expanded=LinePlane(Image.fromarray(plane.source),plane.line,plane.neighbours,
                       horizontal_padding=(extra,extra))
    mask=np.pad(style['mask'],((0,0),(extra,extra)))
    return expanded,dict(style,mask=mask)


def _line_room(plane, box, ink_box, core, stroke):
    """Find a contiguous safe horizontal interval around original ink."""
    l,t,r,b=box
    lx,ly,rx,by=ink_box
    old_height=by-ly
    margin=min(plane.pad,max(2,round(old_height*.12)))
    extra_left,extra_right=plane.horizontal_padding
    left=max(0,lx-margin-extra_left)
    right=min(r-l,rx+margin+extra_right)
    if not (extra_left or extra_right):
        return left,right
    # In a stacked caption, the neighbouring row gives physical alignment
    # evidence. Expand into that caption's width with a small margin rather
    # than encroaching on the illustrated subject next to the text block.
    related=[]
    height=max(1,plane.height-2*plane.pad)
    original_left=plane.base_left+plane.pad
    original_right=plane.base_right-plane.pad
    for neighbour in plane.neighbours:
        if neighbour is plane.line:
            continue
        polygon=neighbour.get('polygon')
        if polygon is None or len(polygon)!=4:
            a,u,c,v=neighbour['box']
            polygon=[[a,u],[c,u],[c,v],[a,v]]
        points=cv2.perspectiveTransform(np.float32([polygon]),plane.matrix)[0]
        low,high=points.min(axis=0),points.max(axis=0)
        other_height=max(1.,high[1]-low[1])
        separation=abs((low[1]+high[1])/2.-plane.height/2.)
        overlap=max(0.,min(original_right,high[0])-max(original_left,low[0]))
        if (.55<=other_height/height<=1.65
                and .5*min(height,other_height)<=separation<=2.2*max(height,other_height)
                and overlap>=.5*min(original_right-original_left,high[0]-low[0])):
            related.append((low[0]-l,high[0]-l))
    if related:
        block_padding=max(stroke+2,round(old_height*.12))
        left=max(left,round(min(lx,min(x[0] for x in related))-block_padding))
        right=min(right,round(max(rx,max(x[1] for x in related))+block_padding))
    y0=max(0,t+ly-stroke-2)
    y1=min(plane.height,t+by+stroke+2)
    if y1<=y0:
        return max(0,lx-margin),min(r-l,rx+margin)
    band=plane.valid[y0:y1,l:r]
    rgba=plane.original[y0:y1,l:r]
    alpha=rgba[:,:,3]
    rgb=rgba[:,:,:3].astype(np.float32)
    ink=cv2.dilate(core,np.ones((2*max(1,stroke)+3,2*max(1,stroke)+3),np.uint8))>0
    ink=ink[y0-t:y1-t]
    # At an image edge, some rectified rows are outside the source even
    # underneath the original caption. Measure horizontal clearance only
    # on rows the original glyphs could actually occupy.
    usable_rows=band[:,lx:rx].mean(axis=1)>=.90
    if usable_rows.any():
        band=band[usable_rows]
        alpha=alpha[usable_rows]
        rgb=rgb[usable_rows]
        ink=ink[usable_rows]
    safe=band.mean(axis=0)>=.96
    # Floating captions may expand into empty alpha, but not across a
    # neighbouring illustration that was originally outside the text.
    bl=max(0,min(r-l,plane.base_left-l))
    br=max(0,min(r-l,plane.base_right-l))
    reference=alpha[:,max(bl,lx):min(br,rx)]
    if reference.size:
        occupied=(alpha>70).mean(axis=0)
        left_edge=max(0,lx-stroke-2)
        right_edge=min(r-l,rx+stroke+2)
        if float(np.mean(reference<24))>.45:
            safe[:left_edge]&=occupied[:left_edge]<.45
            safe[right_edge:]&=occupied[right_edge:]<.45
        elif float(np.mean(reference>200))>.85:
            # A caption printed on an opaque sticker panel should not
            # protrude into the transparent space outside that panel.
            safe[:left_edge]&=occupied[:left_edge]>=.85
            safe[right_edge:]&=occupied[right_edge:]>=.85
            # An opaque card or coloured sign can be surrounded by opaque
            # artwork. A dominant, low-variation surface behind the old
            # glyphs supplies a stronger boundary than image alpha alone.
            region=slice(lx,rx)
            background=(~ink[:,region])&band[:,region]&(alpha[:,region]>180)
            samples=rgb[:,region][background]
            if len(samples)>=30:
                center=np.median(samples,axis=0)
                spread=np.linalg.norm(samples-center,axis=1)
                if float(np.mean(spread<35))>=.75 and float(np.median(spread))<=20:
                    matching=(np.linalg.norm(rgb-center,axis=2)<60)&band&(alpha>140)
                    support=matching.mean(axis=0)
                    safe[:left_edge]&=support[:left_edge]>=.65
                    safe[right_edge:]&=support[right_edge:]>=.65
    # Follow the safe columns outward from the original caption. Do not
    # jump across a blocked column onto distant free space.
    for x in range(max(0,lx-1),left-1,-1):
        if not safe[x]:
            left=x+1
            break
    for x in range(min(r-l,rx),right):
        if not safe[x]:
            right=x
            break
    # Leave space for the outline at the newly available edge.
    gutter=max(2,stroke+1)
    return min(lx,left+gutter),max(rx,right-gutter)


def proportional_fallback_style(plane,style):
    # The previous verified proportional whole-row layout remains a safe
    # fallback for a long caption whose height-first candidates cannot be read.
    width,color=_outline_legacy(plane,style['mask'],style['fill'])
    return dict(style,stroke=width,outline=color,proportional_fallback=True)


def _scaled_outline_width(stroke, fit_scale):
    """Retain a visible contour without over-weighting a much smaller row."""
    if not stroke:
        return 0
    scaled = stroke * fit_scale
    # When a caption shrinks substantially, upward rounding would add
    # a disproportionately heavy border around its reduced glyphs.
    rounded = round(scaled) if fit_scale < .70 else int(np.ceil(scaled-1e-6))
    return max(1, rounded)


def _recover_terminal_ink(core, direct, source, boxes):
    """Restore a missed terminal glyph only with independent cell/ink evidence.

    A style mask may omit an otherwise correctly read last letter: a few
    neighbouring pixels can falsely satisfy the per-cell coverage check.
    Require a complete same-colour component in a confident terminal cell,
    comparable height, and a quiet opaque backdrop around that component.
    """
    if len(boxes)<4 or source[:,:,3].min()<245:
        return core,0
    data=tight(core)
    if data is None:return core,0
    _,(left,top,right,bottom)=data
    if bottom-top<8:return core,0
    _,labels,stats,_=cv2.connectedComponentsWithStats(direct.astype(np.uint8),8)
    healthy=[ch for index,(x,y,cw,ch,area) in enumerate(stats[1:],1)
             if area>=12 and np.count_nonzero((labels==index)[y:y+ch,x:x+cw] & (core[y:y+ch,x:x+cw]>0))>=area*.55
             and ch>=5]
    if len(healthy)<3:return core,0
    typical=float(np.median(healthy))
    recovered=core.copy()
    changed=0
    for terminal,side in ((boxes[0],'left'),(boxes[-1],'right')):
        a,u,c,v=terminal
        for index,(x,y,cw,ch,area) in enumerate(stats[1:],1):
            component=labels==index
            if (area<max(10,typical**2*.06) or not .58*typical<=ch<=1.55*typical or
                    cw>1.45*max(1,c-a) or y<top-typical*.3 or y+ch>bottom+typical*.3):continue
            if side=='left' and x+cw>left+typical*.25:continue
            if side=='right' and x<right-typical*.25:continue
            if np.count_nonzero(component&(core>0))>area*.30:continue
            allowed=component[max(0,u-2):min(core.shape[0],v+2),max(0,a-3):min(core.shape[1],c+3)]
            if np.count_nonzero(allowed)<area*.86:continue
            binary=component.astype(np.uint8)
            # The immediate antialias fringe belongs to the ink, not to
            # backdrop texture. Estimate smoothness just beyond that fringe.
            ring=(cv2.dilate(binary,np.ones((9,9),np.uint8))>0)&~(
                cv2.dilate(binary,np.ones((3,3),np.uint8))>0)&~direct&~(core>0)
            samples=source[:,:,:3][ring].astype(np.float32)
            if len(samples)<20 or float(np.mean(samples.std(axis=0)))>22:continue
            recovered[component]=255
            changed+=1
    return recovered,changed


def _remove_clipped_display_tips(plane, proposed, edits, style):
    """Recover opaque glyph tips extending beyond a tall detector plane."""
    fill=np.asarray(style['fill'],dtype=np.float32)
    if plane.height<110 or float(fill.mean())<180:
        return proposed,None
    src=plane.source
    h,w=src.shape[:2]
    inside=cv2.warpPerspective(np.ones(edits.shape,np.uint8),plane.inverse,(w,h),flags=cv2.INTER_NEAREST)>0
    painted=cv2.warpPerspective(edits,plane.inverse,(w,h),flags=cv2.INTER_NEAREST)>0
    near=cv2.dilate(painted.astype(np.uint8),np.ones((7,7),np.uint8))>0
    ink=(np.linalg.norm(src[:,:,:3].astype(np.float32)-fill,axis=2)<45)&(src[:,:,3]>245)
    count,labels,stats,_=cv2.connectedComponentsWithStats(ink.astype(np.uint8),8)
    tips=np.zeros((h,w),np.uint8)
    for idx in range(1,count):
        x,y,cw,ch,area=stats[idx]
        if area<8 or area>plane.height**2*.6 or ch>plane.height*1.5:continue
        component=labels==idx
        if np.any(component&near&inside) and np.any(component&~inside):
            tips[component&~inside]=255
    if not tips.any():return proposed,None
    tips=cv2.dilate(tips,np.ones((5,5),np.uint8))
    tips[inside]=0
    if not tips.any():return proposed,None
    out=np.array(proposed.convert('RGBA'))
    out[:,:,:3]=cv2.inpaint(out[:,:,:3].copy(),tips,3,cv2.INPAINT_TELEA)
    ys,xs=np.where(tips>0)
    return Image.fromarray(out),[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)]


def render_span(plane, current, style, start, end, replacement):
    box=plane.span(start,end)
    if box is None or not replacement.strip():
        return None
    l,t,r,b=box
    whole_row=start==0 and end==len(plane.line['text'])
    height_first=whole_row and not style.get('proportional_fallback',False)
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
    if style.get('side_bounds'):
        left,right=style['side_bounds']
        l,r=max(l,left),min(r,right)
        if r-l<3:return None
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
    terminal_recovered=0
    if whole_row and reliable_text and len(alphabet_boxes)>=4:
        confidence=[char.get('confidence',0.) for char,_ in plane.char_boxes if char['text'].isalpha()]
        if confidence and min(confidence[0],confidence[-1])>=.88:
            core,terminal_recovered=_recover_terminal_ink(core,direct,source,alphabet_boxes)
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
    confirmed_front=style.get('front_display') or style.get('front_script')
    if not confirmed_front:core=_letter_band(core)
    font=face(style['font'],100)
    old_bbox=font.getbbox(plane.line['text'][start:end],anchor='ls')
    new_bbox=font.getbbox(replacement,anchor='ls')
    layout=None if confirmed_front else style.get('layout')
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
    if whole_row and confirmed_front:
        # A confirmed opaque single-word relief has sides and shadows that
        # are not the same color as its face. Remove the complete bounded row
        # instead of leaving behind the original extrusion or terminal glyph.
        mx=max(radius,round(old_h*.08));my=max(radius,round(old_h*.045))
        removal[max(0,ly-my):min(core.shape[0],by+my),max(0,lx-mx):min(core.shape[1],rx+mx)]=255
    # A thin outlined caption over a smooth opaque background can lose one
    # edge of a glyph in the selected color cluster. Follow connected edge
    # support inside the observed letter lane before background restoration.
    # Photographic detail and artwork are protected by the narrow lane and
    # the smooth-background / weak-style conditions.
    if whole_row and reliable_text and style['score']<.92 and source[:,:,3].min()>245:
        grey=cv2.cvtColor(source[:,:,:3],cv2.COLOR_RGB2GRAY)
        edges=cv2.Canny(grey,24,64)
        lane=np.zeros_like(removal)
        for a,u,c,v in target_boxes:
            lane[max(0,ly-radius):min(core.shape[0],by+radius),max(0,a-2):min(core.shape[1],c+2)]=255
        lane[~plane.valid[t:b,l:r]]=0
        around=(cv2.dilate(removal,np.ones((9,9),np.uint8))>0)&(removal==0)
        if around.any() and float(np.mean(edges[around]>0))<.20:
            edge_support=cv2.bitwise_and(cv2.dilate(edges,np.ones((3,3),np.uint8)),lane)
            count,labels,stats,_=cv2.connectedComponentsWithStats(edge_support,8)
            for index,(cx,cy,cw,ch,area) in enumerate(stats[1:],1):
                component=labels==index
                if (area<=core.size*.08 and ch<=old_h+2*radius and cw<=max(old_h*2.5,12)
                        and np.count_nonzero(component&(removal>0))>=max(2,area*.15)):
                    removal[component]=255
            # Where one glyph has substantially less visible ink than its
            # neighbours, a detached terminal stroke can be outside the
            # connected mask. On this smooth backdrop fill only that cell's
            # actual text band, never the surrounding caption rectangle.
            coverage=[np.count_nonzero(core[u:v,a:c])/max(1,(v-u)*(c-a))
                      for a,u,c,v in alphabet_boxes]
            if len(coverage)>=4:
                typical=float(np.median(coverage))
                for (a,u,c,v),amount in zip(alphabet_boxes,coverage):
                    if amount>=typical*.70:continue
                    y1,y2=max(u,ly-radius),min(v,by+radius)
                    if y2<=y1:continue
                    removal[y1:y2,max(0,a-radius):min(core.shape[1],c+radius)]=255
            removal=cv2.dilate(removal,np.ones((3,3),np.uint8))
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
        # Tiny opaque fringes created by independent inpainting of alpha
        # and premultiplied RGB distort colors on otherwise crisp stickers.
        if np.mean((patch[:,:,3]>8)&(patch[:,:,3]<247))<.03:
            alpha[(removal>0)&(alpha<9)]=0
        # Reconstruct opacity inside the glyph removal mask as well as color.
        # A text stroke touching illustration ink can belong to a large
        # alpha component; retaining that stroke's original opacity paints
        # dark ghost letters over regions where the backdrop is transparent.
        # Outside the declared edit mask, the source alpha is preserved.
        alpha[retained_art & (removal==0)]=patch[:,:,3][retained_art & (removal==0)]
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
    # Keep source point size and baseline. When the complete phrase grows,
    # use safe horizontal room before considering any scale reduction.
    if whole_row:
        left_limit,right_limit=_line_room(plane,(l,t,r,b),(lx,ly,rx,by),core,stroke)
    else:
        left_limit,right_limit=lx,rx
        if start>0 and plane.line['text'][start-1].isspace() and style.get('soft_shadow'):
            # A blurred shadow broadens the measured ink region. Keep a
            # visible gap even when the new word needs all available room.
            left_limit=min(rx-3,max(lx,round(old_h*.27)))
    available=max(3,right_limit-left_limit)
    initial_height=new_shape.shape[0]*scale
    if height_first:
        # Trust a calibrated point size when several letters agree. Without
        # that evidence (e.g. OCR aliases), bound the visible height to the
        # measured source glyphs rather than guessing a new cap height.
        desired=min(initial_height,old_h*1.05)
        if layout is None:
            desired=max(desired,old_h*.90)
        if initial_height>0:
            height_correction=desired/initial_height
            scale*=height_correction
            natural*=height_correction
            initial_height=desired
    if height_first and any(plane.horizontal_padding):
        # Prefer the source row's center to shifting a long replacement
        # toward the artwork. Use moderate uniform horizontal fitting
        # when symmetric room can still preserve the source point size.
        midpoint=(lx+rx)/2.
        symmetric=int(2*min(midpoint-left_limit,right_limit-midpoint))
        if max(old_w,natural*.78)<=symmetric<available:
            left_limit=max(left_limit,round(midpoint-symmetric/2.))
            right_limit=min(right_limit,left_limit+symmetric)
            available=max(3,right_limit-left_limit)
    fit_scale=1.
    if height_first:
        # A modest uniform width adjustment is applied to the entire row,
        # not just the substituted word. Only a major width shortage
        # makes reducing the source text height necessary.
        min_horizontal_ratio=.55 if confirmed_front else .78
        fit_scale=min(1.,(b-t)/max(1,initial_height),
                      available/max(1,natural*min_horizontal_ratio))
    elif whole_row:
        fit_scale=min(1.,(b-t)/max(1,initial_height),available/max(1,natural))
    target_w=max(3,min(available,round(natural*fit_scale)))
    target_h=max(1,min(b-t,round(initial_height*fit_scale)))
    if whole_row:
        stroke=_scaled_outline_width(style['stroke'],fit_scale)
    x=max(left_limit,min(right_limit-target_w,round((lx+rx-target_w)/2)))
    baseline=layout['baseline']-t if layout else by-old_bbox[3]*scale
    effective_scale=scale*fit_scale
    y=round(baseline+new_bbox[1]*effective_scale)
    # OCR aliases, descenders and decorative faces may distort a glyph-based
    # baseline estimate. Bound the displacement of the actual ink center.
    if height_first:
        source_center=(ly+by)/2.
        drift=max(2.,old_h*.06)
        center=np.clip(y+target_h/2.,source_center-drift,source_center+drift)
        y=round(center-target_h/2.)
    y=max(0,min(b-t-target_h,y))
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
            y=round(baseline+new_bbox[1]*effective_scale)
            if height_first:
                center=np.clip(y+target_h/2.,source_center-drift,source_center+drift)
                y=round(center-target_h/2.)
        else:
            target_h=max(1,min(target_h,row_height))
        y=max(int(valid_rows[0]),min(y,max(int(valid_rows[0]),int(valid_rows[-1])+1-target_h)))
    elif whole_row and any(plane.horizontal_padding):
        return None
    target_h=max(1,min(target_h,b-t-y))
    if target_h<4:
        return None
    template=cv2.resize(new_shape,(target_w,target_h),interpolation=cv2.INTER_AREA)
    weight_delta=style.get('weight_delta_em',0.)*effective_scale
    # A shadow can make the bright core measure too thin. Avoid eroding
    # narrow stems a second time when the span was already compressed.
    if style.get('soft_shadow') and target_w < .9*natural*fit_scale:
        weight_delta=max(0.,weight_delta)
    layer=np.zeros(core.shape,dtype=np.uint8)
    layer[y:y+target_h,x:x+target_w]=template
    if abs(weight_delta)>=1/6:
        layer=_adjust_weight(layer,weight_delta)
    final_weight_delta=0.
    if style.get('texture_kind','standard')!='standard':
        layer,final_weight_delta=_match_specialized_weight(layer,core)
    if style.get('texture_kind')=='brush' and style['font'] in _BRUSH_FONTS:
        layer=_brush_texture(layer,style.get('ink_profile'),replacement)
    outline=np.zeros_like(layer)
    if stroke and style['outline']:
        soft=style.get('soft_shadow',False)
        radius=max(1,round(stroke*.4)) if soft else stroke
        kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1))
        outline=cv2.dilate(layer,kernel)
        if soft:
            outline=cv2.GaussianBlur(outline,(0,0),sigmaX=max(.7,stroke*.48))
            outline=cv2.convertScaleAbs(outline,alpha=.83)
    extrusion=np.zeros_like(layer)
    shade=None
    extrusion_offset=None
    if whole_row and style.get('front_display'):
        # Infer the direction and color of the visible side from darker warm
        # pixels adjacent to a confirmed bright face. Use the same offset for
        # all new letters to retain the appearance of a solid relief.
        src=source[:,:,:3].astype(np.int16)
        warm_side=(src[:,:,0]-src[:,:,2]>18)&(src[:,:,0]>45)&(
            src[:,:,0]<int(style['fill'][0])*.83)&(core==0)
        distance=max(3,min(23,round(old_h*.12)))
        options=[]
        for dx in (-distance,distance):
            for dy in (-distance//3,distance//3):
                moved=cv2.warpAffine(core,np.float32([[1,0,dx],[0,1,dy]]),(core.shape[1],core.shape[0]))>110
                ring=moved&(core==0)
                if ring.sum()<8:continue
                hit=ring&warm_side
                options.append((float(hit.sum()/ring.sum()),dx,dy,hit))
        if options:
            strength,dx,dy,hit=max(options,key=lambda item:item[0])
            if strength>=.12 and hit.sum()>=12:
                shade=tuple(int(x) for x in np.median(src[hit],axis=0))
                extrusion_offset=[dx,dy]
                for step in np.linspace(0,1,max(abs(dx),abs(dy))+1):
                    shifted=cv2.warpAffine(layer,np.float32([[1,0,dx*step],[0,1,dy*step]]),(layer.shape[1],layer.shape[0]))
                    extrusion=np.maximum(extrusion,shifted)
    restored=np.dstack((rgb,alpha))
    image=Image.fromarray(restored,'RGBA')
    for mask,color in ((extrusion,shade),(outline,style['outline']), (layer,style['fill'])):
        if color is None or not mask.any():
            continue
        paint=Image.new('RGBA',image.size,(*color,255))
        paint.putalpha(Image.fromarray(mask))
        image=Image.alpha_composite(image,paint)
    warped[t:b,l:r]=np.asarray(image)
    edits=np.zeros((plane.height,plane.width),np.uint8)
    edits[t:b,l:r]=np.maximum(removal,np.maximum(extrusion,np.maximum(outline,layer)))
    proposed,changed=plane.commit(current,warped,edits)
    if changed is None:
        return None
    if whole_row and style['score']>=.80:
        proposed,tips=_remove_clipped_display_tips(plane,proposed,edits,style)
        if tips:
            changed=[min(changed[0],tips[0]),min(changed[1],tips[1]),max(changed[2],tips[2]),max(changed[3],tips[3])]
    evidence={key:style[key] for key in ('font','score','stretch','fill','stroke','outline','ranking','shear','layout','boldness')}
    evidence.update(box=changed,method='line_style_glyph_fit',width_ratio=round(target_w/max(1,natural),3),
                    whole_row=whole_row,fit_scale=round(fit_scale,3),rendered_stroke=stroke,
                    weight_delta_px=round(weight_delta,3),weight_references=style.get('weight_references',0),
                    final_weight_delta_px=round(final_weight_delta,3))
    evidence['texture_kind']=style.get('texture_kind','standard')
    evidence['soft_shadow']=bool(style.get('soft_shadow',False))
    evidence['plane_span']=[int(l),int(t),int(r),int(b)]
    actual_ink=tight(layer)
    new_coords=actual_ink[1] if actual_ink is not None else (x,y,x+target_w,y+target_h)
    nl,nt,nr,nb=new_coords
    evidence['plane_new_ink']=[int(l+nl),int(t+nt),int(l+nr),int(t+nb)]
    evidence['plane_source_ink']=[int(l+lx),int(t+ly),int(l+rx),int(t+by)]
    if terminal_recovered:evidence['terminal_ink_recovered']=terminal_recovered
    evidence['height_ratio']=round((nb-nt)/max(1,old_h),3)
    evidence['height_fit_scale']=round(fit_scale,3)
    evidence['render_layout']='height_first' if height_first else 'proportional_fallback' if whole_row else 'span'
    evidence['horizontal_scale']=round(target_w/max(1,natural*fit_scale),3)
    evidence['ink_center_shift_px']=round((nt+nb-ly-by)/2.,2)
    evidence['horizontal_padding']=list(plane.horizontal_padding)
    if extrusion_offset:evidence['extrusion_offset']=extrusion_offset
    return proposed,evidence

