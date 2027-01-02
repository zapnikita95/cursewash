"""Reuse readings on a recurring plane of dark lettering in a moving shot."""
from dataclasses import dataclass
import cv2
import numpy as np
from PIL import Image


def _strokes(gray):
    return cv2.morphologyEx(gray,cv2.MORPH_BLACKHAT,np.ones((7,7),np.uint8))


def _density(gray):
    """Estimate text density before paying for a line detector."""
    dark=_strokes(gray)
    _,_,stats,_=cv2.connectedComponentsWithStats((dark>20).astype('uint8'))
    x,y,w,h,n=stats.T
    ok=(w>=3)&(w<35)&(h>=7)&(h<28)&(n>11)&(n<220)
    if ok.sum()<60:return None
    # Select the densest group of nearby rows of letter-sized components.
    rows=np.bincount(y[ok],minlength=len(gray))
    populated=np.convolve(rows,np.ones(39),mode='same')>=8
    groups=np.where(np.diff(np.r_[False,populated,False]))[0].reshape(-1,2)
    if not len(groups):return None
    top,bottom=max(groups,key=lambda p:rows[slice(*p)].sum())
    use=ok & (y>=top) & (y<bottom)
    if use.sum()<56 or bottom-top<75:return None
    l,t=max(0,int(x[use].min())-10),max(0,int(top)-4)
    r,b=min(gray.shape[1],int((x+w)[use].max())+10),min(len(gray),int(bottom)+12)
    if r-l<120:return None
    return int(use.sum()),(l,t,r,b)


def _features(gray):
    # Removing low-frequency illumination makes re-entry in a later shot
    # robust to auto-exposure changes and reflections on the same surface.
    ink=cv2.convertScaleAbs(_strokes(gray),alpha=3.)
    points,descriptors=cv2.SIFT_create(nfeatures=650,contrastThreshold=.035).detectAndCompute(ink,None)
    return np.float32([p.pt for p in points]),descriptors


def _map_features(a,b):
    x,d=a;y,e=b
    if len(x)<10 or len(y)<10:return None
    pairs=cv2.BFMatcher().knnMatch(d,e,k=2)
    good=[(m.queryIdx,m.trainIdx) for m,n in pairs if m.distance<.74*n.distance]
    if len(good)<9:return None
    i,j=np.array(good).T
    src,dst=x[i],y[j]
    H,inliers=cv2.findHomography(src,dst,cv2.RANSAC,2.4,maxIters=400)
    if H is None or inliers.sum()<max(9,len(good)*.32):return None
    keep=inliers.ravel().astype(bool)
    pts=src[keep]
    if min(np.ptp(pts,axis=0))<40:return None
    return H,pts


def _partial_map(a,b):
    """A narrow fragment cannot constrain a full projective transform."""
    x,d=a;y,e=b
    if len(x)<8 or len(y)<8:return None
    good=[(m.queryIdx,m.trainIdx) for m,n in cv2.BFMatcher().knnMatch(d,e,k=2)
          if m.distance<.81*n.distance]
    if len(good)<9:return None
    i,j=np.array(good).T
    A,ok=cv2.estimateAffinePartial2D(x[i],y[j],ransacReprojThreshold=3,maxIters=400)
    if A is None or ok.sum()<max(8,.17*len(good)):return None
    pts=x[i][ok.ravel().astype(bool)]
    if np.ptp(pts,axis=0).max()<48:return None
    return np.vstack((A,[0,0,1]))


def _project(pts,H):
    return cv2.perspectiveTransform(np.float32(pts).reshape(-1,1,2),H).reshape(-1,2)


def _valid(H,shape):
    h,w=shape[:2]
    corners=_project([(0,0),(w,0),(w,h),(0,h)],H)
    edges=np.roll(corners,-1,axis=0)-corners
    scales=np.linalg.norm(edges,axis=1)/[w,h,w,h]
    area=cv2.contourArea(corners,oriented=True)
    return (.2*w*h<area<3*w*h and scales.min()>.32 and scales.max()<1.95
            and scales.max()<2.3*scales.min() and edges[0,0]>0)


def _aligned(gray,H,shape):
    h,w=shape[:2]
    return cv2.warpPerspective(gray,H,(w,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)


def _references(views):
    """Register mutually consistent views. Reject non-planar backgrounds."""
    for _,time,box,img in sorted(views,reverse=True)[:3]:
        l,t,r,b=box
        first=img[t:b,l:r]
        key=_features(first)
        aligned=[first]
        for _,stamp,(x,y,u,v),gray in sorted(views,reverse=True):
            if abs(stamp-time)<.4:continue
            plane=gray[y:v,x:u]
            found=_map_features(key,_features(plane))
            if found is None:continue
            H,pts=found
            if not _valid(H,first.shape) or len(pts)<24:continue
            warped=_aligned(plane,H,first.shape)
            if np.mean(warped>0)<.76:continue
            aligned.append(warped)
            if len(aligned)>=9:break
        if len(aligned)>=4:
            return time,box,aligned
    return None


def _read_views(views):
    """Read the registered median and independent views at twice the scale."""
    from line_ocr import _run, _ENGINE_LOCK
    from line_semantic import plan_edits
    from obscene_text import mark_obscene_lines
    median=np.median(views,axis=0).astype('uint8')
    candidates=[]
    for index,gray in enumerate([median,255-cv2.convertScaleAbs(_strokes(median),alpha=3),
                                  views[0],views[2],views[-1]]):
        im=Image.fromarray(gray).convert('RGB')
        with _ENGINE_LOCK:
            lines=_run(im,'cyrillic',*im.size,scale=2.)
        if len(lines)<4:continue
        mark_obscene_lines(lines)
        for line,plan in zip(lines,plan_edits(lines,allow_model=False)):
            if line['confidence']<.44:continue
            for edit in plan['edits']:
                words=[w for w in line['words'] if w['start']>=edit['start'] and w['end']<=edit['end']]
                if len(words)!=1 or not words[0].get('box'):continue
                word=words[0]
                if not word.get('geometry_complete') or len(word['text'])<3:continue
                candidates.append((index,word['text'].casefold(),edit['replacement'].upper(),
                                   word['box'],line['confidence']))
    return median,candidates


def _ink_box(gray,box):
    """Refine loose OCR rectangles to the stroke band between blank gutters."""
    dark=_strokes(gray)
    l,t,r,b=box
    h,w=b-t,r-l
    if min(h,w)<8 or h>len(gray)*.28:return None
    profile=np.sum(dark[t:b,l:r]>19,axis=1)
    active=profile>=max(2,w*.045)
    runs=np.where(np.diff(np.r_[False,active,False]))[0].reshape(-1,2)
    if not len(runs):return None
    a,z=max(runs,key=lambda p:profile[slice(*p)].sum()/(1+abs(p.mean()-h/2)/h*4))
    if z-a<6:return None
    y=max(0,int(t+a-2));end=min(len(dark),int(t+z+2))
    cols=np.max(dark[y:end],axis=0)
    def gap(x):
        k=max(3,int((z-a)*.4))
        around=np.arange(max(x-k,0),min(x+k+1,len(cols)))
        if not len(around):return x
        return int(around[np.argmin(cols[around].astype(float)+np.abs(around-x)*4)])
    x0,x1=gap(l),gap(r)
    if x1<=x0:return None
    yy,xx=np.where(dark[y:end,x0:x1]>=20)
    if len(xx)<w or np.ptp(xx)<w*.55:return None
    return x0+int(xx.min()),y+int(yy.min()),x0+int(xx.max())+1,y+int(yy.max())+1


def _word_layer(text,width,height):
    """Use installed handwritten Cyrillic faces only if the fitted word is legible."""
    from line_style import glyph_mask,tight,fonts
    from line_ocr import recognize_crop, normalize_profanity
    from russian_profanity import is_profanity
    if is_profanity(normalize_profanity(text)):return None
    for font in ('Caveat:400','Caveat:600','BadScript-Regular.ttf','Pangolin-Regular.ttf'):
        if font not in fonts():continue
        data=tight(glyph_mask(font,text))
        if data is None:continue
        ink=cv2.resize(data[0],(width,height),interpolation=cv2.INTER_AREA)
        sample=Image.fromarray(np.pad(255-ink,4,constant_values=255)).convert('RGB')
        read,confidence=recognize_crop(sample)
        if read.strip().casefold()==text.casefold() and confidence>=.76:
            return ink
    return None


def _overlap(a,b):
    x,y,r,s=a;l,t,u,v=b
    inter=max(0,min(r,u)-max(x,l))*max(0,min(s,v)-max(y,t))
    return inter/max(1,(r-x)*(s-y)+(u-l)*(v-t)-inter)


@dataclass
class _BoardWord:
    box:tuple
    token:str
    replacement:str
    layer:object
    votes:int


def _words(gray,candidates,rewrite,views=()):
    """Vote once per reading. Never combine two spatial occurrences."""
    result=[]
    groups=[]
    for _,token,new,box,_ in candidates:
        matches=[r for r in candidates if r[1]==token and r[2]==new and _overlap(box,r[3])>.4]
        votes={r[0] for r in matches}
        confidence=np.mean([max(r[4] for r in matches if r[0]==k) for k in votes])
        groups.append(((len(votes),confidence),token,new,box,matches))
    for rank,token,new,box,matches in sorted(groups,key=lambda g:g[0],reverse=True):
        if any(_overlap(box,w.box)>.25 for w in result):continue
        if any(other>=rank and (s,n)!=(token,new) and _overlap(box,b)>.4
               for other,s,n,b,_ in groups):continue
        votes=rank[0]
        bounds=_ink_box(gray,np.rint(np.median([r[3] for r in matches],axis=0)).astype(int).tolist())
        if bounds is None:continue
        l,t,r,b=bounds
        if votes<2:
            from line_ocr import recognize_crop
            for a in views:
                crop=a[max(0,t-4):b+4,max(0,l-3):r+3]
                read,conf=recognize_crop(Image.fromarray(crop).convert('RGB'))
                if conf>=.78 and read.strip().casefold()==token:
                    votes+=1
                if votes>=3:break
            if votes<3:continue
        margin=max(0,round((r-l)*(1-len(new)/len(token))*.28))
        inset=int(b-t>=15)
        layer=_word_layer(new,r-l-2*margin,b-t-2*inset) if rewrite else None
        if layer is not None:layer=np.pad(layer,((inset,inset),(margin,margin)))
        result.append(_BoardWord(bounds,token,new,layer,votes))
    return result


def _thumbnail(raw):
    h,w=raw.shape[:2]
    if max(h,w)<=900:return raw
    scale=900/max(h,w)
    return cv2.resize(raw,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)


def prepare(source,count,fps,rewrite,stats):
    """Bound scouting by frame count and keep only strong views in memory."""
    import av
    if count<36:return None
    stride=max(1,round(fps*.45),(count+179)//180)
    views=[]
    with av.open(str(source)) as movie:
        stream=movie.streams.video[0]
        stream.thread_count=1
        for i,frame in enumerate(movie.decode(stream)):
            if i%stride:continue
            gray=cv2.cvtColor(_thumbnail(frame.to_ndarray(format='bgr24')),cv2.COLOR_BGR2GRAY)
            found=_density(gray)
            if found:
                views.append((found[0],i/fps,found[1],gray))
                views=sorted(views,reverse=True)[:20]
            stats['scout_samples']+=1
            if stats['scout_samples']>=12 and not views and count>10000:break
    if len(views)<4:return None
    ref=_references(views)
    if not ref:return None
    _,box,registered=ref
    stats['registered_views']=len(registered)
    median,candidates=_read_views(registered)
    words=_words(median,candidates,rewrite,registered)
    stats['plane_words']=len(words)
    stats['plane_replacements']=sum(w.layer is not None for w in words)
    if not words:return None
    return Board(median,words,box)


def _correlation(a,b):
    x=a.astype(np.float32);y=b.astype(np.float32)
    x-=x.mean();y-=y.mean()
    return float((x*y).sum()/max(1.,np.linalg.norm(x)*np.linalg.norm(y)))


def _changed_letter(expected,actual,clear,count):
    """Reject a new glyph even if the rest of a sharp word still matches."""
    if count<2 or expected.shape[1]<count*5:return False
    # Ignore the three-pixel search border. A pointer or a clipped edge
    # yields insufficient evidence for a letter change.
    bounds=np.linspace(3,expected.shape[1]-3,count+1).round().astype(int)
    scores=[]
    for a,b in zip(bounds,bounds[1:]):
        valid=clear[:,a:b]
        if valid.mean()<.93:continue
        ref=expected[:,a:b][valid]
        obs=actual[:,a:b][valid]
        if np.count_nonzero(ref>20)<8:continue
        score=_correlation(ref,obs)
        if score<.45 and expected.shape[0]>6:
            # Perspective at the very edge can offset a single letter by
            # one or two pixels. A different letter still fails this check.
            template=expected[2:-2,a:b]
            if template.std()>5:
                search=actual[:,a-2:b+2]
                score=max(score,cv2.minMaxLoc(cv2.matchTemplate(
                    search,template,cv2.TM_CCOEFF_NORMED))[1])
        scores.append(score)
    return len(scores)>=2 and min(scores)<.35 and float(np.median(scores))>.83


class Board:
    def __init__(self,gray,words,box):
        self.gray=gray
        self.ink=_strokes(gray)
        self.key=_features(gray)
        self.words=words
        self.H=None
        self.box=box
        self.ref=cv2.convertScaleAbs(self.ink,alpha=2.)
        self.pts=cv2.goodFeaturesToTrack(self.ref,240,.02,9).reshape(-1,2)
        self.misses=0
        self.last_scores=[]

    def _refine(self,gray,H):
        # Always align to the same reference, never chain tiny offsets.
        warp=_aligned(gray,H,self.gray.shape)
        seen=_strokes(warp)
        target=cv2.convertScaleAbs(seen,alpha=2.)
        visible=cv2.erode((warp>10).astype(np.uint8),np.ones((15,15),np.uint8))
        px,py=np.rint(self.pts).astype(int).T
        points=self.pts[visible[py,px]>0]
        if len(points)<8:return None
        moved,status,err=cv2.calcOpticalFlowPyrLK(
            self.ref,target,points,None,winSize=(19,19),maxLevel=1 if len(points)<100 else 2,
            criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,12,.03))
        use=status.ravel().astype(bool)&(err.ravel()<28)
        if use.sum()<8:return None
        spread=min(np.ptp(points[use],axis=0))
        if use.sum()<68 or spread<100:
            fit=cv2.estimateAffine2D if use.sum()>=16 and spread>=40 else cv2.estimateAffinePartial2D
            mat,inliers=fit(points[use],moved[use],ransacReprojThreshold=2.,maxIters=180)
            if mat is None:return None
            delta=np.vstack((mat,[0,0,1]))
        else:
            delta,inliers=cv2.findHomography(points[use],moved[use],cv2.RANSAC,1.7,maxIters=150)
        if delta is None or inliers.sum()<max(8,.36*use.sum()):return None
        result=H@delta
        if _valid(result,self.gray.shape):return result
        return None

    def locate(self,gray):
        if self.H is not None:
            H=self._refine(gray,self.H)
            if H is not None:
                self.H=H
                return H
        just_lost=self.H is not None
        self.H=None
        dense=_density(gray)
        if dense:
            l,t,r,b=dense[1]
            fit=_map_features(self.key,_features(gray[t:b,l:r]))
            if fit and _valid(fit[0],self.gray.shape):
                H=np.float64([[1,0,l],[0,1,t],[0,0,1]])@fit[0]
                fitted=self._refine(gray,H)
                self.H=H if fitted is None else fitted
        if self.H is None:
            self.misses+=1
            # Reacquire a partial surface after a pan. Require a subsequent
            # local glyph match, even when enough other points agree.
            if just_lost or self.misses%4==1 or self.misses<=3:
                # Restrict the search vertically to keep stationary UI text
                # from crowding the remaining fragment out of the keypoints.
                top=max(0,self.box[1]-self.gray.shape[0]//2)
                bottom=self.box[3]+self.gray.shape[0]//2
                H=_partial_map(self.key,_features(gray[top:bottom]))
                if H is not None and _valid(H,self.gray.shape):
                    H[1,2]+=top
                    fitted=self._refine(gray,H)
                    self.H=H if fitted is None else fitted
        if self.H is not None:self.misses=0
        return self.H

    def _recover_shift(self,gray,previous):
        """A fast pan can leave just one readable word at the frame edge.

        Search for its strokes near the last verified pose. Require matching
        detail and low-frequency structure, then run the usual letter checks.
        """
        radius=32
        offset=np.float64([[1,0,-radius],[0,1,-radius],[0,0,1]])
        size=tuple(n+2*radius for n in self.gray.shape)
        observed=_strokes(_aligned(gray,previous@offset,size))
        context=cv2.GaussianBlur(observed,(5,5),1.)
        reference=cv2.GaussianBlur(self.ink,(5,5),1.)
        best=0
        pose=None
        for word in self.words:
            x,y,r,b=word.box
            if len(word.token)<4 or r-x<23:continue
            # Match the surrounding rows first. Two short neighbouring
            # words can have similar strokes when the camera pans fast.
            x0,y0=max(0,x-30),max(0,y-30)
            x1,y1=min(reference.shape[1],r+12),min(reference.shape[0],b+30)
            area=context[y0:y1+2*radius,x0:x1+2*radius]
            ref=reference[y0:y1,x0:x1]
            if ref.std()<4:continue
            _,support,_,(cx,cy)=cv2.minMaxLoc(cv2.matchTemplate(area,ref,cv2.TM_CCOEFF_NORMED))
            if support<.48:continue
            l,t=max(0,x-3),max(0,y-3)
            u,v=min(self.gray.shape[1],r+3),min(self.gray.shape[0],b+3)
            template=self.ink[t:v,l:u]
            ax,ay=max(0,cx-5),max(0,cy-5)
            region=observed[t+ay:v+cy+5,l+ax:u+cx+5]
            if template.std()<5:continue
            _,score,_,(a,c)=cv2.minMaxLoc(cv2.matchTemplate(region,template,cv2.TM_CCOEFF_NORMED))
            if score<max(.37,best):continue
            sample=region[c:c+v-t,a:a+u-l]
            smooth=_correlation(cv2.GaussianBlur(template,(5,5),1.),
                                cv2.GaussianBlur(sample,(5,5),1.))
            if smooth<.49:continue
            best=score
            pose=previous@np.float64([[1,0,a+ax-radius],[0,1,c+ay-radius],[0,0,1]])
        return pose

    def process(self,raw):
        """Erase only corroborated ink. Hands, highlights and UI remain live."""
        small=_thumbnail(raw)
        gray=cv2.cvtColor(small,cv2.COLOR_RGB2GRAY)
        previous=self.H
        H=self.locate(gray)
        self.last_scores=[]
        if H is not None:
            out,boxes=self._render(raw,gray,H)
            if boxes:return out,boxes
        if previous is not None:
            recovered=self._recover_shift(gray,previous)
            if recovered is not None:
                self.last_scores=[]
                out,boxes=self._render(raw,gray,recovered)
                if boxes:
                    self.H=recovered
                    return out,boxes
        return raw,[]

    def _render(self,raw,gray,H):
        H=np.diag([raw.shape[1]/gray.shape[1],raw.shape[0]/gray.shape[0],1.])@H
        aligned=_aligned(raw,H,self.gray.shape)
        observed=cv2.cvtColor(aligned,cv2.COLOR_RGB2GRAY)
        ink=_strokes(observed)
        colors=aligned[::6,::6].astype(np.float32)-observed[::6,::6,None]
        occupied=observed[::6,::6]>28
        if not np.any(occupied):return raw,[]
        board_color=np.median(colors[occupied],axis=0)
        boxes=[]
        out=raw.copy()
        for w in self.words:
            x,y,r,b=w.box
            l=max(0,x-3);t=max(0,y-3);u=min(r+3,ink.shape[1]);v=min(b+3,ink.shape[0])
            roi=np.s_[t:v,l:u]
            visible=(observed[roi]>0)
            expected=self.ink[roi]
            if visible.mean()<.10:continue
            score=_correlation(expected[visible],ink[roi][visible])
            dx=dy=0
            if score<.60:
                # A few pixels of local error matter for 12-pixel letters.
                # Correct it against the same word, without resizing the font.
                left=max(0,l-4);top=max(0,t-4)
                patch=ink[top:v+4,left:u+4]
                _,best,_,(px,py)=cv2.minMaxLoc(cv2.matchTemplate(patch,expected,cv2.TM_CCOEFF_NORMED))
                if best>max(.46,score+.055):
                    dx=left+px-l;dy=top+py-t
                    score=best
                    roi=np.s_[t+dy:v+dy,l+dx:u+dx]
                    visible=observed[roi]>0
            self.last_scores.append((w.token,round(score,2)))
            local=aligned[roi].astype(np.float32)-observed[roi][:,:,None]
            clear=visible&(np.abs(local-board_color).max(axis=2)<17)
            if clear.mean()<.1:continue
            if score<.33 and _correlation(expected[clear],ink[roi][clear])<.48:continue
            # Restore the live surface instead of pasting an old rectangle.
            # Reject saturated pointers, hands, highlights and dark occluders.
            lum=observed[roi]
            surface=cv2.morphologyEx(lum,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
            paper=float(np.median(surface[clear]))
            if paper<38:continue
            clear&=(lum<paper+32)&(surface>=paper*.70)
            if score<.99 and _changed_letter(expected,ink[roi],clear,len(w.token)):continue
            old=cv2.dilate((expected>16).astype(np.uint8),np.ones((5,5),np.uint8))
            target=np.zeros(old.shape,np.uint8)
            if w.layer is not None:target[y-t:b-t,x-l:r-l]=w.layer
            erase=cv2.GaussianBlur(old.astype(np.float32),(3,3),.65)
            alpha=target.astype(np.float32)/255.
            delta=float(np.clip(np.percentile(ink[roi][visible],95)*1.27,24,105))
            corners=_project([(l+dx,t+dy),(u+dx,t+dy),(u+dx,v+dy),(l+dx,v+dy)],H)
            left,top=np.maximum(np.floor(corners.min(axis=0)).astype(int)-2,0)
            right,bottom=np.minimum(np.ceil(corners.max(axis=0)).astype(int)+2,raw.shape[1::-1])
            if right<=left or bottom<=top:continue
            to_patch=np.float64([[1,0,-left],[0,1,-top],[0,0,1]])@H@np.float64([[1,0,l+dx],[0,1,t+dy],[0,0,1]])
            size=(right-left,bottom-top)
            erase=cv2.warpPerspective(erase,to_patch,size)
            alpha=cv2.warpPerspective(alpha,to_patch,size)
            tile=out[top:bottom,left:right]
            # Correct in native coordinates to avoid leaving a second,
            # resampled copy of the old strokes under the replacement.
            tone=cv2.cvtColor(tile,cv2.COLOR_RGB2GRAY)
            backdrop=cv2.morphologyEx(tone,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
            color=tile.astype(np.float32)-tone[:,:,None]
            base=np.median(color.reshape(-1,3),axis=0)
            protected=(np.abs(color-base).max(axis=2)>16)|(tone>paper+32)|(backdrop<paper*.70)
            # A hand may cover the majority of a single word. Compare
            # chromaticity against the rest of the plane as well.
            protected|=np.abs(color-board_color).max(axis=2)>20
            protected=cv2.dilate(protected.astype(np.uint8),np.ones((3,3),np.uint8))
            if w.layer is None:
                from image_censor import _obscure_patch
                blurred=_obscure_patch(Image.fromarray(tile),tile.shape[1]/len(w.token))
                mask=(erase*(1-protected))[:,:,None]
                tile[:]=np.rint(tile*(1-mask)+np.asarray(blurred)*mask).astype(np.uint8)
                boxes.append((int(left),int(top),int(right),int(bottom)))
                continue
            change=(erase*cv2.subtract(backdrop,tone)-alpha*delta)*(1-protected)
            tile[:]=np.clip(tile.astype(np.float32)+change[:,:,None],0,255).round().astype(np.uint8)
            boxes.append((int(left),int(top),int(right),int(bottom)))
        if not boxes and not any(s>.43 for _,s in self.last_scores):self.H=None
        return out,boxes
