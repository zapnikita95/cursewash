"""Fail-closed identity verification for Telegram-reencoded static stickers."""
from io import BytesIO
import hashlib
import numpy as np
from PIL import Image

class RemoteContentMismatch(RuntimeError): pass

def _image(raw):
    with Image.open(BytesIO(raw)) as im:
        im.load()
        if max(im.size)>512 or min(im.size)<1:raise RemoteContentMismatch('invalid sticker dimensions')
        return im.convert('RGBA')

def _composite(im,background):
    return np.asarray(Image.alpha_composite(Image.new('RGBA',im.size,(background,background,background,255)),im).convert('RGB'),dtype=np.int16)

def _feature(im):
    tmp=im.copy();tmp.thumbnail((64,64),Image.Resampling.LANCZOS)
    canvas=Image.new('RGBA',(64,64),(0,0,0,0));canvas.alpha_composite(tmp,((64-tmp.width)//2,(64-tmp.height)//2))
    return np.concatenate((_composite(canvas,0).reshape(-1),_composite(canvas,255).reshape(-1))).astype(np.int16)

def verify_remote_static(bot, actual, entries, progress=None):
    if len(actual)!=len(entries) or not actual:raise RemoteContentMismatch('sticker count mismatch')
    if any(item[2].get('format')!='static' for item in entries):
        raise RemoteContentMismatch('reencoded video stickers require separate content verification')
    local=[];features=[];hashes=[]
    for _,path,item in entries:
        raw=path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=item['sha256']:raise RemoteContentMismatch('local sticker changed')
        im=_image(raw);local.append(im);features.append(_feature(im));hashes.append(hashlib.sha256(raw).hexdigest())
    features=np.stack(features);rows=[]
    for i,(current,entry) in enumerate(zip(actual,entries)):
        if getattr(current,'is_video',False) or getattr(current,'is_animated',False):raise RemoteContentMismatch('sticker format changed')
        info=bot.get_file(current.file_id);remote=bot.download_file(info.file_path)
        remote_im=_image(remote);local_im=local[i]
        if remote_im.size!=local_im.size:raise RemoteContentMismatch(f'sticker {i+1} size changed')
        feature=_feature(remote_im);distance=np.mean(np.abs(features-feature),axis=1);best=int(np.argmin(distance))
        if best!=i and hashes[best]!=hashes[i]:raise RemoteContentMismatch(f'sticker {i+1} order or content mismatch')
        if float(distance[i])>3:raise RemoteContentMismatch(f'sticker {i+1} differs from source')
        maes=[];fractions=[]
        for bg in (0,255):
            delta=np.abs(_composite(local_im,bg)-_composite(remote_im,bg))
            maes.append(float(delta.mean()));fractions.append(float((delta>30).any(axis=2).mean()))
        if max(maes)>3 or max(fractions)>0.01:raise RemoteContentMismatch(f'sticker {i+1} failed full-image comparison')
        rows.append({'index':i+1,'remote_unique_id':current.file_unique_id,'remote_sha256':hashlib.sha256(remote).hexdigest(),
                     'local_sha256':hashes[i],'thumbnail_distance':float(distance[i]),'full_mae':max(maes),'large_diff_fraction':max(fractions)})
        if progress:progress(i+1,len(actual))
    return rows
