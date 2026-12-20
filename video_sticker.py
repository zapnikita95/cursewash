"""Censor every frame of a Telegram VP9 video sticker.

OCR is probabilistic. TGS is rendered and returned as a WebM video sticker.
"""
from __future__ import annotations
from fractions import Fraction
from pathlib import Path
import json
import gzip
import sys
import shutil
import subprocess
import tempfile
from PIL import Image
from image_censor import (censor_image, tesseract_ocr, blur_detected,
                          _nearby_rewrite_context, _rewrite_line_height,
                          _rewrite_protected_boxes, _rewrite_style_neighbors, _rewrite_punctuation_hint)

MAX_BYTES = 256 * 1024
FLAGS = getattr(subprocess, 'CREATE_NO_WINDOW', 0)

def _run(args):
    result = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            creationflags=FLAGS, timeout=180)
    if result.returncode:
        raise RuntimeError('FFmpeg/FFprobe failed: ' + result.stderr.decode('utf-8', 'replace')[-1000:])
    return result.stdout

def _probe(source):
    raw = _run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                '-show_entries', 'stream=codec_name,width,height,r_frame_rate,avg_frame_rate:format=duration',
                '-of', 'json', str(source)])
    info = json.loads(raw)
    if len(info.get('streams', [])) != 1:
        raise ValueError('Video sticker must contain a video stream.')
    stream = info['streams'][0]
    try:
        width, height = int(stream['width']), int(stream['height'])
        avg = stream.get('avg_frame_rate', '0/0')
        fps = Fraction(avg if avg not in ('0/0', '0', '0/1') else stream['r_frame_rate'])
        duration = float(info['format']['duration'])
    except (KeyError, ValueError, ZeroDivisionError) as exc:
        raise ValueError('Cannot read sticker dimensions, frame rate or duration.') from exc
    if stream.get('codec_name') != 'vp9':
        raise ValueError('Only VP9 WebM video stickers are supported.')
    if max(width, height) != 512 or min(width, height) > 512 or min(width, height) <= 0:
        raise ValueError('Sticker must fit 512x512 with one side exactly 512 pixels.')
    if width % 2 or height % 2:
        raise ValueError('Sticker dimensions must be even for VP9 alpha encoding.')
    if fps <= 0 or fps > 30 or not (0 < duration <= 3.01):
        raise ValueError('Video sticker must be at most 3 seconds and 30 frames per second.')
    audio = json.loads(_run(['ffprobe', '-v', 'error', '-select_streams', 'a',
                             '-show_entries', 'stream=index', '-of', 'json', str(source)]))
    if audio.get('streams'):
        raise ValueError('Video stickers with an audio stream are unsupported.')
    frameinfo = json.loads(_run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                                 '-show_entries', 'frame=best_effort_timestamp_time', '-of', 'json', str(source)]))
    try:
        times = [float(frame['best_effort_timestamp_time']) for frame in frameinfo['frames']]
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError('Cannot read all video frame timestamps.') from exc
    if not times or len(times) > 91:
        raise ValueError('Video sticker contains an invalid number of frames.')
    step = float(1 / fps)
    # WebM timestamps are quantized to milliseconds. Reject variable-rate files.
    if any(abs((t - times[0]) - i * step) > 0.003 for i, t in enumerate(times)):
        raise ValueError('Variable-frame-rate video stickers are not supported.')
    if abs(duration - len(times) * step) > step + 0.005:
        raise ValueError('Sticker frame count and duration are inconsistent.')
    return width, height, fps, duration, len(times)

def _decode(source, directory):
    directory.mkdir()
    _run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin', '-y',
          '-c:v', 'libvpx-vp9', '-i', str(source), '-map', '0:v:0', '-fps_mode', 'passthrough',
          str(directory / '%04d.png')])
    return sorted(directory.glob('*.png'))

def _censor_frame(source, destination, frame_censor):
    if frame_censor is censor_image:
        import inspect
        kwargs={'line_aware':True} if 'line_aware' in inspect.signature(frame_censor).parameters else {}
        report=frame_censor(source,destination,**kwargs)
    else:
        report=frame_censor(source,destination)
    if frame_censor is not censor_image:
        return report
    # Transparent WebM frames often have a small sticker in a large empty
    # canvas. Tesseract can misread those letters when it sees the whole frame.
    # Reuse the same image censor on the opaque-content crop as an extra pass.
    with Image.open(source) as image:
        rgba = image.convert('RGBA')
        bbox = rgba.getchannel('A').getbbox()
        if not bbox:
            return report
        left, top, right, bottom = bbox
        if (right-left)*(bottom-top) >= rgba.width*rgba.height*0.8:
            return report
        crop = rgba.crop(bbox)
    # The full image pass has already run both OCR engines. Tesseract on the
    # crop supplies an inexpensive second look at small outlined lettering.
    candidates = tesseract_ocr(crop)
    with Image.open(destination) as image:
        output = image.convert('RGBA')
    matches = []
    for item in candidates:
        # Tesseract returns locations relative to the cropped image. Both the
        # word rectangle and each glyph must be translated to the full frame.
        word = dict(item)
        word['x'] = float(item['x']) + left
        word['y'] = float(item['y']) + top
        if 'glyphs' in item:
            word['glyphs'] = [dict(glyph,
                left=glyph['left']+left, right=glyph['right']+left,
                top=glyph['top']+top, bottom=glyph['bottom']+top)
                for glyph in item['glyphs']]
        matched = blur_detected(output, word)
        if matched is not None:
            matches.append(matched)
    if matches:
        output.save(destination)
        report['censored'].extend(matches)
    return report

def censor_frame_baseline(source, destination, *, collect_rewrite=False):
    """Collect full-frame and transparent-crop OCR before any rewrite.

    This keeps the ordinary frame censor untouched. Candidate geometry and
    glyph coordinates returned from the crop are in full-frame coordinates.
    """
    if not collect_rewrite:
        return _censor_frame(source, destination, censor_image)
    report = censor_image(source, destination, collect_rewrite=True)
    with Image.open(source) as image:
        rgba = image.convert('RGBA')
    bbox = rgba.getchannel('A').getbbox()
    if not bbox:
        return report
    left, top, right, bottom = bbox
    if (right-left)*(bottom-top) >= rgba.width*rgba.height*0.8:
        return report
    words = []
    for item in tesseract_ocr(rgba.crop(bbox)):
        word = dict(item)
        word['x'] = float(item['x']) + left
        word['y'] = float(item['y']) + top
        if 'glyphs' in item:
            word['glyphs'] = [dict(glyph, left=glyph['left']+left, right=glyph['right']+left,
                                   top=glyph['top']+top, bottom=glyph['bottom']+top)
                              for glyph in item['glyphs']]
        words.append(word)
    with Image.open(destination) as image:
        output = image.convert('RGBA')
    matches = report.setdefault('censored', [])
    candidates = report.setdefault('rewrite_candidates', [])
    if not isinstance(matches, list) or not isinstance(candidates, list):
        raise ValueError('Invalid image censor report')
    def overlaps(a,b):
        area = max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
        smaller = min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1]))
        return smaller>0 and area/smaller>.4
    changed = False
    for word in words:
        x,y,w,h=(float(word[k]) for k in ('x','y','width','height'))
        if w<=0 or h<=0:continue
        word_box=[x,y,x+w,y+h]
        if any(isinstance(m,dict) and isinstance(m.get('box'),list) and len(m['box'])==4
               and overlaps(word_box,m['box']) for m in matches):
            continue
        matched = blur_detected(output, word)
        if matched is None:continue
        matches.append(matched);changed=True
        candidates.append({'text':str(word.get('text','')), 'word_box':word_box,
                           'blur_box':matched['box'],
                           'context':_nearby_rewrite_context(word,words,1,0),
                           'line_height':_rewrite_line_height(word,words,1,0),
                           'protected_boxes':_rewrite_protected_boxes(word,words,1,0),
                           'style_neighbors':_rewrite_style_neighbors(word,words,1,0),
                           'punctuation_hint':_rewrite_punctuation_hint(word,words,1,0),
                           'colour_variant':None})
    if changed:
        output.save(destination)
    return report


def make_rewrite_frame_censor(progress=None,diagnostic=None):
    """Reuse successful proposals and identical frames only within one job."""
    from collections import OrderedDict
    import copy
    proposal_cache = {}; frame_cache = OrderedDict(); frame_index = 0
    def censor(source, destination):
        nonlocal frame_index
        frame_index += 1
        def trace(event):
            if diagnostic:diagnostic(dict(event,frame=frame_index))
        from rewrite_pipeline import censor_and_rewrite
        source,destination=Path(source),Path(destination)
        if source.resolve()==destination.resolve() or destination.exists():
            raise FileExistsError('Output already exists or is the source file.')
        raw=source.read_bytes()
        if raw in frame_cache:
            data,report=frame_cache.pop(raw);frame_cache[raw]=(data,report)
            trace({'stage':'frame','outcome':'cache_hit'})
            destination.write_bytes(data);result=copy.deepcopy(report)
            result['source']=str(source);result['output']=str(destination)
            return result
        result=censor_and_rewrite(source,destination,censor_fn=censor_frame_baseline,line_aware=True,
                                  proposal_cache=proposal_cache,progress=progress,**({'diagnostic':trace} if diagnostic else {}))
        diagnostics=result.get('rewrite_diagnostics',{})
        from rewrite_pipeline import unresolved_rewrite_count
        trace({'stage':'frame','outcome':'partial' if unresolved_rewrite_count(result) else 'complete',**diagnostics})
        if (destination.is_file() and isinstance(diagnostics,dict) and
            not any(diagnostics.get(k,0) for k in ('unlocated','no_candidate','render_hold','verify_hold','exceptions'))):
            frame_cache[raw]=(destination.read_bytes(),copy.deepcopy(result))
            if len(frame_cache)>8:frame_cache.popitem(last=False)
        return result
    return censor


def censor_video_sticker(source, destination, *, frame_censor=censor_image, max_output_bytes=MAX_BYTES, progress=None):
    """Return frame and match counts; raise on unsupported input or incomplete output."""
    source, destination = Path(source), Path(destination)
    if not source.is_file(): raise FileNotFoundError('Input video sticker not found.')
    if source.resolve() == destination.resolve() or destination.exists():
        raise FileExistsError('Output already exists or is the source file.')
    if source.suffix.lower() != '.webm' or destination.suffix.lower() != '.webm':
        raise ValueError('Only WebM video stickers are supported; TGS is not supported.')
    if max_output_bytes <= 0: raise ValueError('Output limit must be positive.')
    width, height, fps, duration, expected = _probe(source)
    with tempfile.TemporaryDirectory(prefix='sticker-', dir=str(destination.parent)) as tmp:
        tmp = Path(tmp)
        frames = _decode(source, tmp / 'source')
        if len(frames) != expected: raise RuntimeError('Not all source frames were decoded.')
        outdir = tmp / 'processed'
        outdir.mkdir()
        censored_count = 0; rewrite_unresolved = 0
        from rewrite_pipeline import unresolved_rewrite_count
        for index, frame in enumerate(frames, 1):
            result = _censor_frame(frame, outdir / frame.name, frame_censor)
            if not (outdir / frame.name).is_file(): raise RuntimeError('A frame was not processed.')
            censored_count += len(result.get('censored', []))
            rewrite_unresolved += unresolved_rewrite_count(result)
            if progress is not None: progress(index, expected)
        staged = tmp / 'result.webm'
        fit = False
        for crf in (30, 40, 50):
            _run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin', '-y',
                  '-framerate', str(fps), '-i', str(outdir / '%04d.png'), '-an',
                  '-c:v', 'libvpx-vp9', '-pix_fmt', 'yuva420p', '-auto-alt-ref', '0',
                  '-b:v', '0', '-crf', str(crf), '-deadline', 'good', str(staged)])
            if staged.stat().st_size <= max_output_bytes:
                fit = True
                break
        if not fit:
            raise ValueError('Processed video sticker exceeds the 256 KB limit.')
        _, _, outfps, outduration, outcount = _probe(staged)
        if outfps != fps or outcount != expected or abs(outduration - duration) > float(1/fps) + 0.005:
            raise RuntimeError('Output frame count, frame rate or duration changed.')
        checked = _decode(staged, tmp / 'verify')
        if len(checked) != expected: raise RuntimeError('Output verification missed frames.')
        for expected_frame, actual_frame in zip(sorted(outdir.glob('*.png')), checked):
            with Image.open(expected_frame) as original, Image.open(actual_frame) as output:
                before = original.convert('RGBA').getchannel('A').getextrema()
                after = output.convert('RGBA').getchannel('A').getextrema()
                if before[0] < 255 and after[0] == 255:
                    raise RuntimeError('Output lost transparency in a frame.')
                if before[1] > 0 and after[1] == 0:
                    raise RuntimeError('Output frame lost visible content.')
        with destination.open('xb') as dest, staged.open('rb') as src:
            shutil.copyfileobj(src, dest)
    return {'output': str(destination), 'frames': expected, 'fps': float(fps),
            'duration': duration, 'censored': censored_count, 'rewrite_unresolved':rewrite_unresolved}


def censor_tgs_sticker(source, destination, *, frame_censor=censor_image, max_output_bytes=MAX_BYTES, progress=None):
    """Render and censor every TGS frame; encode to a Telegram WebM sticker.

    Source TGS animations at 60 fps are output at 30 fps because Telegram
    video stickers allow at most 30 fps. This changes format and smoothness.
    """
    source, destination = Path(source), Path(destination)
    if not source.is_file(): raise FileNotFoundError('Input TGS sticker not found.')
    if source.resolve() == destination.resolve() or destination.exists():
        raise FileExistsError('Output already exists or is the source file.')
    if source.suffix.lower() != '.tgs' or destination.suffix.lower() != '.webm':
        raise ValueError('Input must be TGS and output must be WebM.')
    if max_output_bytes <= 0: raise ValueError('Output limit must be positive.')
    try:
        with gzip.open(source, 'rb') as f:
            raw = f.read(4 * 1024 * 1024 + 1)
        if len(raw) > 4 * 1024 * 1024: raise ValueError('TGS content is too large.')
        data = json.loads(raw.decode('utf-8'))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError('TGS file is invalid.') from exc
    if not isinstance(data, dict): raise ValueError('TGS JSON must be an object.')
    # Telegram TGS has no external image/font assets. Never load local paths or URLs.
    if any(isinstance(asset, dict) and (asset.get('p') or asset.get('u')) for asset in data.get('assets', [])):
        raise ValueError('TGS external assets are not supported.')
    vendor = str(Path(__file__).resolve().parent / 'vendor')
    if vendor not in sys.path: sys.path.insert(0, vendor)
    try:
        from rlottie_python import LottieAnimation
    except (ImportError, OSError) as exc:
        raise RuntimeError('TGS renderer is unavailable.') from exc
    with tempfile.TemporaryDirectory(prefix='sticker-tgs-', dir=str(destination.parent)) as temp:
        temp = Path(temp)
        original = temp / 'source'; original.mkdir()
        processed = temp / 'processed'; processed.mkdir()
        with LottieAnimation.from_data(json.dumps(data, ensure_ascii=False)) as animation:
            if not animation.animation_p: raise ValueError('TGS animation could not be decoded.')
            width, height = animation.lottie_animation_get_size()
            fps = animation.lottie_animation_get_framerate()
            duration = animation.lottie_animation_get_duration()
            if (width, height) != (512, 512): raise ValueError('TGS dimensions must be 512x512.')
            if fps not in (30, 60) or not (0 < duration <= 3.001):
                raise ValueError('TGS must be at 30 or 60 fps and at most 3 seconds.')
            frame_count = round(duration * fps)
            if frame_count < 1 or frame_count > 180: raise ValueError('TGS frame count is invalid.')
            masked = 0; rewrite_unresolved = 0
            from rewrite_pipeline import unresolved_rewrite_count
            for i in range(frame_count):
                src = original / f'{i+1:04d}.png'
                dst = processed / f'{i+1:04d}.png'
                animation.render_pillow_frame(i).save(src)
                report = _censor_frame(src, dst, frame_censor)
                if not dst.is_file(): raise RuntimeError('A TGS frame was not processed.')
                masked += len(report.get('censored', []))
                rewrite_unresolved += unresolved_rewrite_count(report)
                if progress is not None: progress(i + 1, frame_count)
        staged = temp / 'result.webm'
        fit = False
        for crf in (30, 40, 50):
            cmd = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin', '-y',
                   '-framerate', str(int(fps)), '-i', str(processed / '%04d.png'), '-an']
            if fps == 60: cmd += ['-vf', 'fps=30']
            cmd += ['-c:v', 'libvpx-vp9', '-pix_fmt', 'yuva420p', '-auto-alt-ref', '0',
                    '-b:v', '0', '-crf', str(crf), '-deadline', 'good', str(staged)]
            _run(cmd)
            if staged.stat().st_size <= max_output_bytes:
                fit = True
                break
        if not fit: raise ValueError('Processed video sticker exceeds the 256 KB limit.')
        _, _, outfps, outduration, outcount = _probe(staged)
        targetfps = 30
        if outfps != targetfps or abs(outduration - duration) > (1/30 + 0.005):
            raise RuntimeError('Output video duration or frame rate is incorrect.')
        checked = _decode(staged, temp / 'verify')
        if len(checked) != outcount: raise RuntimeError('Output verification missed frames.')
        for i, outframe in enumerate(checked):
            # At 60→30 fps FFmpeg chooses one of each pair; both source frames
            # were independently censored before dropping either one.
            source_index = min(frame_count - 1, i * (2 if fps == 60 else 1))
            with Image.open(processed / f'{source_index+1:04d}.png') as expected, Image.open(outframe) as actual:
                before = expected.convert('RGBA').getchannel('A').getextrema()
                after = actual.convert('RGBA').getchannel('A').getextrema()
                if before[0] < 255 and after[0] == 255:
                    raise RuntimeError('Output lost transparency in a frame.')
                if before[1] > 0 and after[1] == 0:
                    raise RuntimeError('Output frame lost visible content.')
        with destination.open('xb') as dest, staged.open('rb') as src:
            shutil.copyfileobj(src, dest)
    return {'output': str(destination), 'source_format': 'tgs', 'output_format': 'webm',
            'source_frames': frame_count, 'frames': outcount, 'source_fps': fps,
            'fps': float(outfps), 'duration': duration, 'censored': masked, 'rewrite_unresolved':rewrite_unresolved}
