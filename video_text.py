"""Frame-by-frame text censorship preserving original video timestamps."""
from fractions import Fraction
from pathlib import Path
import json, shutil, subprocess, tempfile
import av
from PIL import Image
from image_censor import censor_image

FLAGS=getattr(subprocess,'CREATE_NO_WINDOW',0)
def run(args,timeout=300):
    p=subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.PIPE,creationflags=FLAGS,timeout=timeout)
    if p.returncode:raise RuntimeError('Ошибка обработки видео: '+p.stderr.decode('utf8','replace')[-1000:])
    return p.stdout

def inspect_video(source):
    info=json.loads(run(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height,avg_frame_rate','-show_entries','frame=best_effort_timestamp_time','-of','json',str(source)]))
    try:
        stream=info['streams'][0];fps=Fraction(stream['avg_frame_rate'])
        times=[float(f['best_effort_timestamp_time']) for f in info['frames']]
    except (KeyError,IndexError,ValueError,TypeError,ZeroDivisionError) as e:raise ValueError('Не удалось определить кадры видео') from e
    if not times or fps <= 0 or len(times)>100000: raise ValueError('Неподдерживаемые параметры видео')
    if any(b<=a for a,b in zip(times,times[1:])):raise ValueError('У видео повторяются временные метки кадров')
    return fps,times

def censor_video_text(source,destination,*,frame_censor=censor_image,progress=None):
    source,destination=Path(source),Path(destination)
    if not source.is_file():raise FileNotFoundError('Видео не найдено')
    if source.resolve()==destination.resolve() or destination.exists():raise FileExistsError('Файл результата уже существует')
    if source.suffix.lower()!='.mp4' or destination.suffix.lower()!='.mp4':raise ValueError('Для надписей поддерживается MP4')
    fps,times=inspect_video(source);count=len(times);found=0
    with tempfile.TemporaryDirectory(prefix='video-text-',dir=str(destination.parent)) as td:
        td=Path(td);silent=td/'silent.mp4';stage=td/'result.mp4'
        srcframe=td/'source.png';dstframe=td/'processed.png'
        with av.open(str(source)) as input_video, av.open(str(silent),'w') as output_video:
            incoming=input_video.streams.video[0]
            if incoming.width%2 or incoming.height%2:raise ValueError('Ширина и высота видео должны быть чётными')
            outgoing=output_video.add_stream('libx264',rate=fps)
            outgoing.width=incoming.width;outgoing.height=incoming.height;outgoing.pix_fmt='yuv420p'
            outgoing.time_base=incoming.time_base
            outgoing.codec_context.time_base=incoming.time_base
            seen=0
            for frame in input_video.decode(incoming):
                if frame.pts is None or seen>=count:raise RuntimeError('Не удалось сохранить время кадра')
                frame.to_image().save(srcframe)
                if dstframe.exists():dstframe.unlink()
                result=frame_censor(srcframe,dstframe,line_aware=True) if frame_censor is censor_image else frame_censor(srcframe,dstframe)
                if not dstframe.is_file():raise RuntimeError('Один из кадров не обработан')
                found+=len(result.get('censored',[]))
                with Image.open(dstframe) as image: processed=av.VideoFrame.from_image(image.convert('RGB'))
                processed.pts=frame.pts;processed.time_base=frame.time_base
                for packet in outgoing.encode(processed):output_video.mux(packet)
                seen+=1
                if progress:progress(seen,count)
            for packet in outgoing.encode():output_video.mux(packet)
        if seen!=count:raise RuntimeError('Не все кадры видео обработаны')
        run(['ffmpeg','-hide_banner','-loglevel','error','-nostdin','-y','-i',str(silent),'-i',str(source),'-map','0:v:0','-map','1:a?','-map_metadata','1','-c:v','copy','-c:a','aac',str(stage)],timeout=1200)
        outfps,outtimes=inspect_video(stage)
        if len(outtimes)!=count:raise RuntimeError('Число кадров изменилось')
        first_in,first_out=times[0],outtimes[0]
        if any(abs((a-first_in)-(b-first_out))>0.02 for a,b in zip(times,outtimes)):
            raise RuntimeError('Временные метки кадров изменились')
        with destination.open('xb') as dst,stage.open('rb') as src:shutil.copyfileobj(src,dst)
    return {'output':str(destination),'frames':count,'censored':found,'fps':float(fps)}
