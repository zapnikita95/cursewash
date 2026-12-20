"""Russian profanity audio censor using word timestamps and FFmpeg."""
from pathlib import Path
import os
import shutil
import subprocess
import tempfile

from russian_profanity import is_profanity

MODEL = None

def intervals_from_segments(segments, padding=0.12):
    found = []
    counts = {}
    for segment in segments:
        for word in segment.words or []:
            if getattr(word, 'force_censor', False) or is_profanity(word.word):
                start = max(0.0, float(word.start) - padding)
                end = float(word.end) + padding
                if end > start:
                    found.append((start, end))
                    key = 'спорный фрагмент' if getattr(word, 'force_censor', False) else word.word.strip()
                    counts[key] = counts.get(key, 0) + 1
    merged = []
    for start, end in sorted(found):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged, counts

def censor_audio(source, destination, model_path=MODEL, model=None, progress=None):
    source, destination = Path(source), Path(destination)
    if not source.is_file():
        raise FileNotFoundError('Файл не найден')
    if destination.exists() or source.resolve() == destination.resolve():
        raise FileExistsError('Файл результата уже существует')
    if not shutil.which('ffmpeg'):
        raise RuntimeError('Не найден FFmpeg')
    if model is None:
        from scribe_client import ScribeModel
        model = ScribeModel()
    segments, _ = model.transcribe(str(source), language='ru', word_timestamps=True, vad_filter=False, beam_size=5, progress_callback=progress)
    intervals, counts = intervals_from_segments(segments)
    is_video = source.suffix.lower() == '.mp4'
    expected = '.mp4' if is_video else '.mp3'
    if destination.suffix.lower() != expected:
        raise ValueError('Неверное расширение файла результата')
    if progress: progress('Собираю файл', 0, 0)
    # No output is published until FFmpeg succeeds; temporary file is on the same volume.
    with tempfile.TemporaryDirectory(prefix='cursebeep-', dir=str(destination.parent)) as temp:
        staged = Path(temp) / ('output' + expected)
        cmd = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin', '-y', '-i', str(source)]
        if intervals:
            expr = '+'.join(f'between(t,{start:.3f},{end:.3f})' for start, end in intervals)
            filters = (f"[0:a:0]volume=0:enable='{expr}'[quiet];"
                       f"sine=frequency=1000:sample_rate=44100,volume=0.25,"
                       f"volume=0:enable='not({expr})'[tone];"
                       "[quiet][tone]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[a]")
            cmd += ['-filter_complex', filters, '-map', '[a]']
        else:
            cmd += ['-map', '0:a:0']
        if is_video:
            cmd += ['-map', '0:v:0', '-c:v', 'copy', '-c:a', 'aac']
        else:
            cmd += ['-c:a', 'libmp3lame', '-q:a', '2']
        cmd += [str(staged)]
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace', creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        if proc.returncode:
            raise RuntimeError('Ошибка FFmpeg: ' + proc.stderr[-2500:])
        # Exclusive destination creation avoids replacing an existing file.
        with destination.open('xb') as output, staged.open('rb') as result:
            shutil.copyfileobj(result, output)
    return intervals, counts

