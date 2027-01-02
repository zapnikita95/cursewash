"""Private local Telegram bot for CurseBeep."""
from pathlib import Path
from types import SimpleNamespace
from functools import wraps
from concurrent.futures import ThreadPoolExecutor
import hashlib, hmac, json, math, os, re, secrets, sys, tempfile, threading, time
import telebot, win32crypt
from telebot import types
from image_censor import censor_image
from audio_censor import censor_audio, MODEL
from russian_profanity import profanity_level, use_profanity_level

ROOT = Path(__file__).resolve().parent
STATE = ROOT / '.bot-state.json'
TOKEN = ROOT / '.bot-secret.dpapi'
MAX_FILE = 20 * 1024 * 1024
# Increment when OCR, profanity rules, sticker rendering or naming changes.
PACK_PROCESSING_VERSION = 50
BOT_DESCRIPTION = ('Привет! 👋 Я помогу убрать мат из стикеров, картинок, видео и аудио.\n\n'
                   'Пришли файл или ссылку на стикерпак — верну обработанный результат. '
                   'Каждый день доступно 10 обработок ✨')
BOT_SHORT_DESCRIPTION = 'Уберу мат из стикеров, картинок, видео и аудио ✨'
model = None
_rewrite_log_lock = threading.Lock()

def new_rewrite_trace(kind):
    """Privacy-safe, bounded local processing journal with correlated attempts."""
    job_id = secrets.token_hex(8)
    started = time.monotonic()
    def trace(info):
        event = dict(info, job_id=job_id, media=kind, version=PACK_PROCESSING_VERSION,
                     timestamp=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                     job_elapsed_s=round(time.monotonic()-started, 3))
        try:
            with _rewrite_log_lock:
                path = ROOT / 'rewrite-jobs.jsonl'
                if path.exists() and path.stat().st_size >= 20*1024*1024:
                    path.replace(ROOT / 'rewrite-jobs.previous.jsonl')
                with path.open('a', encoding='utf8') as stream:
                    stream.write(json.dumps(event,ensure_ascii=True)+'\n')
        except OSError as exc:
            print('rewrite journal error:',type(exc).__name__,flush=True)
    trace({'stage':'job','outcome':'started'})
    return trace

SUPPORT = 'Если не получится, напиши создателю: https://t.me/zapnikita95'
REWRITE_PARTIAL = 'Не все слова удалось заменить. Оставшиеся скрыты размытием.'
PUBLIC_ERRORS = {
    'unknown': 'Не получилось обработать файл — попробуй ещё раз. ' + SUPPORT,
    'unknown_start': 'Не получилось запустить бота — попробуй ещё раз. ' + SUPPORT,
    'unknown_action': 'Не получилось выполнить запрос — попробуй ещё раз. ' + SUPPORT,
    'unknown_settings': 'Не получилось сохранить настройку — попробуй ещё раз. ' + SUPPORT,
    'unknown_stats': 'Не получилось открыть статистику — попробуй ещё раз. ' + SUPPORT,
    'too_large': 'Файл больше 20 МБ. Попробуй сжать его и отправить снова.',
    'bad_sticker': 'Не получилось открыть стикер. Попробуй прислать его ещё раз или выбрать другой.',
    'cloud_disabled': 'Дополнительная проверка выключена. Включи её в настройках или отправь файл без неё.',
    'cloud_failed': 'Не получилось дополнительно проверить картинку. Попробуй ещё раз или отключи проверку. ' + SUPPORT,
    'pack_type': 'Пока я умею обрабатывать обычные стикерпаки. Пришли ссылку на такой набор.',
    'pack_size': 'Я могу обработать набор от 1 до 120 стикеров. Пришли другой набор.',
    'pack_open': 'Не получилось открыть стикерпак — проверь ссылку и попробуй ещё раз. ' + SUPPORT,
    'pack_wait': 'Этот стикерпак пока не получается обработать. ' + SUPPORT,
    'pack_changed': 'Стикерпак изменился, и я не могу продолжить его обработку. ' + SUPPORT,
    'pack_check': 'Пока не получилось проверить готовый набор. Попробуй отправить ссылку ещё раз. ' + SUPPORT,
    'pack_retry': 'Не получилось собрать набор — отправь ссылку ещё раз, готовые стикеры сохранены. ' + SUPPORT,
    'pack_cleanup': 'Не получилось завершить набор. ' + SUPPORT,
    'pack_empty': 'Фильтр исключил все стикеры, поэтому новый набор не создан.',
    'family_check_failed': 'Не получилось проверить содержание стикеров, поэтому новый набор пока не создан. Попробуй обработать его позже.',
}


def sticker_pack_name(source_name, bot_name, nonce=None):
    """Construct a readable Telegram short name with collision entropy."""
    if not re.fullmatch(r'[A-Za-z0-9_]+', str(bot_name)) or '__' in bot_name or bot_name.startswith('_'):
        raise ValueError('Invalid bot username')
    token = secrets.token_hex(6) if nonce is None else str(nonce)
    if not re.fullmatch(r'[0-9a-f]{12}', token):
        raise ValueError('Invalid name nonce')
    slug = re.sub(r'_+', '_', re.sub(r'[^A-Za-z0-9_]', '', str(source_name))).strip('_')
    if not slug or not slug[0].isalpha():
        slug = 'pack' + slug
    suffix = '_cursewash_' + token + '_by_' + bot_name
    available = 64 - len(suffix)
    if available < 1:
        raise ValueError('Bot username is too long')
    slug = slug[:available].rstrip('_') or 'p'
    return slug + suffix


def sticker_pack_title(original_title):
    """Keep the source title and reserve space for the visible suffix."""
    suffix = ' — без мата'
    title = str(original_title or '').strip() or 'Стикеры'
    # UTF-16 accounting is conservative for Telegram clients and never splits
    # a surrogate pair; the suffix must be present even for very long titles.
    budget = 64 - len(suffix.encode('utf-16-le')) // 2
    result = []
    for char in title:
        units = len(char.encode('utf-16-le')) // 2
        if units > budget: break
        result.append(char); budget -= units
    head = ''.join(result).rstrip() or 'Стикеры'
    return head + suffix


class PublicError(ValueError):
    """A code for explicitly reviewed messages; never stores upstream text."""
    def __init__(self, code, *, index=None, total=None, link=None):
        super().__init__(code)
        self.code, self.index, self.total, self.link = code, index, total, link


def public_error_text(error, context='file'):
    if not isinstance(error, PublicError):
        return PUBLIC_ERRORS.get('unknown_' + context, PUBLIC_ERRORS['unknown'])
    if error.code == 'pack_item' and type(error.index) is int and type(error.total) is int and 1 <= error.index <= error.total <= 120:
        return f'Не получилось обработать стикер {error.index} из {error.total}. Отправь ссылку ещё раз — готовые стикеры сохранены. ' + SUPPORT
    if error.code == 'pack_ready' and isinstance(error.link, str) and re.fullmatch(r'https://t\.me/addstickers/[A-Za-z0-9_]{1,64}', error.link):
        return 'Набор готов! Вот ссылка: ' + error.link
    return PUBLIC_ERRORS.get(error.code, PUBLIC_ERRORS['unknown'])


def log_problem(stage, error):
    """Keep exception types for diagnosis without logging upstream messages."""
    seen=set()
    names=[]
    while error is not None and id(error) not in seen and len(names)<5:
        seen.add(id(error))
        tb=error.__traceback__
        while tb is not None and tb.tb_next is not None:
            tb=tb.tb_next
        location=''
        if tb is not None:
            frame=tb.tb_frame
            filename=Path(frame.f_code.co_filename).name
            location=f' ({filename}:{tb.tb_lineno}/{frame.f_code.co_name})'
        names.append(type(error).__name__+location)
        error=error.__cause__
    print(stage + ' error: ' + ' <- '.join(names), flush=True)


def load_state():
    return json.loads(STATE.read_text(encoding='utf8'))

def save_state(data):
    tmp = STATE.with_suffix('.tmp')
    tmp.write_text(json.dumps(data), encoding='utf8')
    os.replace(tmp, STATE)

_capture_lock = threading.Lock()

def capture_owner_sample(source, user_id, media_format):
    """Capture one explicitly requested owner sample locally for diagnosis."""
    folder = ROOT / '.production-diagnostics'
    request = folder / 'capture-next.json'
    if not request.is_file():
        return False
    try:
        with _capture_lock:
            if not request.is_file() or user_id != load_state().get('owner'):
                return False
            data = json.loads(request.read_text(encoding='utf8'))
            expires = data.get('expires_at')
            if not isinstance(expires, (int, float)) or not time.time() < expires <= time.time()+900:
                request.unlink(missing_ok=True)
                return False
            suffix = Path(source).suffix.lower()
            if suffix not in ('.webp', '.webm', '.tgs', '.png') or media_format not in ('static', 'video', 'animated'):
                return False
            basename = 'sample-' + str(time.time_ns())
            target = folder / (basename + suffix)
            with target.open('xb') as f:
                f.write(Path(source).read_bytes())
            meta = {'file':target.name,'format':media_format,'captured_at':time.time()}
            (folder / (basename + '.json')).write_text(json.dumps(meta),encoding='utf8')
            request.unlink(missing_ok=True)
            print('owner diagnostic sample saved:', media_format, flush=True)
            return True
    except (OSError,ValueError,TypeError,KeyError) as exc:
        print('owner diagnostic sample failed:',type(exc).__name__,flush=True)
        return False

def init_claim():
    if STATE.exists(): raise RuntimeError('Bot state already exists')
    claim = secrets.token_urlsafe(18)
    save_state({'owner': None, 'claim_hash': hashlib.sha256(claim.encode()).hexdigest()})
    print(claim)

def keyboard():
    k = types.ReplyKeyboardMarkup(resize_keyboard=True)
    k.row('Картинка', 'Видео и аудио')
    k.row('Стикер', 'Стикерпак')
    k.row('Надписи на видео')
    k.row('Облачная проверка')
    k.row('⚙️ Настройки', 'Семейный фильтр')
    return k

def progress_bar(done, total, width=10):
    if total <= 0 or done < 0 or done > total:
        raise ValueError('Invalid progress values')
    filled = (done * width) // total
    return '█' * filled + '░' * (width - filled) + f' {done}/{total}'


def download_activity(index):
    """An indeterminate moving segment: no percentage or completion implied."""
    frames = ('▰▰▱▱▱▱▱▱', '▱▰▰▱▱▱▱▱', '▱▱▰▰▱▱▱▱',
              '▱▱▱▰▰▱▱▱', '▱▱▱▱▰▰▱▱', '▱▱▱▱▱▰▰▱',
              '▱▱▱▱▱▱▰▰', '▱▱▱▱▱▰▰▱', '▱▱▱▱▰▰▱▱',
              '▱▱▱▰▰▱▱▱', '▱▱▰▰▱▱▱▱', '▱▰▰▱▱▱▱▱')
    return frames[index % len(frames)]


def remaining_bounds(elapsed, done, total):
    """Wide provisional bounds based only on observed completed work."""
    if not (isinstance(done, int) and isinstance(total, int) and 0 < done < total and elapsed > 0):
        return None
    estimate = elapsed * (total-done) / done
    return max(1.0, estimate * .5), max(3.0, estimate * 2.0)


def format_remaining(bounds, elapsed=0):
    if bounds is None:
        return ''
    low, high = (max(0, number-elapsed) for number in bounds)
    if high <= 0:
        return 'Занимает дольше ожидаемого; продолжаю обработку.'
    if high >= 120:
        return f'Осталось примерно {max(1,math.floor(low/60))}–{max(1,math.ceil(high/60))} мин. Сборка и отправка отдельно.'
    return f'Осталось примерно {math.floor(low)}–{math.ceil(high)} с. Сборка и отправка отдельно.'


class VideoEstimator:
    """Exclude the once-per-file scout and wait for steady frame throughput."""
    def __init__(self):
        self.first = None

    def update(self, done, total, now):
        if self.first is None or done <= 1:
            self.first = (done, now)
            return None
        start, timestamp = self.first
        if done-start < 24 or now-timestamp < 1:
            return None
        return remaining_bounds(now-timestamp, done-start, total-start)


class AudioEstimator:
    def __init__(self):
        self.started = None
        self.chunk_started = None

    def update(self, stage, done, total, now):
        if stage == 'Распознаю звук':
            self.started = self.chunk_started = now
            return None
        if self.started is None or not isinstance(done, int) or not isinstance(total, int) or total <= 0:
            return None
        if stage == 'Проверяю перекрывающиеся голоса':
            # Scribe has completed; its observed duration informs a deliberately
            # wide bound for Gemini and the remaining 30-second chunks.
            spent = max(0.1, now-self.chunk_started)
            rest = max(0, total-done-1)
            return max(1., spent*.5)+rest*2., max(8., spent*3.)+rest*15.
        if stage == 'Обработаны фрагменты звука':
            self.chunk_started = now
            return remaining_bounds(now-self.started, done, total)
        return None

class PackIdentityMismatch(Exception):
    pass

def verify_pack_identity(actual, entries):
    if len(actual) != len(entries):
        raise RuntimeError('Created set has a different number of stickers.')
    for index, (current, entry) in enumerate(zip(actual, entries), 1):
        item = entry[2]
        expected = item.get('uploaded_unique_id')
        received = getattr(current, 'file_unique_id', None)
        current_format = 'video' if getattr(current, 'is_video', False) else 'animated' if getattr(current, 'is_animated', False) else 'static'
        if not expected or not received or expected != received or current_format != item['format']:
            raise PackIdentityMismatch(f'Sticker {index} identity or format is not confirmed')

def verify_pack_with_proof(bot, actual, entries, progress=None):
    """Strict IDs first; compare all static content when Telegram re-encodes.

    Fresh remote IDs and local SHA values are checked on each call. If strict
    IDs differ, the verifier downloads static files again; old proof is not
    treated as evidence of the current remote content.
    """
    if len(actual) != len(entries) or not actual:
        raise RuntimeError('Created set has a different number of stickers.')
    try:
        verify_pack_identity(actual, entries)
    except PackIdentityMismatch:
        static_indices = []
        for index, (current, entry) in enumerate(zip(actual, entries)):
            item = entry[2]
            current_format = 'video' if getattr(current, 'is_video', False) else 'animated' if getattr(current, 'is_animated', False) else 'static'
            remote_id = getattr(current, 'file_unique_id', None)
            if not remote_id or current_format != item['format']:
                raise PackIdentityMismatch(f'Sticker {index+1} format or remote ID is not confirmed')
            if item['format'] == 'static':
                static_indices.append(index)
            elif not item.get('uploaded_unique_id') or item['uploaded_unique_id'] != remote_id:
                raise PackIdentityMismatch(f'Video sticker {index+1} identity is not confirmed')
        if not static_indices:
            raise PackIdentityMismatch('No static stickers can be verified by content')
        from remote_pack_verify import verify_remote_static
        static_actual = [actual[i] for i in static_indices]
        static_entries = [entries[i] for i in static_indices]
        try:
            rows = verify_remote_static(bot, static_actual, static_entries, progress=progress)
        except Exception as exc:
            raise PackIdentityMismatch('Static sticker content verification failed') from exc
        if len(rows) != len(static_indices):
            raise PackIdentityMismatch('Incomplete static sticker verification')
        proof_rows = []
        for ordinal, (index, row) in enumerate(zip(static_indices, rows), 1):
            current, entry = actual[index], entries[index]
            item = entry[2]
            if (row.get('index') != ordinal or row.get('remote_unique_id') != current.file_unique_id or
                row.get('local_sha256') != item['sha256'] or
                not re.fullmatch(r'[0-9a-f]{64}', str(row.get('remote_sha256','')))):
                raise PackIdentityMismatch(f'Invalid content proof for sticker {index+1}')
            proof_rows.append(dict(row, index=index+1, remote_file_id=current.file_id))
        video_rows = [{'index':i+1,'remote_unique_id':actual[i].file_unique_id,
                       'remote_file_id':actual[i].file_id,'local_sha256':entries[i][2]['sha256'],
                       'method':'unique_id'} for i in range(len(actual)) if i not in static_indices]
        return {'version':1, 'method':'static_content_and_strict_video_ids',
                'size':len(actual), 'items':sorted(proof_rows+video_rows,key=lambda x:x['index'])}
    return {'version':1, 'method':'unique_ids', 'size':len(actual),
            'items':[{'index':i+1,'remote_unique_id':current.file_unique_id,
                      'remote_file_id':current.file_id,'local_sha256':entry[2]['sha256']}
                     for i,(current,entry) in enumerate(zip(actual,entries))]}

class JobDispatcher:
    """Independent bounded workers so long jobs cannot occupy short-job slots."""
    DEFAULT_LANES = {'static': (2, 32), 'animation': (2, 8), 'audio': (1, 8), 'pack': (1, 8)}

    def __init__(self, lanes=None):
        self.lanes = dict(lanes or self.DEFAULT_LANES)
        self._guard = threading.Lock()
        self._pending = {lane: 0 for lane in self.lanes}
        self._pools = {lane: ThreadPoolExecutor(max_workers=workers, thread_name_prefix='cursewash-'+lane)
                       for lane,(workers,_) in self.lanes.items()}

    def reserve(self, lane):
        """Reserve capacity before charging quota; return queued position or None."""
        with self._guard:
            workers, capacity = self.lanes[lane]
            current = self._pending[lane]
            if current >= capacity:
                return None
            self._pending[lane] += 1
            return max(0,current-workers+1)

    def release(self,lane):
        with self._guard:
            self._pending[lane] -= 1

    def submit(self,lane,fn):
        def invoke():
            try:
                fn()
            finally:
                self.release(lane)
        return self._pools[lane].submit(invoke)

    def shutdown(self):
        for pool in self._pools.values():
            pool.shutdown(wait=True)


class Progress:
    """One editable status message, updated only with observed stages/counts."""
    def __init__(self, bot, message, sent=None, initial_text='Готовлю обработку…'):
        self.bot, self.chat_id = bot, message.chat.id
        if sent is None:
            if getattr(message, 'message_id', None) is None:
                sent = bot.send_message(self.chat_id, initial_text)
            else:
                sent = bot.reply_to(message, initial_text)
        self.message_id = sent.message_id
        self.last_text = initial_text
        self.last_at = 0.0
        self._edit_lock = threading.Lock()
        self._estimate = None
        self._activity_index = 0
        self._stop = threading.Event()
        self._pulse_thread = threading.Thread(target=self._pulse, daemon=True)
        self._pulse_thread.start()

    def _pulse(self):
        # A moving activity indicator, not an invented percentage.
        dots = ('· · ·', '• · ·', '· • ·', '· · •')
        while not self._stop.wait(2):
            with self._edit_lock:
                if self._stop.is_set():
                    return
                if time.monotonic() - self.last_at < 1.5:
                    continue
                try:
                    self._activity_index += 1
                    text = self._render(self.last_text, time.monotonic())
                    if not self.last_text.startswith('Скачиваю файл'):
                        text += '\n' + dots[self._activity_index % len(dots)]
                    self.bot.edit_message_text(text,
                                               chat_id=self.chat_id, message_id=self.message_id)
                except Exception as exc:
                    print('progress activity error:', type(exc).__name__, flush=True)

    def _stop_pulse(self):
        self._stop.set()
        self._pulse_thread.join(timeout=5)

    def set_estimate(self, bounds):
        with self._edit_lock:
            self._estimate = (bounds, time.monotonic()) if bounds is not None else None

    def _render(self, text, now):
        if self._estimate is not None:
            bounds, started = self._estimate
            suffix = format_remaining(bounds, max(0, now-started))
            text = text + ('\n' + suffix if suffix else '')
        if text.startswith('Скачиваю файл'):
            return '⬇️ ' + text + '\n' + download_activity(self._activity_index)
        return text

    def update(self, text, force=False):
        with self._edit_lock:
            now = time.monotonic()
            if text == self.last_text or (not force and now - self.last_at < 1.0):
                return
            try:
                self._activity_index = 0
                self.bot.edit_message_text(self._render(text, now), chat_id=self.chat_id, message_id=self.message_id)
                self.last_text, self.last_at = text, now
            except Exception as exc:
                print('progress edit error:', type(exc).__name__, flush=True)

    def finish(self):
        self._stop_pulse()
        try:
            self.bot.delete_message(self.chat_id, self.message_id)
        except Exception as exc:
            print('progress delete error:', type(exc).__name__, flush=True)
            try:
                self.bot.edit_message_text('Готово.', chat_id=self.chat_id, message_id=self.message_id)
            except Exception:
                pass

    def fail(self, error):
        text = public_error_text(error)
        self._stop_pulse()
        try:
            self.bot.edit_message_text(text, chat_id=self.chat_id, message_id=self.message_id)
        except Exception as exc:
            print('progress error update failed:', type(exc).__name__, flush=True)
            self.bot.send_message(self.chat_id, text)

def main(resume_pack=None, *, dispatcher=None):
    global model
    token = win32crypt.CryptUnprotectData(TOKEN.read_bytes(), None, None, None, 0)[1].decode()
    bot = telebot.TeleBot(token, threaded=True)
    state_lock = threading.Lock()
    pack_choice_lock = threading.Lock()
    pending_pack_choices = {}
    dispatcher = dispatcher if dispatcher is not None else JobDispatcher()

    def safe_message(fn):
        @wraps(fn)
        def guarded(msg):
            try:
                return fn(msg)
            except Exception as exc:
                log_problem('handler', exc)
                try:
                    if msg.chat.type == 'private' and msg.from_user and msg.chat.id == msg.from_user.id:
                        context = {'start':'start', 'stats':'stats', 'users':'stats', 'text':'action'}.get(fn.__name__, 'file')
                        bot.reply_to(msg, public_error_text(exc, context))
                except Exception:
                    print('handler reply failed', flush=True)
        return guarded

    def safe_callback(fn):
        @wraps(fn)
        def guarded(call):
            try:
                return fn(call)
            except Exception as exc:
                log_problem('callback', exc)
                try:
                    bot.answer_callback_query(call.id, 'Не получилось сохранить настройку. Попробуй ещё раз.', show_alert=True)
                except Exception:
                    print('callback answer failed', flush=True)
                try:
                    msg = call.message
                    if msg and msg.chat.type == 'private' and call.from_user and msg.chat.id == call.from_user.id:
                        bot.send_message(msg.chat.id, public_error_text(exc, 'settings'))
                except Exception:
                    print('callback reply failed', flush=True)
        return guarded

    def authorized(message):
        return bool(message.chat.type == 'private' and message.from_user and
                    message.chat.id == message.from_user.id and isinstance(load_state().get('owner'), int))

    def settings(state, user_id):
        # Preserve the existing owner's preferences; other users each get a
        # separate record and cannot inherit another person's consent.
        if state.get('owner') == user_id:
            return state
        return state.setdefault('user_settings', {}).setdefault(str(user_id), {})

    def cloud_enabled(user_id):
        return settings(load_state(), user_id).get('cloud_vision_enabled') is True

    def censor_mode(user_id):
        value = settings(load_state(), user_id).get('censor_mode', 'rewrite')
        return value if value in ('rewrite', 'blur') else 'rewrite'

    def censor_mode_keyboard(selected, level='standard'):
        options = types.InlineKeyboardMarkup()
        options.row(types.InlineKeyboardButton(('✅ ' if selected == 'rewrite' else '') + 'Замена слов', callback_data='censor_mode_rewrite'),
                    types.InlineKeyboardButton(('✅ ' if selected == 'blur' else '') + 'Размытие', callback_data='censor_mode_blur'))
        for value in ('standard', 'extended'):
            options.row(types.InlineKeyboardButton(('✅ ' if level == value else '') + level_label(value),
                                                  callback_data='language_level_'+value))
        return options

    def level_label(value):
        return 'Мат и грубая лексика' if value == 'extended' else 'Мат и основные оскорбления'

    def family_filter_keyboard(enabled):
        options = types.InlineKeyboardMarkup()
        options.row(types.InlineKeyboardButton(('✅ ' if enabled else '') + 'Включить', callback_data='family_filter_on'),
                    types.InlineKeyboardButton(('✅ ' if not enabled else '') + 'Выключить', callback_data='family_filter_off'))
        return options

    def family_filter_text(enabled):
        return ('Семейный фильтр ' + ('включён' if enabled else 'выключен') + '\n\n'
                'При включении из копии пака исключаются распознанные непристойные картинки. '
                'Проверка локальная. Перед отправкой детям посмотри готовый набор.')

    def pack_choice_text():
        return 'Как обработать стикерпак?\n\nБот создаст отдельную копию набора.'

    def pack_choice_keyboard(choices):
        options = types.InlineKeyboardMarkup()
        options.row(types.InlineKeyboardButton(('✅ ' if choices['censor_mode']=='rewrite' else '')+'Замена слов', callback_data='pack_choice_rewrite'),
                    types.InlineKeyboardButton(('✅ ' if choices['censor_mode']=='blur' else '')+'Размытие', callback_data='pack_choice_blur'))
        options.row(types.InlineKeyboardButton(('✅ ' if not choices['family_filter_enabled'] else '')+'Оставить картинки', callback_data='pack_choice_keep'),
                    types.InlineKeyboardButton(('✅ ' if choices['family_filter_enabled'] else '')+'Исключить непристойные', callback_data='pack_choice_remove'))
        for value in ('standard', 'extended'):
            options.row(types.InlineKeyboardButton(('✅ ' if choices.get('profanity_level','standard')==value else '')+level_label(value),
                                                  callback_data='pack_choice_'+value))
        options.row(types.InlineKeyboardButton('Обработать', callback_data='pack_choice_start'),
                    types.InlineKeyboardButton('Отмена', callback_data='pack_choice_cancel'))
        return options

    def censor_mode_text(selected):
        current = 'замена слов' if selected == 'rewrite' else 'размытие'
        return ('Как убирать мат на картинках и стикерах?\n\nСейчас: ' + current + '.\n'
                'Если заменить слово не получится, я его размою. '
                'В видео действует тот же режим.')

    def censor_static(source, out, cloud_vision, user_id, mode=None, progress=None):
        selected = mode if mode in ('rewrite', 'blur') else censor_mode(user_id)
        if cloud_vision and not cloud_enabled(user_id):
            raise PublicError('cloud_disabled')
        trace = None
        try:
            if selected == 'rewrite':
                from rewrite_pipeline import censor_and_rewrite, unresolved_rewrite_count
                trace = new_rewrite_trace('static_sticker' if Path(out).suffix.lower()=='.webp' else 'image')
                report = censor_and_rewrite(
                    source, out, censor_fn=censor_image, cloud_vision=cloud_vision, diagnostic=trace,
                    cloud_allowed=(lambda: cloud_enabled(user_id)) if cloud_vision else None,
                    progress=(lambda: progress.update('Подбираю замену…')) if progress else None)
                diagnostics = report.get('rewrite_diagnostics')
                if isinstance(diagnostics, dict):
                    print('rewrite summary:', json.dumps(diagnostics, ensure_ascii=True), flush=True)
                    trace({'stage':'job','outcome':'partial' if unresolved_rewrite_count(report) else 'complete',**diagnostics})
                return report
            import inspect
            options={'line_aware':True} if 'line_aware' in inspect.signature(censor_image).parameters else {}
            if cloud_vision:
                return censor_image(source, out, cloud_vision=True, cloud_allowed=lambda: cloud_enabled(user_id),**options)
            return censor_image(source, out,**options)
        except Exception as exc:
            if trace:trace({'stage':'job','outcome':'exception','error_type':type(exc).__name__})
            if cloud_vision:
                raise PublicError('cloud_failed') from exc
            raise

    @bot.callback_query_handler(func=lambda call: call.data in ('cloud_vision_on', 'cloud_vision_off'))
    @safe_callback
    def cloud_consent(call):
        msg = call.message
        if not msg or msg.chat.type != 'private' or not call.from_user:
            bot.answer_callback_query(call.id)
            return
        with state_lock:
            state = load_state()
            if not isinstance(state.get('owner'), int) or call.from_user.id != msg.chat.id:
                bot.answer_callback_query(call.id)
                return
            preferences = settings(state, call.from_user.id)
            pending = preferences.get('cloud_vision_consent_pending')
            if call.data == 'cloud_vision_on':
                if (not isinstance(pending, dict) or pending.get('message_id') != msg.message_id or
                    not isinstance(pending.get('time'), (int, float)) or
                    not 0 <= time.time()-pending['time'] <= 600):
                    bot.answer_callback_query(call.id, 'Откройте настройки заново.', show_alert=True)
                    return
            preferences['cloud_vision_enabled'] = call.data == 'cloud_vision_on'
            preferences.pop('cloud_vision_consent_pending', None)
            save_state(state)
        label = 'включена' if preferences['cloud_vision_enabled'] else 'выключена'
        bot.answer_callback_query(call.id, 'Облачная проверка '+label+'.')
        bot.edit_message_text('Облачная проверка '+label+'.', chat_id=msg.chat.id, message_id=msg.message_id)

    @bot.callback_query_handler(func=lambda call: call.data in ('censor_mode_rewrite', 'censor_mode_blur'))
    @safe_callback
    def select_censor_mode(call):
        msg = call.message
        if not msg or msg.chat.type != 'private' or not call.from_user or msg.chat.id != call.from_user.id:
            bot.answer_callback_query(call.id)
            return
        selected = 'rewrite' if call.data == 'censor_mode_rewrite' else 'blur'
        with state_lock:
            state = load_state()
            if not isinstance(state.get('owner'), int):
                bot.answer_callback_query(call.id)
                return
            settings(state, call.from_user.id)['censor_mode'] = selected
            level=profanity_level(settings(state, call.from_user.id).get('profanity_level'))
            save_state(state)
        bot.answer_callback_query(call.id, 'Настройка сохранена')
        bot.edit_message_text(censor_mode_text(selected), chat_id=msg.chat.id,
                              message_id=msg.message_id, reply_markup=censor_mode_keyboard(selected,level))

    @bot.callback_query_handler(func=lambda call: call.data in ('language_level_standard','language_level_extended'))
    @safe_callback
    def select_language_level(call):
        msg = call.message
        if not msg or msg.chat.type != 'private' or not call.from_user or msg.chat.id != call.from_user.id:
            bot.answer_callback_query(call.id)
            return
        selected = profanity_level(call.data.removeprefix('language_level_'))
        with state_lock:
            state = load_state()
            if not isinstance(state.get('owner'),int):
                bot.answer_callback_query(call.id)
                return
            settings(state, call.from_user.id)['profanity_level'] = selected
            mode=censor_mode(call.from_user.id)
            save_state(state)
        bot.answer_callback_query(call.id, 'Настройка сохранена')
        bot.edit_message_text(censor_mode_text(mode), chat_id=msg.chat.id, message_id=msg.message_id,
                              reply_markup=censor_mode_keyboard(mode,selected))

    @bot.callback_query_handler(func=lambda call: call.data in ('family_filter_on', 'family_filter_off'))
    @safe_callback
    def select_family_filter(call):
        msg = call.message
        if not msg or msg.chat.type != 'private' or not call.from_user or msg.chat.id != call.from_user.id:
            bot.answer_callback_query(call.id)
            return
        enabled = call.data == 'family_filter_on'
        with state_lock:
            state = load_state()
            if not isinstance(state.get('owner'), int):
                bot.answer_callback_query(call.id)
                return
            settings(state, call.from_user.id)['family_filter_enabled'] = enabled
            save_state(state)
        bot.answer_callback_query(call.id, 'Настройка сохранена')
        bot.edit_message_text(family_filter_text(enabled), chat_id=msg.chat.id,
                              message_id=msg.message_id, reply_markup=family_filter_keyboard(enabled))

    @bot.message_handler(commands=['start'])
    @safe_message
    def start(msg):
        if msg.chat.type != 'private': return
        params = msg.text.split(maxsplit=1)
        with state_lock:
            state = load_state()
            if state['owner'] is None and len(params) == 2 and hmac.compare_digest(hashlib.sha256(params[1].encode()).hexdigest(), state['claim_hash']):
                state['owner'] = msg.from_user.id
                state['claim_hash'] = None
                save_state(state)
            if not isinstance(state.get('owner'), int) or msg.chat.id != msg.from_user.id:
                return
        from usage_store import UsageStore
        account = UsageStore(ROOT / 'bot-usage.sqlite3', state['owner']).observe(msg.from_user.id, getattr(msg.from_user, 'username', None))
        allowance = 'Для тебя количество обработок не ограничено.' if account['unlimited'] else 'Каждый день доступно 10 обработок. Счётчик обновляется в полночь по Москве.'
        bot.send_message(msg.chat.id, 'Привет! 👋 Пришли картинку, стикер, видео, аудио или ссылку на стикерпак — я уберу мат и отправлю результат.\n\n' + allowance + '\nЗвук обрабатывается онлайн.', reply_markup=keyboard())

    def download(file_id, size, target, progress):
        progress.update('Скачиваю файл…', force=True)
        if size and size > MAX_FILE:
            raise PublicError('too_large')
        info = bot.get_file(file_id)
        if info.file_size and info.file_size > MAX_FILE:
            raise PublicError('too_large')
        target.write_bytes(bot.download_file(info.file_path))

    def process_sticker(sticker, directory, progress, label='', cloud_vision=False, user_id=None, mode=None, family_filter=False):
        mode = mode if mode in ('rewrite', 'blur') else censor_mode(user_id)
        animated = bool(getattr(sticker, 'is_animated', False))
        video = bool(getattr(sticker, 'is_video', False))
        if animated and video: raise PublicError('bad_sticker')
        # Record only processing route, never media bytes, text or identity.
        if not label:
            print('sticker route:', 'animated' if animated else 'video' if video else 'static', 'mode:', mode, flush=True)
        source = directory / ('source.tgs' if animated else 'source.webm' if video else 'source.webp')
        out = directory / ('result.webm' if animated or video else 'result.webp')
        download(sticker.file_id, getattr(sticker, 'file_size', None), source, progress)
        screen = None
        if family_filter:
            from sticker_moderation import StickerScreen
            screen = StickerScreen()
        if not label:
            capture_owner_sample(source, user_id, 'animated' if animated else 'video' if video else 'static')
        progress.update((label+' ' if label else '')+'Распознаю надписи…')
        if animated or video:
            from video_sticker import censor_video_sticker, censor_tgs_sticker, make_rewrite_frame_censor
            frame_started = time.monotonic()
            progress.set_estimate(None)
            def on_frame(done, total):
                progress.set_estimate(remaining_bounds(time.monotonic()-frame_started, done, total))
                progress.update((label+' ' if label else '')+'Кадры: '+progress_bar(done, total))
            options = {'progress': on_frame}
            if mode == 'rewrite':
                trace = new_rewrite_trace('animated_sticker')
                options['frame_censor'] = make_rewrite_frame_censor(diagnostic=trace)
            if screen is not None:
                from video_sticker import _censor_frame
                base_censor = options.get('frame_censor', censor_image)
                def screened_frame(frame, destination):
                    screen.before_frame(frame)
                    # Preserve the ordinary OCR, including its transparent crop pass.
                    return _censor_frame(frame, destination, base_censor)
                options['frame_censor'] = screened_frame
            try:
                report = (censor_tgs_sticker if animated else censor_video_sticker)(source, out, **options)
                if mode == 'rewrite':
                    from rewrite_pipeline import unresolved_rewrite_count
                    missing=unresolved_rewrite_count(report)
                    trace({'stage':'job','outcome':'partial' if missing else 'complete','censored':report.get('censored',0),'rewrite_unresolved':missing})
            except Exception as exc:
                if mode == 'rewrite':trace({'stage':'job','outcome':'exception','error_type':type(exc).__name__})
                raise
            finally:
                progress.set_estimate(None)
            fmt = 'video'
        else:
            if screen is not None:
                screen.before_frame(source)
            report = censor_static(source, out, cloud_vision, user_id, mode=mode, progress=progress)
            fmt = 'static'
        if not out.is_file(): raise RuntimeError('Sticker processor did not create an output file.')
        count = report['censored']
        count = len(count) if isinstance(count, list) else int(count)
        from rewrite_pipeline import unresolved_rewrite_count
        if screen is not None and not screen.frames:
            raise RuntimeError('No source frames checked by family filter')
        return (out, fmt, count, animated, unresolved_rewrite_count(report) if mode=='rewrite' else 0,
                screen.evidence() if screen is not None else None)

    def image_job(chat, file_id, size, progress, preferences):
        mode = preferences.get('censor_mode','rewrite')
        with tempfile.TemporaryDirectory(prefix='bot-', dir=ROOT) as td:
            source, out = Path(td)/'source.png', Path(td)/'result.png'
            download(file_id, size, source, progress)
            progress.update('Распознаю надписи…')
            report = censor_static(source, out, preferences.get('cloud_vision_enabled') is True, chat, mode=mode, progress=progress)
            from rewrite_pipeline import unresolved_rewrite_count
            caption = REWRITE_PARTIAL if mode=='rewrite' and unresolved_rewrite_count(report) else 'Проверьте результат: распознавание может пропустить слова.'
            progress.update('Отправляю результат…')
            with out.open('rb') as f: bot.send_document(chat, f, visible_file_name='censored.png', caption=caption)

    def sticker_job(chat, sticker, progress, preferences):
        mode = preferences.get('censor_mode','rewrite')
        with tempfile.TemporaryDirectory(prefix='bot-', dir=ROOT) as td:
            out, fmt, count, converted, missing, _ = process_sticker(sticker, Path(td), progress, cloud_vision=preferences.get('cloud_vision_enabled') is True, user_id=chat, mode=mode)
            progress.update('Отправляю стикер…')
            with out.open('rb') as f: bot.send_sticker(chat, f)
            if missing:
                bot.send_message(chat, REWRITE_PARTIAL)
            elif count == 0:
                message='Не нашёл слов для обработки. Проверь надпись на стикере.'
                if profanity_level(preferences.get('profanity_level'))=='standard':
                    message+=' Для грубых слов можно выбрать расширенный уровень в настройках.'
                bot.send_message(chat,message)

    def animation_job(chat,file_id,size,suffix,progress,preferences):
        from video_sticker import censor_animation,make_rewrite_frame_censor
        with tempfile.TemporaryDirectory(prefix='bot-',dir=ROOT) as td:
            source,out=Path(td)/('source'+suffix),Path(td)/('result'+suffix)
            download(file_id,size,source,progress)
            started=time.monotonic()
            def on_frame(done,total):
                progress.set_estimate(remaining_bounds(time.monotonic()-started,done,total))
                progress.update('Кадры: '+progress_bar(done,total))
            mode=preferences.get('censor_mode','rewrite')
            trace=new_rewrite_trace('animation') if mode=='rewrite' else None
            options={'frame_censor':make_rewrite_frame_censor(diagnostic=trace)} if trace else {}
            report=censor_animation(source,out,progress=on_frame,**options)
            progress.set_estimate(None)
            progress.update('Отправляю анимацию…',force=True)
            missing=report.get('rewrite_unresolved',0)
            if trace:trace({'stage':'job','outcome':'partial' if missing else 'complete','frames':report['frames'],'rewrite_unresolved':missing})
            with out.open('rb') as f:bot.send_animation(chat,f)
            if missing:bot.send_message(chat,REWRITE_PARTIAL)

    def audio_job(chat, file_id, size, suffix, progress, preferences):
        global model
        with tempfile.TemporaryDirectory(prefix='bot-', dir=ROOT) as td:
            source = Path(td)/('source'+suffix)
            out = Path(td)/('result.mp4' if suffix == '.mp4' else 'result.mp3')
            download(file_id, size, source, progress)
            if model is None:
                from scribe_client import ScribeModel
                model = ScribeModel()
            allowed_stages = {'Распознаю звук', 'Проверяю перекрывающиеся голоса', 'Обработаны фрагменты звука', 'Собираю файл'}
            audio_eta = AudioEstimator()
            def on_audio(stage, done, total):
                label = stage if stage in allowed_stages else 'Обрабатываю звук'
                progress.set_estimate(audio_eta.update(stage, done, total, time.monotonic()))
                if stage == 'Распознаю звук' and done == 0:
                    label += '. Оцениваю время'
                if isinstance(total,int) and isinstance(done,int) and total > 0 and 0 <= done <= total:
                    progress.update(label + ': ' + progress_bar(done, total))
                else:
                    progress.update(label + '…')
            with_text = suffix == '.mp4' and bool(preferences.get('video_text_enabled', True))
            if with_text:
                from video_text import censor_video_combined
                import threading
                frame_started = time.monotonic()
                video_done = threading.Event()
                frame_estimator = VideoEstimator()
                progress.set_estimate(None)
                progress.update('Обрабатываю надписи на видео. Оцениваю время…', force=True)
                def on_frames(done, total):
                    valid = isinstance(done,int) and isinstance(total,int) and total > 0 and 0 <= done <= total
                    progress.set_estimate(frame_estimator.update(done,total,time.monotonic()) if valid else None)
                    if valid:
                        progress.update('Надписи на видео: ' + progress_bar(done, total))
                    else:
                        progress.update('Обрабатываю надписи на видео. Оцениваю время…')
                staged=Path(td)/'frames_censored.mp4'
                trace=new_rewrite_trace('video')
                def on_parallel_audio(stage,done,total):
                    if video_done.is_set():on_audio(stage,done,total)
                def on_parallel_video(done,total):
                    on_frames(done,total)
                    if done==total:
                        video_done.set()
                        progress.set_estimate(None)
                        progress.update('Завершаю обработку звука…')
                video_report=censor_video_combined(source,out,model=model,video_progress=on_parallel_video,
                    audio_progress=on_parallel_audio,rewrite=preferences.get('censor_mode','rewrite')!='blur')
                trace({'stage':'video_text','outcome':'complete','elapsed_s':round(time.monotonic()-frame_started,3),
                       'frames':video_report.get('frames'),'fps':video_report.get('fps'),
                       'ocr_frames':video_report.get('ocr_frames',{})})
                trace({'stage':'video_audio','outcome':'complete','processed':video_report.get('audio_processed')})
            else:
                progress.update('Обрабатываю звук…')
                censor_audio(source, out, model=model, progress=on_audio)
            progress.update('Отправляю результат…')
            with out.open('rb') as f:
                if suffix == '.mp4':
                    caption = 'Обработаны звук и надписи. Проверьте результат на пропуски.' if with_text else 'Обработан звук; надписи на видео не изменены. Проверьте результат на пропуски.'
                    bot.send_video(chat, f, caption=caption)
                else: bot.send_audio(chat, f, caption='Проверьте результат на пропущенные слова.')

    def pack_job(msg, source_name, progress, preferences):
        from sticker_moderation import MODERATION_VERSION, ExcludedSticker, ScreenUnavailable
        user_id = msg.from_user.id
        use_cloud = preferences.get('cloud_vision_enabled') is True
        selected_mode = preferences.get('censor_mode','rewrite')
        selected_level = profanity_level(preferences.get('profanity_level'))
        family_filter = preferences.get('family_filter_enabled') is True
        progress.update('Получаю состав стикерпака…')
        try:
            original = bot.get_sticker_set(source_name)
        except Exception as exc:
            if getattr(exc, 'error_code', None) == 400:
                raise PublicError('pack_open') from exc
            raise
        if getattr(original, 'sticker_type', 'regular') != 'regular':
            raise PublicError('pack_type')
        stickers = list(original.stickers)
        if not stickers or len(stickers) > 120:
            raise PublicError('pack_size')
        ids = [getattr(sticker, 'file_unique_id', None) for sticker in stickers]
        if any(not identifier for identifier in ids):
            raise PublicError('pack_open')
        bot_name = bot.get_me().username
        if not bot_name or not re.fullmatch(r'[A-Za-z0-9_]+', bot_name):
            raise RuntimeError('Cannot obtain valid bot username.')
        jobs = ROOT / 'bot-pack-jobs'
        jobs.mkdir(exist_ok=True)
        if len(source_name) > 64: raise PublicError('pack_open')
        # Keep the owner's existing checkpoints and isolate new users' packs.
        user_suffix = '' if user_id == load_state().get('owner') else '-user-' + str(user_id)
        # Old checkpoints remain intact; a pipeline revision gets a separate
        # namespace so no stale processed sticker or old set is reused.
        job = jobs / ('pack-' + source_name + ('-cloud' if use_cloud else '') + user_suffix
                      + '-v' + str(PACK_PROCESSING_VERSION) + ('-blur' if selected_mode == 'blur' else '')
                      + ('-family' if family_filter else '') + ('-extended' if selected_level=='extended' else ''))
        job.mkdir(exist_ok=True)
        if (job / 'release.hold').exists():
            raise PublicError('pack_wait')
        manifest_path = job / 'manifest.json'
        def save_manifest(data):
            tmp = job / 'manifest.tmp'
            tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
            for attempt in range(4):
                try:
                    os.replace(tmp,manifest_path)
                    break
                except PermissionError:
                    if attempt==3:raise
                    time.sleep(.03*(2**attempt))
        def allocate_pack_name():
            # Never assume a generated slug is free: another user or an old
            # attempt may already own it. Do not remove any occupied set.
            for _ in range(8):
                candidate = sticker_pack_name(source_name, bot_name)
                try:
                    bot.get_sticker_set(candidate)
                except Exception as exc:
                    if getattr(exc, 'error_code', None) == 400:
                        return candidate
                    raise PublicError('pack_retry') from exc
            raise PublicError('pack_wait')

        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding='utf8'))
            if (manifest.get('source') != source_name or manifest.get('inventory') != ids or
                    manifest.get('processing_version') != PACK_PROCESSING_VERSION or
                    manifest.get('user_id') != user_id or
                    manifest.get('cloud_vision') != use_cloud or
                    manifest.get('censor_mode') != selected_mode or
                    manifest.get('profanity_level','standard') != selected_level or
                    manifest.get('family_filter', False) != family_filter or
                    (family_filter and manifest.get('moderation_version') != MODERATION_VERSION)):
                raise PublicError('pack_changed')
        else:
            name = allocate_pack_name()
            manifest = {'version': 1, 'processing_version': PACK_PROCESSING_VERSION,
                        'naming_version': 2, 'user_id': user_id, 'source': source_name,
                        'inventory': ids, 'cloud_vision': use_cloud, 'censor_mode': selected_mode, 'profanity_level': selected_level,
                        'name': name, 'status': 'processing', 'items': {}}
            if family_filter:
                manifest.update(family_filter=True, moderation_version=MODERATION_VERSION)
            save_manifest(manifest)
        name = manifest['name']
        total = len(stickers)
        entries = []
        converted_tgs = False
        completed = sum(1 for item in manifest['items'].values() if item.get('status') in ('processed','excluded'))
        excluded_count = 0
        progress.update('Стикеры: '+progress_bar(completed, total), force=True)
        for index, sticker in enumerate(stickers, 1):
            key = str(index)
            item = manifest['items'].get(key)
            if item and item.get('status') == 'excluded':
                moderation = item.get('moderation', {})
                source_path = job / item.get('source_path', '')
                if (not family_filter or item.get('source_unique_id') != ids[index-1] or
                    moderation.get('version') != MODERATION_VERSION or moderation.get('status') != 'excluded' or
                    not moderation.get('reason') or not source_path.resolve().is_relative_to(job.resolve()) or
                    not source_path.is_file() or hashlib.sha256(source_path.read_bytes()).hexdigest() != item.get('source_sha256')):
                    raise PublicError('pack_wait')
                excluded_count += 1
                continue
            if item and item.get('status') == 'processed':
                out = job / item['path']
                if not out.resolve().is_relative_to(job.resolve()):
                    raise PublicError('pack_wait')
                if (item.get('source_unique_id') != ids[index-1] or not out.is_file() or
                    hashlib.sha256(out.read_bytes()).hexdigest() != item.get('sha256')):
                    raise PublicError('pack_wait')
                if family_filter:
                    moderation = item.get('moderation', {})
                    if (moderation.get('version') != MODERATION_VERSION or moderation.get('status') != 'not_flagged' or
                        not isinstance(moderation.get('frames'), int) or moderation['frames'] < 1):
                        raise PublicError('pack_wait')
                fmt, count, converted = item['format'], item['found'], bool(item.get('converted_tgs'))
            else:
                stage = f'Готово {completed} из {total}. Стикер {index} из {total}.'
                progress.update(stage + ' Готовлю обработку…')
                folder = job / (f'{index:03d}-' + secrets.token_hex(4))
                folder.mkdir()
                try:
                    out, fmt, count, converted, missing, moderation = process_sticker(sticker, folder, progress, stage, cloud_vision=use_cloud, user_id=user_id, mode=selected_mode, family_filter=family_filter)
                except ExcludedSticker as exc:
                    sources = list(folder.glob('source.*'))
                    if not family_filter or len(sources) != 1 or not sources[0].is_file():
                        raise PublicError('pack_wait') from exc
                    source_path = sources[0]
                    manifest['items'][key] = {'index':index, 'source_unique_id':ids[index-1], 'status':'excluded',
                        'moderation':exc.assessment, 'source_path':str(source_path.relative_to(job)),
                        'source_sha256':hashlib.sha256(source_path.read_bytes()).hexdigest()}
                    manifest.pop('last_error', None)
                    save_manifest(manifest)
                    completed += 1
                    excluded_count += 1
                    progress.update('Стикеры: '+progress_bar(completed, total))
                    continue
                except ScreenUnavailable as exc:
                    manifest['last_error'] = {'index':index, 'stage':'moderation', 'type':type(exc).__name__}
                    save_manifest(manifest)
                    raise PublicError('family_check_failed') from exc
                except Exception as exc:
                    manifest['last_error'] = {'index':index,'type':type(exc).__name__}
                    save_manifest(manifest)
                    raise PublicError('pack_item', index=index, total=total) from exc
                item = {'index': index, 'source_unique_id':ids[index-1], 'status':'processed',
                        'format':fmt, 'found':count, 'converted_tgs':converted, 'rewrite_unresolved':missing,
                        'path':str(out.relative_to(job)), 'sha256':hashlib.sha256(out.read_bytes()).hexdigest()}
                if family_filter:
                    item['moderation'] = moderation
                manifest['items'][key] = item
                manifest.pop('last_error',None)
                save_manifest(manifest)
                completed += 1
                progress.update('Стикеры: '+progress_bar(completed, total))
            converted_tgs |= converted
            entries.append((sticker, out, item))
        if len(entries) + excluded_count != total or completed != total:
            raise RuntimeError('Not all stickers were processed.')
        kept_total = len(entries)
        if not kept_total:
            manifest['status'] = 'empty'
            save_manifest(manifest)
            raise PublicError('pack_empty')
        manifest['excluded_count'] = excluded_count
        manifest['included_count'] = kept_total
        save_manifest(manifest)
        def send_pack_link():
            bot.send_message(msg.chat.id, f'https://t.me/addstickers/{name}')
            if family_filter:
                bot.send_message(msg.chat.id, f'Семейный фильтр: исключено {excluded_count} из {total}. В наборе {kept_total} стикеров. Перед отправкой детям проверь набор.')
            if any(item.get('rewrite_unresolved',0) for _,_,item in entries):
                bot.send_message(msg.chat.id, REWRITE_PARTIAL)
        progress.update('Стикеры: '+progress_bar(completed, total), force=True)
        if manifest.get('status') in ('complete', 'identity_unverified'):
            final = bot.get_sticker_set(name)
            try:
                proof = verify_pack_with_proof(bot, list(final.stickers), entries,
                    progress=lambda done,total: progress.update('Проверка состава: '+progress_bar(done,total)))
            except (PackIdentityMismatch, RuntimeError) as exc:
                manifest['status'] = 'identity_unverified'
                save_manifest(manifest)
                raise PublicError('pack_check') from exc
            manifest['verification_proof'] = proof
            manifest['status'] = 'complete'
            save_manifest(manifest)
            progress.update('Набор готов. Проверьте стикеры на пропуски распознавания.')
            try:
                send_pack_link()
            except Exception as exc:
                raise PublicError('pack_ready', link=f'https://t.me/addstickers/{name}') from exc
            return
        uploaded_entries = []
        for index, (sticker, out, item) in enumerate(entries, 1):
            fmt = item['format']
            if not item.get('uploaded_file_id') or not item.get('uploaded_unique_id'):
                progress.update('Загрузка: '+progress_bar(index-1, kept_total))
                try:
                    with out.open('rb') as f:
                        uploaded = bot.upload_sticker_file(msg.from_user.id,
                            sticker=types.InputFile(f, file_name=out.name), sticker_format=fmt)
                    if not getattr(uploaded, 'file_id', None) or not getattr(uploaded, 'file_unique_id', None):
                        raise RuntimeError('Telegram did not return uploaded sticker identifiers.')
                except Exception as exc:
                    manifest['last_error'] = {'index':item['index'],'type':type(exc).__name__,'stage':'upload'}
                    save_manifest(manifest)
                    raise PublicError('pack_item', index=item['index'], total=total) from exc
                item['uploaded_file_id'] = uploaded.file_id
                item['uploaded_unique_id'] = getattr(uploaded, 'file_unique_id', None)
                save_manifest(manifest)
            emoji = getattr(sticker, 'emoji', None) or '🙂'
            uploaded_entries.append(types.InputSticker(sticker=item['uploaded_file_id'], emoji_list=[emoji], format=fmt))
        # If interrupted while publishing, remove only the set this job created
        # before retrying. Never call it complete based on a partial inventory.
        if manifest.get('status') in ('creating','publishing'):
            try:
                existing = bot.get_sticker_set(name)
            except Exception as exc:
                code = getattr(exc, 'error_code', None)
                if code == 400:
                    existing = None
                else:
                    raise PublicError('pack_retry') from exc
            if existing is not None:
                if manifest['status'] == 'creating':
                    # A timed-out create may instead have collided with a set
                    # owned by someone else. Never delete an unconfirmed set.
                    if manifest.get('naming_version') != 2:
                        raise PublicError('pack_wait')
                    name = allocate_pack_name()
                    manifest['name'] = name
                elif not bot.delete_sticker_set(name):
                    raise PublicError('pack_cleanup')
            manifest['status'] = 'processing'
            save_manifest(manifest)
        title = sticker_pack_title(getattr(original, 'title', ''))
        progress.update('Создаю новый стикерпак…')
        manifest['status'] = 'creating'
        save_manifest(manifest)
        created = False
        try:
            result = bot.create_new_sticker_set(msg.from_user.id, name, title,
                stickers=uploaded_entries[:50], sticker_type='regular')
            if not result: raise RuntimeError('Telegram did not confirm set creation.')
            created = True
            manifest['status'] = 'publishing'
            save_manifest(manifest)
            for i, entry in enumerate(uploaded_entries[50:], 51):
                progress.update('Создание набора: '+progress_bar(i-1, kept_total))
                if not bot.add_sticker_to_set(msg.from_user.id, name, entry.emoji_list, sticker=entry):
                    raise RuntimeError('Telegram did not confirm sticker addition.')
            progress.update('Проверяю состав нового набора…')
            final = bot.get_sticker_set(name)
            actual = list(final.stickers)
            proof = verify_pack_with_proof(bot, actual, entries,
                progress=lambda done,total: progress.update('Проверка состава: '+progress_bar(done,total)))
        except PackIdentityMismatch as exc:
            # Keep the set for inspection if Telegram returned different IDs;
            # neither send it as complete nor discard a potentially valid set.
            manifest['status'] = 'identity_unverified'
            save_manifest(manifest)
            raise PublicError('pack_check') from exc
        except Exception as exc:
            if created:
                try:
                    if not bot.delete_sticker_set(name): raise RuntimeError('Delete not confirmed.')
                except Exception as cleanup:
                    raise PublicError('pack_cleanup') from cleanup
                manifest['status'] = 'processing'
                save_manifest(manifest)
                raise PublicError('pack_retry') from exc
            # The outcome of a failed create request is unknown; keep its name
            # in the checkpoint and check it before any future retry.
            raise PublicError('pack_retry') from exc
        manifest['verification_proof'] = proof
        manifest['status'] = 'complete'
        save_manifest(manifest)
        progress.update('Набор готов. Проверь стикеры на пропущенные слова.', force=True)
        try:
            send_pack_link()
        except Exception as exc:
            raise PublicError('pack_ready', link=f'https://t.me/addstickers/{name}') from exc

    def run_job(msg, fn, started=None, kind='media', size=None, lane='static'):
        if not authorized(msg):
            if started is not None: started.set()
            return
        from usage_store import UsageStore
        try:
            user_id=msg.from_user.id
            username=getattr(msg.from_user, 'username', None)
            usage=UsageStore(ROOT / 'bot-usage.sqlite3', load_state()['owner'])
            usage.observe(user_id, username)
        except Exception:
            if started is not None: started.set()
            bot.reply_to(msg, 'Не получилось проверить доступ. Попробуй ещё раз. ' + SUPPORT)
            return
        if isinstance(size, int) and size > MAX_FILE:
            if started is not None: started.set()
            bot.reply_to(msg, PUBLIC_ERRORS['too_large'])
            return
        queued=dispatcher.reserve(lane)
        if queued is None:
            if started is not None: started.set()
            bot.reply_to(msg, 'Очередь заполнена, попробуй отправить файл чуть позже.')
            return
        reservation=None
        submitted=False
        try:
            message_id=getattr(msg, 'message_id', None)
            if message_id is not None:
                reservation=usage.reserve(user_id,username,f'{msg.chat.id}:{message_id}',kind)
                if reservation['duplicate']:
                    return
                if not reservation['accepted']:
                    bot.reply_to(msg,'На сегодня все 10 обработок закончились. Новые появятся в полночь по Москве 🌙')
                    return
                if reservation['warning']:
                    try:bot.send_message(msg.chat.id,'Осталось 3 обработки на сегодня ✨')
                    except Exception:print('quota warning delivery failed',flush=True)
            preferences=settings(load_state(),user_id).copy()
            initial='Файл в очереди — начну обработку, когда освобожусь.' if queued else 'Готовлю обработку…'
            sent=bot.send_message(msg.chat.id,initial) if message_id is None else bot.reply_to(msg,initial)
            def process():
                progress=None
                try:
                    if started is not None:started.set()
                    progress=Progress(bot,msg,sent=sent,initial_text=initial)
                    if queued:progress.update('Готовлю обработку…',force=True)
                    with use_profanity_level(preferences.get('profanity_level')):
                        fn(progress,preferences)
                    progress.finish()
                    if reservation:
                        try:usage.finish(reservation['reservation_id'],'succeeded')
                        except Exception:print('usage audit update failed',flush=True)
                except Exception as exc:
                    if reservation:
                        try:usage.finish(reservation['reservation_id'],'failed')
                        except Exception:print('usage audit update failed',flush=True)
                    if progress is not None:progress.fail(exc)
                    else:bot.send_message(msg.chat.id,public_error_text(exc))
                    log_problem('job',exc)
            dispatcher.submit(lane,process)
            submitted=True
        except Exception as exc:
            if reservation and reservation.get('accepted'):
                try:usage.finish(reservation['reservation_id'],'failed')
                except Exception:print('usage audit update failed',flush=True)
            bot.reply_to(msg,public_error_text(exc))
            log_problem('job admission',exc)
        finally:
            if not submitted:
                dispatcher.release(lane)
                if started is not None:started.set()

    @bot.message_handler(content_types=['photo'])
    @safe_message
    def photo(msg):
        p=msg.photo[-1]
        run_job(msg, lambda progress,preferences: image_job(msg.chat.id, p.file_id, p.file_size, progress,preferences), kind='image', size=p.file_size)

    @bot.message_handler(content_types=['sticker'])
    @safe_message
    def sticker(msg):
        if not authorized(msg): return
        run_job(msg, lambda progress,preferences: sticker_job(msg.chat.id, msg.sticker, progress,preferences), kind='sticker', size=getattr(msg.sticker, 'file_size', None),
                lane='animation' if getattr(msg.sticker,'is_animated',False) or getattr(msg.sticker,'is_video',False) else 'static')

    @bot.message_handler(content_types=['video','audio','voice','video_note'])
    @safe_message
    def media(msg):
        item = getattr(msg, msg.content_type)
        suffix = '.mp4' if msg.content_type in ('video','video_note') else '.ogg' if msg.content_type == 'voice' else '.mp3'
        run_job(msg, lambda progress,preferences: audio_job(msg.chat.id, item.file_id, item.file_size, suffix, progress,preferences), kind='video' if suffix == '.mp4' else 'audio', size=item.file_size, lane='audio')

    @bot.message_handler(content_types=['animation'])
    @safe_message
    def animation(msg):
        item=msg.animation
        mime=getattr(item,'mime_type','')
        suffix='.gif' if mime=='image/gif' else '.mp4'
        size=getattr(item,'file_size',None)
        run_job(msg,lambda progress,preferences:animation_job(msg.chat.id,item.file_id,size,suffix,progress,preferences),kind='animation',size=size,lane='animation')

    @bot.message_handler(content_types=['document'])
    @safe_message
    def document(msg):
        d=msg.document
        ext=Path(d.file_name or '').suffix.lower()
        if ext in ('.png','.jpg','.jpeg','.webp'):
            run_job(msg, lambda progress,preferences: image_job(msg.chat.id,d.file_id,d.file_size,progress,preferences), kind='image', size=d.file_size)
        elif ext=='.gif':
            run_job(msg,lambda progress,preferences:animation_job(msg.chat.id,d.file_id,d.file_size,ext,progress,preferences),kind='animation',size=d.file_size,lane='animation')
        elif ext in ('.mp4','.mp3','.m4a','.wav','.ogg'):
            run_job(msg, lambda progress,preferences: audio_job(msg.chat.id,d.file_id,d.file_size,ext,progress,preferences), kind='video' if ext == '.mp4' else 'audio', size=d.file_size, lane='audio')
        elif authorized(msg): bot.reply_to(msg,'Поддерживаются изображения PNG, JPG, WebP, GIF, видео MP4 и аудио MP3, M4A, WAV, OGG.')

    @bot.message_handler(commands=['stats'])
    @safe_message
    def stats(msg):
        if not authorized(msg) or msg.from_user.id != load_state()['owner']:
            return
        from usage_store import UsageStore
        summary = UsageStore(ROOT / 'bot-usage.sqlite3', load_state()['owner']).summary()
        interrupted = summary.get('interrupted', 0)
        total = summary['started'] + summary['succeeded'] + summary['failed'] + interrupted
        bot.reply_to(msg, f"Пользователей: {summary['users']}\nСегодня: {total}\nУспешно: {summary['succeeded']} · с ошибкой: {summary['failed']} · прервано: {interrupted} · в работе: {summary['started']}")

    @bot.message_handler(commands=['users'])
    @safe_message
    def users(msg):
        if not authorized(msg) or msg.from_user.id != load_state()['owner']:
            return
        from usage_store import UsageStore
        rows = UsageStore(ROOT / 'bot-usage.sqlite3', load_state()['owner']).users_summary()
        lines = ['Пользователи (последние 20):']
        for item in rows:
            name = '@' + item['username'] if item['username'] else 'ID ' + str(item['user_id'])
            suffix = ' · без лимита' if item['unlimited'] else ''
            lines.append(f"{name} — сегодня: {item['operations']}{suffix}")
        if not rows: lines.append('Пока никого нет.')
        bot.reply_to(msg, '\n'.join(lines))

    @bot.message_handler(content_types=['text'])
    @safe_message
    def text(msg):
        if not authorized(msg): return
        match=re.fullmatch(r'https?://t\.me/addstickers/([A-Za-z0-9_]+)/*', msg.text.strip(), re.I)
        if match:
            preferences = settings(load_state(), msg.from_user.id)
            choices = {'censor_mode':censor_mode(msg.from_user.id),
                       'family_filter_enabled':preferences.get('family_filter_enabled') is True,
                       'profanity_level':profanity_level(preferences.get('profanity_level'))}
            sent = bot.send_message(msg.chat.id, pack_choice_text(), reply_markup=pack_choice_keyboard(choices))
            with pack_choice_lock:
                cutoff = time.monotonic()-1800
                for key in list(pending_pack_choices):
                    if pending_pack_choices[key]['time'] < cutoff:
                        pending_pack_choices.pop(key)
                pending_pack_choices[(msg.chat.id,sent.message_id)] = {'time':time.monotonic(),
                    'user_id':msg.from_user.id,'message':msg,'source':match.group(1),'choices':choices}
        elif msg.text == 'Надписи на видео':
            with state_lock:
                state=load_state()
                preferences=settings(state,msg.from_user.id)
                preferences['video_text_enabled'] = not bool(preferences.get('video_text_enabled',True))
                save_state(state)
            status='включена' if preferences['video_text_enabled'] else 'выключена'
            bot.reply_to(msg, 'Обработка надписей '+status+'. Проверка видео может занять больше времени.')
        elif msg.text == '⚙️ Настройки':
            selected = censor_mode(msg.from_user.id)
            level = profanity_level(settings(load_state(), msg.from_user.id).get('profanity_level'))
            bot.send_message(msg.chat.id, censor_mode_text(selected), reply_markup=censor_mode_keyboard(selected,level))
        elif msg.text == 'Семейный фильтр':
            enabled = settings(load_state(), msg.from_user.id).get('family_filter_enabled') is True
            bot.send_message(msg.chat.id, family_filter_text(enabled), reply_markup=family_filter_keyboard(enabled))
        elif msg.text == 'Облачная проверка':
            options = types.InlineKeyboardMarkup()
            options.row(types.InlineKeyboardButton('Включить', callback_data='cloud_vision_on'),
                        types.InlineKeyboardButton('Выключить', callback_data='cloud_vision_off'))
            label = 'включена' if cloud_enabled(msg.from_user.id) else 'выключена'
            sent = bot.send_message(msg.chat.id,
                'Облачная проверка сейчас '+label+'. Если включить её, картинки и статические стикеры будут отправляться внешнему сервису для дополнительной проверки. Видео и анимированные стикеры туда не отправляются.',
                reply_markup=options)
            with state_lock:
                state = load_state()
                settings(state,msg.from_user.id)['cloud_vision_consent_pending'] = {'time': time.time(), 'message_id': sent.message_id}
                save_state(state)
        elif msg.text == 'Стикерпак':
            bot.reply_to(msg,'Пришли ссылку на стикерпак. Я предложу выбрать способ обработки надписей и картинок, затем верну новую ссылку. Анимированные стикеры тоже можно.')
        elif msg.text == 'Картинка':
            bot.reply_to(msg,'Пришли фото либо файл PNG, JPG, WebP или GIF.')
        elif msg.text == 'Видео и аудио':
            bot.reply_to(msg,'Пришли видео или аудио до 20 МБ — я обработаю звук и верну готовый файл. Для обработки используется онлайн-сервис.')
        elif msg.text == 'Стикер':
            bot.reply_to(msg,'Пришли стикер — я обработаю его и отправлю обратно. Анимация может занять несколько минут.')
        else:
            bot.reply_to(msg,'Пришлите картинку, стикер, видео, аудио или ссылку на стикерпак. Размер файла — до 20 МБ.')

    @bot.callback_query_handler(func=lambda call: call.data in ('pack_choice_rewrite','pack_choice_blur', 'pack_choice_keep', 'pack_choice_remove', 'pack_choice_standard','pack_choice_extended','pack_choice_start','pack_choice_cancel'))
    @safe_callback
    def choose_pack_processing(call):
        message = call.message
        if not message or not call.from_user or message.chat.type != 'private' or message.chat.id != call.from_user.id:
            bot.answer_callback_query(call.id)
            return
        key = (message.chat.id,message.message_id)
        with pack_choice_lock:
            pending = pending_pack_choices.get(key)
            if not pending or pending['user_id'] != call.from_user.id or time.monotonic()-pending['time'] > 1800:
                pending_pack_choices.pop(key,None)
                pending = None
            else:
                action = call.data.removeprefix('pack_choice_')
                if action in ('rewrite','blur'):
                    pending['choices']['censor_mode'] = action
                elif action in ('keep','remove'):
                    pending['choices']['family_filter_enabled'] = action == 'remove'
                elif action in ('standard','extended'):
                    pending['choices']['profanity_level'] = action
                if action in ('start','cancel'):
                    pending_pack_choices.pop(key)
                choices = dict(pending['choices'])
        if pending is None:
            bot.answer_callback_query(call.id, 'Пришли ссылку ещё раз.',show_alert=True)
            return
        bot.answer_callback_query(call.id)
        if action == 'cancel':
            bot.edit_message_text('Обработка стикерпака отменена.', chat_id=message.chat.id,message_id=message.message_id)
        elif action == 'start':
            bot.edit_message_text('Настройки стикерпака выбраны.',chat_id=message.chat.id,message_id=message.message_id)
            original = pending['message']
            source_name = pending['source']
            def selected_pack(progress, preferences):
                with use_profanity_level(choices['profanity_level']):
                    pack_job(original,source_name,progress,{**preferences,**choices})
            run_job(original,selected_pack,kind='pack',lane='pack')
        else:
            bot.edit_message_text(pack_choice_text(),chat_id=message.chat.id,message_id=message.message_id,
                                  reply_markup=pack_choice_keyboard(choices))

    bot.set_my_commands([types.BotCommand('start','Начать')])
    if resume_pack:
        owner = load_state().get('owner')
        if not isinstance(owner, int): raise RuntimeError('Bot owner is not bound.')
        if not re.fullmatch(r'[A-Za-z0-9_]+', resume_pack): raise ValueError('Invalid sticker set name.')
        message = SimpleNamespace(chat=SimpleNamespace(id=owner,type='private'),from_user=SimpleNamespace(id=owner))
        started = threading.Event()
        run_job(message,lambda progress,preferences: pack_job(message,resume_pack,progress,preferences),started=started,kind='pack',lane='pack')
        if not started.wait(timeout=10): raise RuntimeError('Resume worker did not start.')
    print(f'Bot polling started (rewrite v{PACK_PROCESSING_VERSION})',flush=True)
    try:
        bot.infinity_polling(timeout=20, long_polling_timeout=20, skip_pending=False)
    finally:
        dispatcher.shutdown()

if __name__ == '__main__':
    import msvcrt
    with (ROOT / '.bot-instance.lock').open('a+b') as instance_lock:
        instance_lock.seek(0, os.SEEK_END)
        if instance_lock.tell() == 0:
            instance_lock.write(b'0')
            instance_lock.flush()
        instance_lock.seek(0)
        try:
            msvcrt.locking(instance_lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise SystemExit('Бот уже запущен.')
        try:
            if len(sys.argv)>1 and sys.argv[1]=='--init-claim': init_claim()
            else:
                # Only the process holding the instance lock may publish its PID.
                tmp = ROOT / 'bot-runtime.pid.tmp'
                tmp.write_text(str(os.getpid()), encoding='ascii')
                os.replace(tmp, ROOT / 'bot-runtime.pid')
                # The singleton lock is held, so unfinished entries belong to
                # an earlier process and cannot still be running here.
                owner = load_state().get('owner')
                if isinstance(owner, int):
                    from usage_store import UsageStore
                    UsageStore(ROOT / 'bot-usage.sqlite3', owner).recover_interrupted()
                if len(sys.argv)==3 and sys.argv[1]=='--resume-pack':
                    match=re.fullmatch(r'(?:https?://t\.me/addstickers/)?([A-Za-z0-9_]+)/*',sys.argv[2],re.I)
                    if not match: raise SystemExit('Invalid sticker pack link')
                    main(resume_pack=match.group(1))
                else: main()
        finally:
            instance_lock.seek(0)
            msvcrt.locking(instance_lock.fileno(), msvcrt.LK_UNLCK, 1)
