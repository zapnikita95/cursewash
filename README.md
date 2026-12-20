# Cursewash

<img src="assets/logo.png" width="160" alt="Cursewash logo">

**Цензура русского мата на стикерах, картинках, в видео и аудио.**

Telegram-бот для личного использования и небольших сообществ. Принимает файлы и ссылки на стикерпаки, обрабатывает их и возвращает готовое медиа или ссылку на новый набор.

## Возможности

- Два режима для статичных картинок и стикеров: размытие или замена матных слов с учётом смысла фразы.
- Распознавание разных шрифтов, обводок, цветного, наклонного и прозрачного текста.
- Запикивание ругательств в аудиозаписях и видео по таймкодам.
- Обработка стикерпаков и анимированных стикеров, где поддерживается распознавание кадров.
- Прогресс обработки, дневной лимит для пользователей и отдельные настройки администратора.
- Командная строка для обработки файлов без Telegram.

Для статичных изображений бот распознаёт текст локально. При наличии локальной языковой модели он предлагает подходящую по смыслу замену, а затем проверяет и перерисовывает надпись. Если результат замены не удаётся подтвердить, обнаруженный мат размывается. Качество зависит от читаемости надписи; сложные изображения могут потребовать ручной проверки.

## Установка на Windows

Понадобятся Python 3.12, Git, FFmpeg (команды ffmpeg и ffprobe в PATH), Tesseract OCR с русским языковым пакетом (rus.traineddata) и стандартные шрифты Windows.

Откройте PowerShell и выполните:

~~~~powershell
git clone https://github.com/zapnikita95/cursewash.git
cd cursewash
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~~

Если Tesseract не найден в PATH, укажите путь к исполняемому файлу:

~~~~powershell
$env:TESSERACT_CMD = "C:\Program Files\Tesseract-OCR\tesseract.exe"
~~~~

Для дополнительного распознавания декоративного и плохо читаемого текста можно скачать [точную русскую модель Tesseract](https://github.com/tesseract-ocr/tessdata_best/blob/main/rus.traineddata) в отдельную папку, например C:\models\tessdata-best. Укажите путь к папке с файлом rus.traineddata:

~~~~powershell
$env:CURSEWASH_TESSDATA_BEST = "C:\models\tessdata-best"
~~~~

Загрузите локальные ONNX-модели распознавания целых строк. Скрипт проверяет контрольные суммы файлов.

~~~~powershell
.\.venv\Scripts\python.exe download_ocr_models.py
~~~~

Затем один раз загрузите резервные модели EasyOCR для русского и английского языков:

~~~~powershell
.\.venv\Scripts\python.exe -c "import easyocr; easyocr.Reader(['ru','en'], gpu=False)"
~~~~

### Запуск собственного Telegram-бота

1. Создайте бота через [@BotFather](https://t.me/BotFather).
2. Получите свой ключ на [OpenRouter](https://openrouter.ai/keys), если требуется обработка звука или дополнительная облачная проверка изображения.
3. Установите переменные окружения в PowerShell.

~~~~powershell
$env:TELEGRAM_BOT_TOKEN = "YOUR_BOT_TOKEN"
$env:OPENROUTER_API_KEY = "YOUR_OPENROUTER_KEY"
# Необязательно: ссылка на контакт администратора
$env:CURSEWASH_SUPPORT_URL = "https://t.me/YOUR_USERNAME"
~~~~

Выполните первый запуск и привяжите администратора:

~~~~powershell
.\.venv\Scripts\python.exe telegram_bot.py --init-claim
.\.venv\Scripts\python.exe telegram_bot.py
~~~~

Скопируйте одноразовый код с первой команды и отправьте своему боту команду /start с этим кодом. После привязки бот принимает обычные сообщения от пользователей. Администратор работает без дневного лимита; остальные пользователи получают 10 обработок в день.

Храните токен и ключ у себя. Для перезапуска достаточно снова задать переменные окружения и выполнить вторую команду. Повторная привязка администратора не требуется.

### Замена с учётом контекста

Установите [llama.cpp](https://github.com/ggml-org/llama.cpp) с программой llama-cli и скачайте совместимую инструкционную GGUF-модель, которая хорошо понимает русский язык. Укажите пути:

~~~~powershell
$env:CURSEWASH_LLAMA_CLI = "C:\models\llama-cli.exe"
$env:CURSEWASH_MODEL_PATH = "C:\models\model.gguf"
~~~~

Замена учитывает контекст всей надписи. Если в строке есть мат, программа перерисовывает всю строку, сохраняя остальные слова и знаки препинания. Для каждой строки она подбирает единый шрифт, толщину букв, цвет, контур, наклон и масштаб. При длинной замене программа сохраняет высоту букв и положение строки, использует свободное место в пределах изображения и при необходимости сжимает всю строку по ширине. Высота уменьшается только при существенной нехватке места. В каталоге fonts включены свободные шрифты с их лицензиями OFL. Системные шрифты используются с компьютера. Если точная гарнитура недоступна, программа выбирает близкое начертание. При отсутствии языковой модели доступны локальные языковые правила для распространённых словоформ. Настройку режима замены и размытия пользователь выбирает в меню Telegram-бота.

Для TGS-анимаций может потребоваться дополнительный пакет rlottie-python. Для более сложного восстановления фона доступно опциональное локальное заполнение через simple-lama-inpainting с предварительно скачанными весами big-lama.pt.

### Командная строка

~~~~powershell
.\.venv\Scripts\python.exe cursewash_cli.py image input.png output.png --mode rewrite
.\.venv\Scripts\python.exe cursewash_cli.py image input.webp output.webp --mode blur
.\.venv\Scripts\python.exe cursewash_cli.py audio input.mp4 output.mp4
~~~~

Для аудиофайлов используйте расширение результата .mp3. Для видео со звуком поддерживается MP4. Код возврата 2 в режиме замены означает, что часть обнаруженных слов пришлось размыть; обработанный файл при этом сохраняется.

## Данные и стоимость

- Изображения обрабатываются на компьютере, за исключением дополнительной проверки, которую пользователь отдельно включает в настройках бота.
- Для распознавания речи аудиоданные передаются через OpenRouter. Стоимость зависит от используемых моделей и действующих тарифов.
- Локальная статистика, настройки и файлы обработанных паков хранятся на машине с ботом. При публикации собственной копии исключайте конфигурацию, журналы и пользовательские данные.

## Разработка

~~~~powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
~~~~

Лицензия MIT. Проект вдохновлён [CurseBeep](https://github.com/FFloriani/cursebeep); здесь размещена самостоятельная реализация обработки русского текста и медиа.

## English summary

Self-hosted Russian profanity detection and censorship for Telegram stickers, sticker packs, images, audio and MP4 video. The project includes a local command-line interface, OCR and contextual replacement, blur fallback, word-timestamp audio censorship, per-user preferences and usage limits. Bring your own Telegram bot token, optional OpenRouter key, and optional local instruction model. Windows and Python 3.12 are the supported setup above.
