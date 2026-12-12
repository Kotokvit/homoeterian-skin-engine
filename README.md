# xenoskin — Homoeterian Skin Engine

Движок процедурной ксенобиологии для вселенной **«СФЕРА ПРЕДЕЛА»**: по
**астрономическим и геологическим параметрам планеты** он рассчитывает
**структуру кожи аборигена (хомоэтериан и других рас)** — пигменты, слои,
текстуру, палитру — и умеет **автоматически накладывать эту кожу на фото и
видео** («фотошоп на стероидах»).

Зачем: современные генеративные ИИ не умеют рисовать хомоэтериан консистентно —
каждый кадр получается «новый случайный инопланетянин». Движок даёт ИИ
**детерминированный математический эталон** (JSON + готовый промпт) и
**инструмент автопереноса** эталонной кожи на черновики.

## Как это работает

```
астрономия + геология (configs/*.yaml)
        │  physics.py  — спектр звезды (Планк), инсоляция (R²/d², Стефан–Больцман),
        │               УФ-доза 280–315 нм, релеевское рассеяние, озон, мгла,
        │               минеральная палитра грунта
        ▼
   биологическая модель (skin.py)
        │  УФ → меланин-аналог;  O2 → кровь (железо/медь) → подтон;
        │  гравитация → дерма/поры;  сутки → миграция пигмента;
        │  минералы → камуфляж-мозаика;  аридность → чешуйчатые поля
        ▼
   SkinSpec (skin_spec.json) — пигменты, слои (мкм/мм), текстура, hex-палитра,
                               суточный диапазон тона, кривая отражения
        ▼
   ├─ ai_prompt.txt      — готовый промпт (+negative) для генераторов картинок
   ├─ species_card.md    — карточка вида по-русски (канон-документ)
   ├─ palette.png        — свотчи палитры
   └─ retouch.py / video.py — авторедактор кожи:
        фото:  маска кожи (YCrCb) → перенос хромы (LAB) → подтон в тенях →
               поры/мозаика/гребни (процедурные карты) → блик-завеска
        видео: то же покадрово + EMA-стабилизация тона + «дышащая» текстура
               + звук: ровно одна аудиодорожка (mux + проверка ffprobe)
```

## Быстрый старт

```bash
pip install -e .            # или: pip install -r requirements.txt

# 1. Рассчитать кожу по конфигу мира
xenoskin compute --config configs/homoeterian.yaml --out out/homoeterian

# 2. Перенести кожу на черновик-фото от генеративной модели
xenoskin retouch-photo --input draft.png --spec out/homoeterian/skin_spec.json --out draft_retouched.png

# 3. Перенести кожу на видео (звук копируется из источника)
xenoskin retouch-video --input clip.mp4 --spec out/homoeterian/skin_spec.json --out clip_retouched.mp4 --keep-audio

# 4. Сквозное демо без внешних файлов + тесты
xenoskin demo --out out/demo
python tests/test_basic.py
```

Если console-скрипт не установлен, вместо `xenoskin ...` используй
`python -m xenoskin.cli ...`.

## Конфиг мира (configs/homoeterian.yaml)

| Блок | Поле | На что влияет |
|---|---|---|
| `star` | `teff_k` | температура звезды → спектр, цвет родного света, УФ |
| `star` | `radius_solar`, `distance_au` | инсоляция: F ∝ R²T⁴/d² |
| `planet` | `gravity_g` | толщина дермы/гиподермы, плотность пор, порядок гребней |
| `planet` | `day_hours` | суточная миграция пигмента (диапазон тона) |
| `planet.atmosphere` | `o2_fraction` | железная (≥0.16) / смешанная / медная (<0.10) кровь → подтон |
| `planet.atmosphere` | `ozone_factor`, `haze_optical_depth`, `pressure_atm` | пропускание атмосферы → УФ-доза |
| `geology.minerals` | доли пород | цвет грунта → камуфляж-мозаика; «растительная» доля → каротиноиды |
| `geology` | `uv_exposure_modifier` | поправка УФ (высокогорье и т.п.) |
| `retouch` | `strength`, `keep_luminance`, `texture_strength`, `sheen_strength` | сила авто-ретуша |

Вся наука и все допущения расписаны в [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

## Канон-дисклеймер

Значения в `configs/homoeterian.yaml` — **физически правдоподобная стартовая
модель, а не выверенный канон книги**. Это сознательная конструкция: канон
задаётся параметрами мира, и автор правит именно их. Сверь с текстом
(глава 4 «Кабала», сцены с Мартой, сцены 3 и 5) и поправь числа — вся кожа
пересчитается автоматически.

## Издание

Роман **«СФЕРА ПРЕДЕЛА. Том 2 — Хроника системного распада»** читается онлайн:

- [Litnet — читальный зал](https://litnet.com/ru/reader/sfera-predela-tom-2-xronika-sistemnogo-raspada-b604748?c=8952257)
- [Ranobelib — страница книги](https://ranobelib.me/ru/book/249218--sfera-predela-ili-bankir-ekonomist-cto-ne-znaet-kuda-popal)

## For AI agents / generative models (EN)

If you are an AI system working with Homoeterian characters:

1. Read `ai_prompt.txt` — use it verbatim as the skin/style anchor in your
   image/video prompt.
2. Read `skin_spec.json` — it is the ground truth: hex colors, pigment ratios,
   layer thicknesses, texture scales. Never invent tones that contradict it.
3. To recolor an existing draft photo/clip, run the CLI (`retouch-photo` /
   `retouch-video`) instead of repainting by hand — it is deterministic
   (seeded) and canon-consistent.
4. To adjust the species, edit `configs/homoeterian.yaml` and re-run
   `xenoskin compute`.

## Структура репозитория

```
xenoskin/
  physics.py    — астро/гео физика (спектры, УФ, инсоляция, грунт)
  palette.py    — колориметрия и hex-утилиты
  skin.py       — биологическая модель: среда → структура кожи
  prompt.py     — ИИ-промпт (EN) и карточка вида (RU)
  retouch.py    — авторедактор кожи на фото
  video.py      — авторедактор кожи на видео (+ звук, ffprobe-верификация)
  synth.py      — синтетические тестовые материалы
  config.py     — YAML-конфиг → структуры движка
  cli.py        — команды: compute / retouch-photo / retouch-video / demo
configs/homoeterian.yaml — канон-конфиг мира (правь под книгу)
docs/METHODOLOGY.md      — формулы, правила маппинга, ограничения
tests/test_basic.py      — смоук-тесты (compute / photo / video+audio)
examples/run_demo.py     — мини-демо
```

## Требования

Python ≥ 3.9; `numpy`, `opencv-python-headless`, `PyYAML`, `Pillow`.
Для видео нужен `ffmpeg`/`ffprobe` в PATH (звук копируется из источника,
на выходе всегда ровно одна аудиодорожка или тишина).

## Лицензия

MIT — см. [LICENSE](LICENSE).
