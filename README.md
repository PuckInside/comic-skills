<div align="center">

# Комикс на русском: перевод, клин, тайпсет

Два скилла для Claude. Присылаешь страницу – получаешь её же, но на русском.

![Оригинал, клин и готовая страница](docs/hero.jpg)

![Лицензия MIT](https://img.shields.io/badge/код-MIT-ffcf4a) ![Claude Code](https://img.shields.io/badge/Claude_Code-плагин-14161b) ![claude.ai](https://img.shields.io/badge/claude.ai-скилл-14161b)

[Установка](#установка) · [Как пользоваться](#как-пользоваться) · [Примеры](#примеры) · [Как это работает](#как-это-работает) · [Ограничения](#ограничения)

</div>

| Скилл | Что делает |
|---|---|
| **comic-translator-ru** | Переводит с английского: голос героев, сленг, мат, акценты, шутки, звуки. В конце даёт глоссарий, чтобы продолжить в следующем чате с теми же именами и стилем. |
| **comic-typeset-ru** | Стирает английский текст и ставит русский. Размер, толщину, наклон и цвет букв измеряет по оригиналу. Рисованные звуки перерисовывает. |

Работают вместе и по отдельности: можно взять только перевод или принести свой текст.

## Примеры

Все картинки ниже сделаны этими скиллами. Скрипты для повтора лежат в [`examples/`](examples).

### Реплики

Скилл находит бабл по одной точке внутри, стирает буквы, сохраняет контур и хвостик, подбирает кегль и переносы под форму бабла.

![Реплики до и после](docs/bubbles.jpg)

<sub>[bitwam](https://github.com/TheLemmaLlama/bitwam-Back-in-this-world-as-myself), автор TheLemmaLlama, [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/deed.ru).</sub>

### Звуки

«Gulp» → «ГЛЫК», «Splurp!» → «ТЬФУУ!», «sssplat» → «СССПЛЮХ». Цвет, место и направление строки взяты у оригинала.

![Звуки до и после](docs/sounds.jpg)

Звук стоит прямо на рисунке – под ним нужно восстановить фон. Простой фон скрипт заливает сам, сложный дорисовывает нейросеть LaMa:

![Восстановление фона под звуком](docs/inpaint.jpg)

<sub>[Pepper&Carrot](https://www.peppercarrot.com), эпизод 2, автор David Revoy, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.ru). Изменено: звуки переведены, фон под ними дорисован. [Подробнее](examples/README.md).</sub>

## Установка

### Claude Code

Добавить репозиторий:

```text
/plugin marketplace add OWNER/comic-skills-ru
```

Поставить скиллы:

```text
/plugin install comic-translator-ru@comic-skills-ru
```

```text
/plugin install comic-typeset-ru@comic-skills-ru
```

### claude.ai

1. Скачать [comic-translator-ru.zip](https://github.com/OWNER/comic-skills-ru/raw/main/dist/comic-translator-ru.zip) и [comic-typeset-ru.zip](https://github.com/OWNER/comic-skills-ru/raw/main/dist/comic-typeset-ru.zip).
2. Открыть **Customize → Skills → + → Create skill → Upload a skill** и загрузить каждый архив.

Нужно включённое выполнение кода (Code execution). Меню иногда меняется, актуальный путь – в [справке Claude](https://support.claude.com/en/articles/12512180-use-skills-in-claude).

### Зависимости

Нужны только тайпсету. Claude ставит их сам, вручную – так:

```bash
pip install -r plugins/comic-typeset-ru/skills/comic-typeset-ru/requirements.txt
```

| Что | Когда скачивается |
|---|---|
| NumPy, SciPy, Pillow, OpenCV, fontTools, Brotli, ncnn | один раз, с PyPI |
| рукописный шрифт, модели waifu2x | ничего не качается, лежат в скилле |
| другие шрифты | при выборе шрифта, из npm (нужен `npm`) |
| PyTorch 2.8 и LaMa | при первом сложном фоне под звуком |

## Как пользоваться

Приложить страницу и написать обычными словами:

| Запрос | Результат |
|---|---|
| «Переведи и сделай тайп» | готовая русская страница |
| «Переведи страницы» | только текст, с заметками и глоссарием |
| «Заклинь» | страница без текста |
| «Сделай тайп, вот мой перевод: …» | твой текст слово в слово |
| «Переведи тщательно» | черновик, критика, чистовик |
| «Убери шум» | только чистка картинки через waifu2x |

На выходе тайпсета три файла: `_ru.png` (готово), `_clean.png` (без текста), `_check.png` (сравнение каждого места с оригиналом).

<details>
<summary><b>Без Claude, из Python</b></summary>

```python
import sys; sys.path.insert(0, 'plugins/comic-typeset-ru/skills/comic-typeset-ru/scripts')
from page import run

run('page.jpg', out='01',
    text=[('Эдвард, ты просил десять минут!', (520, 650)),
          ('Дорогой дневник...', (660, 480), dict(font='caveat:600'))],
    sfx=[dict(text='ТЫК!', orig='PICK!', style='brush',
              area=(727, 372, 838, 441), color='white')])
```

Реплике нужна любая точка внутри бабла, звуку – рамка вокруг букв и их цвет. Все параметры описаны в [SKILL.md](plugins/comic-typeset-ru/skills/comic-typeset-ru/SKILL.md).

</details>

## Как это работает

```mermaid
flowchart LR
    A[Страница] --> B[Claude читает<br>и переводит]
    B --> C[waifu2x<br>убирает шум]
    C --> D[Стиль букв<br>измеряется]
    D --> E[Клин баблов<br>и звуков]
    E --> F[Русский текст<br>и звуки]
    F --> G[Лист сравнения]
    G -->|хуже оригинала| D
    G -->|не хуже| H[Готово]
```

Главное правило – **похоже на оригинал**. Если у художника звук вылезает за рамку или стоит криво, в русской версии он стоит так же.

## Ограничения

- Слитые баблы без контура между ними скрипт делит сам, если у каждого своя реплика. Если форма сильно неправильная, центр правится через `center`, границы – через `limit`.
- Мелкие надписи в рисунке (доски, вывески) сами не переводятся: Claude нужно попросить.
- Перевод рассчитан на английский. Тайпсет работает и с японским, корейским, китайским, но размер букв там задаётся вручную.
- Дорисованный фон – догадка нейросети, а не рисунок автора.
- Результат стоит просмотреть глазами до публикации.

## Чужие комиксы и права

Перевод – производная работа. Можно ли его выкладывать, решает лицензия комикса:

| Лицензия | Публиковать перевод |
|---|---|
| CC0, общественное достояние | да |
| CC BY | да, указав автора, лицензию и изменения |
| CC BY-SA | да, под той же или совместимой лицензией |
| CC BY-NC | да, но без коммерции |
| с пометкой ND | только с разрешения автора |
| обычный копирайт | только с разрешения правообладателя |

## Лицензии

Код и тексты скиллов – [MIT](LICENSE). Остальное под своими лицензиями:

- шрифт [Shantell Sans](https://github.com/arrowtype/shantell-sans) – [SIL OFL 1.1](plugins/comic-typeset-ru/skills/comic-typeset-ru/assets/LICENSE-shantell-sans.txt);
- модели waifu2x – [MIT](plugins/comic-typeset-ru/skills/comic-typeset-ru/assets/waifu2x/LICENSE.txt);
- LaMa – Apache 2.0, в репозиторий не входит, скачивается при необходимости;
- картинки в `examples/` и `docs/` – [CC0 и CC BY 4.0](examples/README.md).
