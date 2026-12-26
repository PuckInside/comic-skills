# Примеры: источники и лицензии

MIT-лицензия репозитория на картинки **не распространяется**. У каждой своя.

## `bitwam/` – CC0 1.0

- Комикс: [bitwam: Back in this world as myself](https://github.com/TheLemmaLlama/bitwam-Back-in-this-world-as-myself), автор TheLemmaLlama.
- Кадры: `storyboards/0 - prologue/` → `ai_a.png`, `al_m.png`, `am_b.png`, `am_j.png`, `an_h.png`, `an_i.png`.
- Лицензия: [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/deed.ru).
- Изменено: английские реплики заменены русскими, картинка очищена от шума. Русские версии тоже отданы под CC0 1.0.

## `pepper-carrot/` – CC BY 4.0

- Комикс: [Pepper&Carrot](https://www.peppercarrot.com), эпизод 2 «Rainbow potions», страница 4. Автор David Revoy.
- Based on the universe of Hereva created by David Revoy with contributions by Craig Maloney.
- Лицензия: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.ru).
- Файл взят из репозитория [ollm/OpenComic](https://github.com/ollm/OpenComic).
- Изменено: английские звуки стёрты и заменены русскими, фон под ними дорисован, картинка пересжата в JPEG. Это неофициальный перевод, автор комикса его не проверял и не одобрял.

Те же условия действуют для `docs/hero.jpg`, `docs/bubbles.jpg` и `docs/hard.jpg` (bitwam), `docs/sounds.jpg` и `docs/inpaint.jpg` (Pepper&Carrot).

## Повторить

```bash
pip install -r plugins/comic-typeset-ru/skills/comic-typeset-ru/requirements.txt
```

```bash
python examples/bitwam/make.py
```

```bash
python examples/pepper-carrot/make.py
```

Результат появится в `examples/*/out/`. Второй пример при первом запуске скачает PyTorch и модель LaMa (около 200 МБ сама модель).
