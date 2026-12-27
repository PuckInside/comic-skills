# Examples: sources and licences

The repository's MIT licence does **not** cover the images. Each has its own licence.

The translations were made by AI and not checked by native speakers. Every translated page carries an AI label.

## `bitwam/` – CC0 1.0

- Comic: [bitwam: Back in this world as myself](https://github.com/TheLemmaLlama/bitwam-Back-in-this-world-as-myself) by TheLemmaLlama.
- Frames: `storyboards/0 - prologue/` → `ai_a.png`, `al_m.png`, `am_b.png`, `am_j.png`, `an_h.png`, `an_i.png`.
- Licence: [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
- Changes: English dialogue replaced with translations. The translated versions are also released under CC0 1.0.

## `pepper-carrot/` – CC BY 4.0

- Comic: [Pepper&Carrot](https://www.peppercarrot.com), episode 2 “Rainbow potions”, page 4, by David Revoy.
- Based on the universe of Hereva created by David Revoy with contributions by Craig Maloney.
- Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- The file comes from the [ollm/OpenComic](https://github.com/ollm/OpenComic) repository.
- Changes to episode 2: English sound effects erased and replaced with Russian, Spanish and Japanese ones, the background under them redrawn, the image recompressed as JPEG. This is an unofficial translation, neither checked nor endorsed by the author.
- Episode 6 “The Potion Contest”, pages 7 and 8 (`ep06_*`): English lettering from the [official translation repository](https://github.com/Deevad/peppercarrot_ep06_translation), CC BY 4.0. Changes: pages scaled down, dialogue and sound effects replaced with Russian ones, the background under the sounds redrawn. Also unofficial, neither checked nor endorsed by the author.

The same terms apply to the pictures in `docs/`: `sounds.jpg`, `inpaint.jpg` and `page.jpg` come from Pepper&Carrot, the other JPEG files and `shape.gif` from bitwam. `demo.gif` uses both.

## Reproduce

```bash
pip install -r plugins/comic-typeset/skills/comic-typeset/requirements.txt
```

```bash
python examples/bitwam/make.py
```

```bash
python examples/pepper-carrot/make.py
```

```bash
python examples/pepper-carrot/make_ep06.py
```

```bash
python examples/build_docs.py
```

```bash
python examples/build_shape.py
```

`build_shape.py` draws `docs/shape.gif`. `build_docs.py` copies the results next to the originals and assembles the pictures in `docs/`, except `demo.gif` and `label.jpg`, which were made with an earlier version of the skill; the last two sounds in `demo.gif` are from the current one. In `hard.jpg` it updates only the right column. Add a language code to build only that language, for example `ja`. The results go to `examples/*/out/`. On its first run a Pepper&Carrot example downloads PyTorch and the LaMa model (the model alone is about 200 MB).
