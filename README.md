<div align="center">

**English** · [Русский](README.ru.md) · [简体中文](README.zh.md) · [日本語](README.ja.md)

# MILF: comic translation, cleaning and typesetting for Claude

**Two Claude skills: send a page of a comic, manga or webtoon, get the same page back in another language.**

Claude reads the page and translates it. A script erases the original text<br>and letters the translation into the balloons, in the style of the original.

![Demo: a page, a request, the original erased, the translation lettered](docs/demo.gif)

![Code: MIT](docs/badge-mit.svg) ![Claude Code: plugin](docs/badge-code.svg) ![claude.ai: skill](docs/badge-ai.svg)

[Quick start](#quick-start) · [Languages](#languages) · [Examples](#examples) · [What to ask](#what-to-ask) · [AI label](#ai-label) · [Installation](#installation) · [Limitations](#limitations)

</div>

| Skill | What it does |
|---|---|
| **comic-translator** | Translates between any languages Claude knows. Keeps character voices, slang, swearing, accents, jokes and sound effects. Ends with a glossary, so the next chat keeps the same names and style. |
| **comic-typeset** | Erases the original text and letters the new one. Measures size, weight, slant and colour from the original. Replaces sound effects with a font that follows the original place, angle, size and outline; draws them in the artist’s manner if you ask. |

They work together or separately: take only the translation, or bring your own text.

## Quick start

In Claude Code, run one by one:

```text
/plugin marketplace add PuckInside/milf-comic-skills
```

```text
/plugin install comic-translator@milf
```

```text
/plugin install comic-typeset@milf
```

Then attach a page and write: “Translate this into Spanish and typeset it”.

For the Claude website and app, see [zip installation](#claudeai).

## Languages

![One English frame in Spanish, Japanese, Arabic, Russian and Korean](docs/hero.jpg)

![The same frames in French, German, Chinese, Hindi, Thai and Ukrainian](docs/languages.jpg)

The page can be in any language Claude can read. The layout is [tested](tests/test_langs.py) for 22 output languages:

- **Latin:** English, Spanish, Portuguese, French, German, Italian, Polish, Czech, Turkish, Vietnamese
- **Cyrillic and Greek:** Russian, Ukrainian, Greek
- **East Asian:** Japanese, Simplified and Traditional Chinese, Korean
- **Right to left:** Arabic, Persian, Hebrew
- **South and Southeast Asian:** Hindi, Thai

Each one follows its own rules:

- Japanese and Chinese break between words, never before a closing mark, and can be set in vertical columns.
- Arabic, Persian and Hebrew run right to left, with letters joined and numbers in the right order.
- In all-caps Latin lettering, the barred “I” is kept for the English pronoun only.
- French gets its space before “!” and “?”, Turkish its dotted “İ”, Greek capitals lose their accents.

Other languages use the general rules. If the font lacks a letter, the script says so.

## Examples

Every page below was made with these skills. Sources and scripts are in [`examples/`](examples).

### Dialogue

One point inside the balloon is enough. The script finds its edges, erases the letters, keeps the outline and tail, and picks the size and line breaks to fit the shape.

![Dialogue before and after](docs/bubbles.jpg)

### Difficult balloons

A balloon may be cut by the frame, covered by another one, or merged with it with no line between. The script rebuilds the whole oval (orange) and centres the text in the full balloon, not in the visible piece. A balloon that opens into the white gutter is centred up to the panel edge.

![Cut, covered and merged balloons](docs/hard.jpg)

In a [test](tests/test_center.py) on drawn balloons with a known centre, the average miss is 0.2 to 2.7% of the balloon size, depending on the type.

<sub>Comic: [bitwam](https://github.com/TheLemmaLlama/bitwam-Back-in-this-world-as-myself) by TheLemmaLlama, [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).</sub>

### A whole page

Dialogue, shouts and a sound effect on one page: original on the left, translation on the right.

![A Pepper&Carrot page before and after](docs/page.jpg)

<sub>Comic: [Pepper&Carrot](https://www.peppercarrot.com), episode 6, by David Revoy, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: text and sounds translated, background under the sounds redrawn.</sub>

### Sound effects

By default a sound is erased and lettered with a font: place, angle, height, slant, stroke width, colour and outline come from the original. This is quicker and uses fewer tokens.

Ask to “draw the sounds like the original”, and Claude tries to repeat the artist’s manner. This takes longer, and on complex art it can come out worse than the font. The examples below were made this way. Brush letters are assembled from the artist’s own strokes; even marker letters are drawn with a line of the same width.

![Sound effects before and after](docs/sounds.jpg)

When a sound sits on the artwork, the background under it has to be restored. The script fills simple backgrounds itself and uses the LaMa neural network for complex ones:

![Background restored under a sound effect](docs/inpaint.jpg)

<sub>Comic: [Pepper&Carrot](https://www.peppercarrot.com), episode 2, by David Revoy, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: sounds translated, background under them redrawn. [Details](examples/README.md).</sub>

## What to ask

Attach a page and ask in plain words:

| Request | Result |
|---|---|
| “Translate into French and typeset” | finished page |
| “Translate these pages” | text only, with notes and a glossary |
| “Translate carefully” | draft, critique, final version |
| “Typeset this, here is my translation: …” | your text, word for word |
| “Clean this page” | page without text |
| “Remove the noise” | image clean-up only, with waifu2x |

The typesetter returns three files (`xx` is the language code):

- `_xx.png` – finished page;
- `_clean.png` – page without text;
- `_check.png` – every edited place next to the original, plus the whole page.

## AI label

Every finished page carries a small semi-transparent label, so readers can tell AI work from a human translator’s work.

![The label in Spanish, Japanese and Russian](docs/label.jpg)

- It goes to the calmest spot at the top or bottom edge, away from balloons and sounds.
- It is written in the language of the page. The same note is stored in the file metadata.
- If a person translated the text, tell Claude their name. The label then credits them for the translation and Claude only for the lettering.
- The label can be removed only on request and for a good reason: you hold the rights or have permission, the AI work is credited elsewhere, or the page is not for publication. The metadata note stays. This rule protects the work of scanlators and the trust of readers.

## Installation

### Claude Code

The commands are in [Quick start](#quick-start). To update, run in a terminal:

```bash
claude plugin marketplace update milf
```

```bash
claude plugin update comic-typeset@milf
```

```bash
claude plugin update comic-translator@milf
```

### claude.ai

1. Download [comic-translator.zip](https://github.com/PuckInside/milf-comic-skills/raw/main/dist/comic-translator.zip) and [comic-typeset.zip](https://github.com/PuckInside/milf-comic-skills/raw/main/dist/comic-typeset.zip).
2. Open **Customize → Skills → + → Create skill → Upload a skill** and upload each archive.

Code execution must be on. The menu changes from time to time; the current path is in [Claude Help](https://support.claude.com/en/articles/12512180-use-skills-in-claude).

### Dependencies

Only the typesetter needs them. Claude installs them itself. To do it by hand:

```bash
pip install -r plugins/comic-typeset/skills/comic-typeset/requirements.txt
```

| What | When it is downloaded |
|---|---|
| NumPy, SciPy, Pillow, OpenCV, fontTools, Brotli, ncnn, BudouX | once, from PyPI |
| handwritten font for Latin and Cyrillic, waifu2x models | never, they ship with the skill |
| fonts for other scripts and other styles | on first use, from npm (needs `npm`) |
| rjieba, for Chinese word breaks | on the first Chinese page |
| PyTorch 2.8 and LaMa | on the first complex background under a sound |

<details>
<summary><b>Without Claude, from Python</b></summary>

```python
import sys; sys.path.insert(0, 'plugins/comic-typeset/skills/comic-typeset/scripts')
from page import run

run('page.jpg', out='01', lang='es',
    text=[('EDWARD, ¡PEDISTE DIEZ MINUTOS!', (520, 650)),
          ('Querido diario...', (660, 480), dict(font='caveat:600'))],
    sfx=[dict(text='¡TOC!', orig='PICK!',
              area=(727, 372, 838, 441), color='white')])
```

A line of dialogue needs any point inside its balloon. A sound needs a box around the letters and their colour. All parameters are described in [SKILL.md](plugins/comic-typeset/skills/comic-typeset/SKILL.md) (in Russian).

</details>

## How it works

```mermaid
flowchart LR
    A[Page] --> B[Claude reads<br>and translates]
    B --> C[waifu2x<br>removes noise]
    C --> D[Lettering style<br>is measured]
    D --> E[Balloons and sounds<br>are cleaned]
    E --> F[New text<br>and sounds]
    F --> G[Comparison sheet]
    G -->|worse than the original| D
    G -->|not worse| H[Done]
```

The main rule is **match the original**. If the artist’s sound effect breaks the frame or sits crooked, so does the translated one.

## Limitations

- Merged balloons with no line between them are split automatically if each has its own line of dialogue. For very irregular shapes, set the centre with `center` and the edges with `limit`.
- In semi-transparent painted balloons, the original text may not be erased completely.
- Small text in the artwork (boards, signs) is translated only if you ask.
- On Japanese, Korean and Chinese originals, the letter size is not measured: Claude sets it from the height of the characters. All examples above start from English.
- Drawing sounds in the artist’s manner is an extra on request and does not always work out.
- Drawn sound styles exist for Latin and Cyrillic. Other scripts use a font with a similar brush.
- Restored background is the network’s guess, not the artist’s drawing.
- The translations in the examples were made by AI and not checked by native speakers.
- Check the result by eye before publishing.

## Rights to other people’s comics

A translation is a derivative work. The comic’s licence decides whether you may publish it:

| Licence | Publishing a translation |
|---|---|
| CC0, public domain | yes |
| CC BY | yes, with author, licence and changes named |
| CC BY-SA | yes, under the same or a compatible licence |
| CC BY-NC | yes, non-commercially |
| any ND licence | only with the author’s permission |
| ordinary copyright | only with the rights holder’s permission |

## Licences

The code and skill texts are under [MIT](LICENSE). Everything else has its own licence:

- the [Shantell Sans](https://github.com/arrowtype/shantell-sans) font – [SIL OFL 1.1](plugins/comic-typeset/skills/comic-typeset/assets/LICENSE-shantell-sans.txt), partly [modified](plugins/comic-typeset/skills/comic-typeset/assets/FONTS.md);
- waifu2x models – [MIT](plugins/comic-typeset/skills/comic-typeset/assets/waifu2x/LICENSE.txt);
- LaMa – Apache 2.0, not included, downloaded when needed;
- images in `examples/` and `docs/` – [CC0 and CC BY 4.0](examples/README.md).
