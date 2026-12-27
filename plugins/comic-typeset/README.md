# comic-typeset

Version 0.9, not yet 1.0: check every page by eye.

Cleans and letters comic, manga and webtoon pages in any language. Measures the size, weight, slant and colour of the original letters, erases the text, letters the translation in lines that follow the shape of the balloon, and sets sound effects in a font along the original place, angle, bend and outline. Removes image noise with waifu2x if you ask. Adds a small AI label to every finished page.

```text
/plugin install comic-typeset --marketplace PuckInside/milf-comic-skills
```

Attach a page and write “typeset this”, “clean this page” or “remove the noise”. You get the finished page, the page without text, and a sheet that compares it with the original.

Needs Python 3. Claude installs the dependencies itself; by hand: `pip install -r skills/comic-typeset/requirements.txt`. Fonts for other scripts need `npm`; complex backgrounds under sounds need PyTorch and LaMa, downloaded on first use.
