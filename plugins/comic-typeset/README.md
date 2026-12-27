# comic-typeset

Cleans and letters comic, manga and webtoon pages in any language. Measures the size, weight, slant and colour of the original letters, erases the text, letters the translation and sets sound effects in a font that follows the original place, angle and outline (draws them in the artist's manner on request). Removes image noise with waifu2x first. Adds a small AI label to every finished page.

```text
/plugin install comic-typeset --marketplace PuckInside/milf-comic-skills
```

Attach a page and write “typeset this”, “clean this page” or “remove the noise”. You get the finished page, the page without text, and a sheet that compares it with the original.

Needs Python 3. Claude installs the dependencies itself; by hand: `pip install -r skills/comic-typeset/requirements.txt`. Fonts for other scripts need `npm`; complex backgrounds under sounds need PyTorch and LaMa, downloaded on first use.
