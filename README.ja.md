<div align="center">

[English](README.md) · [Русский](README.ru.md) · [简体中文](README.zh.md) · **日本語**

# Claude用 漫画の翻訳・文字消し・写植

**Claude用スキル2つのセット。漫画やウェブトゥーンのページを送ると、同じページが別の言語になって返ってきます。**

Claudeがページを読んで翻訳し、スクリプトが元の文字を消して、<br>原作の文字に合わせた書体で訳文をフキダシに入れます。

![デモ：ページ、依頼、文字消し、写植](docs/demo.gif)

![コード：MIT](docs/badge-mit.svg) ![Claude Code：プラグイン](docs/badge-code.svg) ![claude.ai：スキル](docs/badge-ai.svg)

[クイックスタート](#クイックスタート) · [対応言語](#対応言語) · [作例](#作例) · [頼み方](#頼み方) · [AI表示](#ai表示) · [インストール](#インストール) · [制限](#制限)

</div>

| スキル | 内容 |
|---|---|
| **comic-translator** | Claudeが扱えるあらゆる言語の間で翻訳します。キャラクターの口調、スラング、悪態、なまり、冗談、擬音を活かします。最後に用語集を出すので、次のチャットでも名前や文体を引き継げます。 |
| **comic-typeset** | 元の文字を消して新しい文字を入れます。大きさ、太さ、傾き、色は原作から測ります。改行はフキダシの形に合わせます。描き文字は、原作の位置、角度、曲がり、大きさ、フチに合わせてフォントで入れます。画像のノイズは常に除去します（waifu2x）。バージョン0.11。 |

2つ一緒でも、片方だけでも使えます。翻訳だけ頼むことも、自分の訳文を持ち込むこともできます。

## クイックスタート

Claude Codeで順に実行します。

```text
/plugin marketplace add PuckInside/comic-skills
```

```text
/plugin install comic-translator@comic-skills
```

```text
/plugin install comic-typeset@comic-skills
```

ページを添付して「日本語に翻訳して写植して」と書きます。

Claudeのウェブ版とアプリは[ZIPでのインストール](#claudeai)をご覧ください。

## 対応言語

![英語の1コマをスペイン語、日本語、アラビア語、ロシア語、韓国語にした例](docs/hero.jpg)

![同じコマのフランス語、ドイツ語、中国語、ヒンディー語、タイ語、ウクライナ語版](docs/languages.jpg)

元のページは、Claudeが読める言語なら何でもかまいません。組版は22の訳文言語で[テスト](tests/test_langs.py)しています。

- **ラテン文字：** 英語、スペイン語、ポルトガル語、フランス語、ドイツ語、イタリア語、ポーランド語、チェコ語、トルコ語、ベトナム語
- **キリル文字・ギリシャ文字：** ロシア語、ウクライナ語、ギリシャ語
- **東アジア：** 日本語、中国語（簡体字・繁体字）、韓国語
- **右から左：** アラビア語、ペルシャ語、ヘブライ語
- **南・東南アジア：** ヒンディー語、タイ語

言語ごとの決まりに従います。

- 日本語と中国語は文節や単語の切れ目で改行し、句読点を行頭に置きません。縦書きもできます。
- アラビア語、ペルシャ語、ヘブライ語は右から左に組み、文字をつなげ、数字の順序も正しく保ちます。
- 大文字だけのラテン文字では、横棒付きの「I」を英語の代名詞だけに使います。
- フランス語は「!」「?」の前に空白を入れ、トルコ語は点付きの「İ」を使い、ギリシャ語の大文字はアクセントを外します。

ほかの言語には共通の規則を使います。書体に文字がないときは、スクリプトが知らせます。

## 作例

以下のページはすべてこのスキルで作りました。元画像とスクリプトは[`examples/`](examples)にあります。

### セリフ

フキダシの中の1点を指定するだけです。スクリプトが境界を見つけて文字を消し、輪郭としっぽを残し、形に合う文字サイズと改行を選びます。

![セリフの処理前と処理後](docs/bubbles.jpg)

行はフキダシの形に沿います。細ければ行が増え、広ければ減り、上がすぼまれば最初の行が短くなります。下は同じひとつのセリフで、どのコマの配置もスクリプト自身が計算しています。

![フキダシの形が変わると、行の割り付けも変わる](docs/shape.gif)

### 難しいフキダシ

フキダシは、コマの枠で切れたり、別のフキダシに隠れたり、境界線なしでつながったりします。スクリプトは楕円全体（オレンジ）を復元し、見えている部分ではなくフキダシ全体の中心に文字を置きます。コマ間の白い余白とつながったフキダシは、コマの端までの部分を基準に中央揃えします。

![切れた、隠れた、つながったフキダシ](docs/hard.jpg)

中心が分かっている描画フキダシの[テスト](tests/test_center.py)では、ずれの平均はフキダシの大きさの0.2～2.7%です（種類によって異なります）。

<sub>漫画：[bitwam](https://github.com/TheLemmaLlama/bitwam-Back-in-this-world-as-myself)、作者 TheLemmaLlama、[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/deed.ja)。</sub>

### ページ全体

セリフ、叫び、描き文字のある1ページ。左が原作、右が翻訳です。

![Pepper&Carrotのページの処理前と処理後](docs/page.jpg)

<sub>漫画：[Pepper&Carrot](https://www.peppercarrot.com) 第6話、作者 David Revoy、[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.ja)。変更点：文字と擬音を翻訳し、擬音の下の背景を描き足しました。</sub>

### 描き文字

描き文字を消し、フォントで入れ直します。Claudeが原作の文字の上端と下端に沿って2本の線を引き、新しい文字がその間を埋めるので、位置、高さ、角度、曲がりが保たれます。色とフチは原作から取ります。時間のかかる処理の前に、消える部分をプレビューで確かめます。

![描き文字の処理前と処理後](docs/sounds.jpg)

絵の上に直接描かれた擬音は、下の背景を復元する必要があります。単純な背景はスクリプトが塗り、複雑な背景はニューラルネットワークのLaMaが描き足します。

![擬音の下の背景を復元](docs/inpaint.jpg)

<sub>漫画：[Pepper&Carrot](https://www.peppercarrot.com) 第2話、作者 David Revoy、[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.ja)。変更点：擬音を翻訳し、その下の背景を描き足しました。[詳細](examples/README.md)。</sub>

### 漫画モード

白黒の漫画には専用のモードがあり、Claudeが自動で使います。ページ上の文字をすべて見つけ、つながったフキダシを分け、擬音を正立した文字で縦、階段状、または横一列に置き、未翻訳の文字を知らせます。

## 頼み方

ページを添付して、普通の言葉で頼みます。

| 依頼 | 結果 |
|---|---|
| 「日本語に翻訳して写植して」 | 完成したページ |
| 「このページを翻訳して」 | 訳文のみ、メモと用語集付き |
| 「丁寧に翻訳して」 | 下訳、見直し、決定稿 |
| 「写植して。訳文はこれ：…」 | 訳文を一字一句そのまま使用 |
| 「文字を消して」 | 文字のないページ |
| 「写植して、拡大して」 | 2倍の大きさの完成ページ（waifu2x） |

写植スキルは3つのファイルを出力します（`xx`は言語コード）。

- `_xx.png`：完成したページ
- `_clean.png`：文字のないページ
- `_check.png`：ページ全体と原作の比較。漫画モード以外では、気になるフキダシも拡大表示

## AI表示

完成したページには必ず、半透明の小さな表示が入ります。読者がAIの作業と翻訳者の仕事を見分けられるようにするためです。

![スペイン語、日本語、ロシア語の表示](docs/label.jpg)

- 上端か下端のいちばん空いた場所に、フキダシや擬音を避けて置きます。
- ページの言語で書き、同じ内容をファイルのメタデータにも記録します。
- 人が翻訳した場合は、その名前をClaudeに伝えてください。翻訳者としてその名前を記し、Claudeは写植の担当としてだけ表示します。
- どのような理由があっても、頼まれただけではClaudeは表示を外しません。メタデータの記録も残ります。スキャンレーターの労力と読者の信頼を守るための決まりです。

## インストール

### Claude Code

コマンドは[クイックスタート](#クイックスタート)にあります。更新はターミナルで行います。

```bash
claude plugin marketplace update comic-skills
```

```bash
claude plugin update comic-typeset@comic-skills
```

```bash
claude plugin update comic-translator@comic-skills
```

### claude.ai

1. [comic-translator.zip](https://github.com/PuckInside/comic-skills/raw/main/dist/comic-translator.zip)と[comic-typeset.zip](https://github.com/PuckInside/comic-skills/raw/main/dist/comic-typeset.zip)をダウンロードします。
2. **Plugins → Add → Upload plugin**を開き、それぞれアップロードします。サイドバーにまだCustomizeがある場合は、**Customize → Skills → + → Create skill → Upload a skill**を開きます。

コード実行（Code execution）を有効にしておく必要があります。メニューは変わることがあるため、最新の手順は[Claudeのヘルプ](https://support.claude.com/en/articles/12512180-use-skills-in-claude)をご覧ください。

### 依存パッケージ

写植スキルだけが使います。Claudeが自動で入れますが、手動なら次のとおりです。

```bash
pip install -r plugins/comic-typeset/skills/comic-typeset/requirements.txt
```

| 内容 | ダウンロードの時期 |
|---|---|
| NumPy、SciPy、Pillow、OpenCV、fontTools、Brotli、ncnn、BudouX、Pyphen | 最初に1回、PyPIから |
| ラテン・キリル文字の手書き書体、waifu2xのモデル | 不要（スキルに同梱） |
| ほかの文字や書体 | 初めて使うとき、npmから（`npm`が必要） |
| rjieba（中国語の単語分割） | 初めて中国語のページを作るとき |
| PyTorch 2.8とLaMa | 擬音の下の複雑な背景を初めて処理するとき |
| comictextdetector、漫画の文字検出（95 MB） | 漫画モードを初めて使うとき |

<details>
<summary><b>Claudeを使わず、Pythonから</b></summary>

```python
import sys; sys.path.insert(0, 'plugins/comic-typeset/skills/comic-typeset/scripts')
from page import run

run('page.jpg', out='01', lang='es',
    text=[('EDWARD, ¡PEDISTE DIEZ MINUTOS!', (520, 650)),
          ('Querido diario...', (660, 480), dict(font='caveat:600'))],
    sfx=[dict(text='¡TOC!', top=[(727, 380), (838, 372)],
              bottom=[(727, 441), (838, 433)], color='white')])
```

セリフにはフキダシ内の任意の1点、擬音には文字の上端の線、下端の線と色が必要です。すべての引数は[SKILL.md](plugins/comic-typeset/skills/comic-typeset/SKILL.md)（ロシア語）にあります。

</details>

## 仕組み

```mermaid
flowchart LR
    A[ページ] --> B[Claudeが読んで<br>翻訳]
    B --> D[文字の特徴を<br>測定]
    D --> E[フキダシと擬音を<br>消去]
    E --> F[新しい文字と<br>擬音]
    F --> G[比較シート]
    G -->|原作に劣る| D
    G -->|劣らない| H[完成]
```

いちばんの決まりは**原作に似せること**です。原作の擬音が枠からはみ出したり傾いたりしていれば、訳文も同じにします。

## 制限

- 漫画（マンガ）への対応はまだ不十分です。
- 境界線なしでつながったフキダシは、それぞれにセリフがあれば自動で分けます。形がかなり不規則なときは、`center`で中心、`limit`で境界を指定します。
- 絵の具で描いた半透明のフキダシでは、元の文字が消えきらないことがあります。
- ロゴ、服のプリント、半分隠れた文字は、場面の意味に関わらないかぎり、そのままにします。
- 日本語、韓国語、中国語の原作では、文字サイズを自動で測るのは漫画モードだけです。それ以外はClaudeが字の高さから決めます。上の作例はすべて英語からの翻訳です。
- 描き文字はフォントで入れ、作者のタッチでは描き直しません。濃いハッチングの上には、元の文字の細かい跡が残ることがあります。
- 細いフキダシの長い単語は、途中で改行されたり、ページ全体の文字を小さくしたりすることがあります。原因のセリフはスクリプトが知らせます。
- 漫画モードでは、黒地にある黒フチの白い擬音は完全には消えません。文字がフキダシの輪郭に重なる所には細かい跡が残ります。
- 描き足した背景はニューラルネットワークの推測で、作者の絵ではありません。
- 作例の訳文はAIによるもので、母語話者の確認を受けていません。
- 公開する前に、必ず目で確認してください。

## 他人の漫画と権利

翻訳は二次的著作物です。公開できるかどうかは漫画のライセンスで決まります。

| ライセンス | 翻訳の公開 |
|---|---|
| CC0、パブリックドメイン | 可 |
| CC BY | 可（作者、ライセンス、変更点を明記） |
| CC BY-SA | 可（同じか互換のライセンスで） |
| CC BY-NC | 可（非営利のみ） |
| ND付き | 作者の許可が必要 |
| 通常の著作権 | 権利者の許可が必要 |

## ライセンス

コードとスキルの文章は[MIT](LICENSE)です。ほかはそれぞれのライセンスに従います。

- 書体 [Shantell Sans](https://github.com/arrowtype/shantell-sans)：[SIL OFL 1.1](plugins/comic-typeset/skills/comic-typeset/assets/LICENSE-shantell-sans.txt)、一部[改変](plugins/comic-typeset/skills/comic-typeset/assets/FONTS.md)
- waifu2xのモデル：[MIT](plugins/comic-typeset/skills/comic-typeset/assets/waifu2x/LICENSE.txt)
- LaMa：Apache 2.0（リポジトリには含まず、必要なときにダウンロード）
- [manga-image-translator](https://github.com/zyddnys/manga-image-translator) のcomictextdetectorモデル：GPL-3.0（リポジトリには含まず、必要なときにダウンロード）
- `examples/`と`docs/`の画像：[CC0とCC BY 4.0](examples/README.md)
