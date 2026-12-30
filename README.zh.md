<div align="center">

[English](README.md) · [Русский](README.ru.md) · **简体中文** · [日本語](README.ja.md)

# Claude 漫画翻译、修图与嵌字

**两个 Claude 技能：发一页漫画或条漫，拿回同一页的另一种语言版本。**

Claude 阅读页面并翻译，脚本擦除原文，<br>再按原作的字体风格把译文嵌入气泡。

![演示：页面、请求、擦除原文、嵌入译文](docs/demo.gif)

![代码：MIT](docs/badge-mit.svg) ![Claude Code：插件](docs/badge-code.svg) ![claude.ai：技能](docs/badge-ai.svg)

[快速开始](#快速开始) · [语言](#语言) · [示例](#示例) · [怎么对 Claude 说](#怎么对-claude-说) · [AI 标记](#ai-标记) · [安装](#安装) · [局限](#局限)

</div>

| 技能 | 作用 |
|---|---|
| **comic-translator** | 在 Claude 掌握的任意语言之间翻译。保留角色语气、俚语、粗口、口音、笑话和拟声词。最后给出术语表，下次对话可沿用同样的人名和风格。 |
| **comic-typeset** | 擦除原文并嵌入新文字。字号、粗细、倾斜和颜色都按原作测量。换行贴合气泡的形状。拟声词用字体嵌入，位置、角度、弯曲、大小和描边都依照原作。始终去除图片噪点（waifu2x）。版本 0.10。 |

两者可以一起用，也可以单独用：只要译文，或者自带译文都行。

## 快速开始

在 Claude Code 中依次运行：

```text
/plugin marketplace add PuckInside/comic-skills
```

```text
/plugin install comic-translator@comic-skills
```

```text
/plugin install comic-typeset@comic-skills
```

然后附上页面并写：“翻译成中文并嵌字”。

Claude 网页版和应用请看[压缩包安装](#claudeai)。

## 语言

![同一格英文漫画的西班牙语、日语、阿拉伯语、俄语和韩语版本](docs/hero.jpg)

![相同画面的法语、德语、中文、印地语、泰语和乌克兰语版本](docs/languages.jpg)

原页面可以是 Claude 能读懂的任何语言。排版已在 22 种目标语言上[测试](tests/test_langs.py)：

- **拉丁字母：** 英语、西班牙语、葡萄牙语、法语、德语、意大利语、波兰语、捷克语、土耳其语、越南语
- **西里尔字母和希腊字母：** 俄语、乌克兰语、希腊语
- **东亚：** 日语、简体中文、繁体中文、韩语
- **从右到左：** 阿拉伯语、波斯语、希伯来语
- **南亚和东南亚：** 印地语、泰语

每种语言都有自己的规则：

- 中文和日语只在词与词之间换行，句末标点不会出现在行首，并支持竖排；
- 阿拉伯语、波斯语和希伯来语从右到左书写，字母正确连写，数字顺序正确；
- 全大写的拉丁字母中，只有英语代词“I”带横线；
- 法语在“!”和“?”前加空格，土耳其语使用带点的“İ”，希腊语大写去掉重音。

其他语言按通用规则处理。字体缺字时，脚本会给出提示。

## 示例

下面所有页面都由这两个技能制作。原图和脚本在 [`examples/`](examples)。

### 对话

只需给出气泡内的一个点。脚本会找到气泡边界，擦除文字，保留轮廓和尾巴，并按形状选择字号和换行。

![对话处理前后](docs/bubbles.jpg)

换行跟着气泡的形状走：窄气泡行数多，宽气泡行数少，顶部收尖时首行更短。下面始终是同一句台词，每一帧的排版都由脚本自己计算。

![气泡改变形状，文字随之重新换行](docs/shape.gif)

### 复杂气泡

气泡可能被画框截断、被其他气泡遮挡，或与相邻气泡连在一起而没有分界线。脚本会还原完整的椭圆（橙色），把文字放在整个气泡的中心，而不是可见部分的中心。与画格间白色空隙连在一起的气泡，则以画格边线以内的部分为准居中。

![被截断、被遮挡和相连的气泡](docs/hard.jpg)

在中心已知的手绘气泡[测试](tests/test_center.py)中，平均偏差为气泡尺寸的 0.2% 至 2.7%，因类型而异。

<sub>漫画：[bitwam](https://github.com/TheLemmaLlama/bitwam-Back-in-this-world-as-myself)，作者 TheLemmaLlama，[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/deed.zh-hans)。</sub>

### 整页示例

同一页上的对话、喊叫和拟声词：左为原作，右为译文。

![Pepper&Carrot 页面处理前后](docs/page.jpg)

<sub>漫画：[Pepper&Carrot](https://www.peppercarrot.com) 第 6 话，作者 David Revoy，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.zh-hans)。改动：翻译了文字和拟声词，补画了拟声词下的背景。</sub>

### 拟声词

先擦除拟声词，再用字体嵌入。Claude 在原作上标出两条线，一条沿字的上缘，一条沿下缘，新的文字填满两线之间，因此位置、字高、角度和弯曲都得以保留。颜色和描边取自原作。在耗时的处理开始之前，快速预览会显示哪些部分将被擦除。

![拟声词处理前后](docs/sounds.jpg)

拟声词直接画在画面上时，需要修复下面的背景。简单背景由脚本填充，复杂背景由 LaMa 神经网络补画：

![修复拟声词下的背景](docs/inpaint.jpg)

<sub>漫画：[Pepper&Carrot](https://www.peppercarrot.com) 第 2 话，作者 David Revoy，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.zh-hans)。改动：翻译了拟声词，补画了其下的背景。[详情](examples/README.md)。</sub>

### 日式漫画

黑白漫画有专门的模式，由 Claude 自动启用。它会找出页面上的所有文字，分开相连的气泡，拟声词用正立的字母排成竖列、阶梯或一行，并提示哪些文字还没有翻译。

## 怎么对 Claude 说

附上页面，用平常的话提出要求：

| 请求 | 结果 |
|---|---|
| “翻译成中文并嵌字” | 完成的页面 |
| “翻译这些页面” | 只有译文，附说明和术语表 |
| “仔细翻译” | 初稿、自评、定稿 |
| “嵌字，这是我的译文：……” | 一字不改地使用你的译文 |
| “修图，去掉文字” | 无字页面 |
| “嵌字并放大” | 两倍大小的完成页面（waifu2x） |

嵌字技能输出三个文件（`xx` 为语言代码）：

- `_xx.png`：完成的页面；
- `_clean.png`：无字页面；
- `_check.png`：整页与原图的对照；漫画模式以外，有疑问的气泡还会放大显示。

## AI 标记

每张完成的页面都带有一个半透明的小标记，让读者能分清 AI 的成果和译者的劳动。

![西班牙语、日语和俄语标记](docs/label.jpg)

- 标记放在页面上缘或下缘最空的位置，避开气泡和拟声词。
- 标记使用页面的语言，文件元数据中也有同样的说明。
- 如果译文出自真人，请把译者的名字告诉 Claude。标记会把翻译归于译者，Claude 只署嵌字。
- 无论出于什么理由，Claude 都不会应要求去掉标记。元数据中的说明也会保留。这条规则是为了尊重汉化组的劳动和读者的信任。

## 安装

### Claude Code

命令见[快速开始](#快速开始)。更新时在终端运行：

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

1. 下载 [comic-translator.zip](https://github.com/PuckInside/comic-skills/raw/main/dist/comic-translator.zip) 和 [comic-typeset.zip](https://github.com/PuckInside/comic-skills/raw/main/dist/comic-typeset.zip)。
2. 打开 **Plugins → Add → Upload plugin**，分别上传两个压缩包。如果侧边栏仍显示 Customize，则打开 **Customize → Skills → + → Create skill → Upload a skill**。

需要开启代码执行（Code execution）。菜单有时会变，最新路径见 [Claude 帮助中心](https://support.claude.com/en/articles/12512180-use-skills-in-claude)。

### 依赖

只有嵌字技能需要。Claude 会自动安装，手动安装如下：

```bash
pip install -r plugins/comic-typeset/skills/comic-typeset/requirements.txt
```

| 内容 | 何时下载 |
|---|---|
| NumPy、SciPy、Pillow、OpenCV、fontTools、Brotli、ncnn、BudouX、Pyphen | 一次，来自 PyPI |
| 拉丁和西里尔手写字体、waifu2x 模型 | 无需下载，已随技能提供 |
| 其他文字和风格的字体 | 首次使用时，来自 npm（需要 `npm`） |
| rjieba，用于中文分词 | 首次处理中文页面时 |
| PyTorch 2.8 和 LaMa | 首次遇到拟声词下的复杂背景时 |
| comictextdetector，漫画文字检测（95 MB） | 首次使用漫画模式时 |

<details>
<summary><b>不用 Claude，直接用 Python</b></summary>

```python
import sys; sys.path.insert(0, 'plugins/comic-typeset/skills/comic-typeset/scripts')
from page import run

run('page.jpg', out='01', lang='es',
    text=[('EDWARD, ¡PEDISTE DIEZ MINUTOS!', (520, 650)),
          ('Querido diario...', (660, 480), dict(font='caveat:600'))],
    sfx=[dict(text='¡TOC!', top=[(727, 380), (838, 372)],
              bottom=[(727, 441), (838, 433)], color='white')])
```

对话需要气泡内的任意一点，拟声词需要沿字上缘的线、沿下缘的线和颜色。全部参数见 [SKILL.md](plugins/comic-typeset/skills/comic-typeset/SKILL.md)（俄语）。

</details>

## 工作原理

```mermaid
flowchart LR
    A[页面] --> B[Claude 阅读<br>并翻译]
    B --> D[测量<br>字体风格]
    D --> E[清除气泡<br>和拟声词]
    E --> F[嵌入新文字<br>和拟声词]
    F --> G[对照图]
    G -->|不如原作| D
    G -->|不逊于原作| H[完成]
```

首要原则是**贴近原作**。如果原作的拟声词超出画框或歪斜，译文也一样。

## 局限

- 目前处理日式漫画的效果还不太好。
- 没有分界线的相连气泡，只要每个都有自己的台词，脚本就会自动分开。形状很不规则时，用 `center` 指定中心，用 `limit` 指定边界。
- 半透明的手绘气泡中，原文可能擦不干净。
- 标志、衣服上的印字和被遮住一半的文字，除非影响剧情，否则不作改动。
- 日语、韩语和中文原作的字号只在漫画模式下自动测量，其他情况由 Claude 按字高设定。以上示例都译自英语。
- 拟声词用字体嵌入，不会按作者的笔触重画。在密集的排线上，可能残留原文的细小痕迹。
- 窄气泡中的长单词可能会断词换行，或使整页字号变小。脚本会指出是哪一句造成的。
- 漫画模式下，黑底上带黑边的白色拟声词擦不干净；文字压住气泡轮廓的地方会残留细小痕迹。
- 补画的背景是神经网络的推测，不是作者的原画。
- 示例中的译文由 AI 完成，未经母语者校对。
- 发布前请自行检查结果。

## 他人漫画的版权

翻译属于演绎作品。能否发布取决于漫画的许可：

| 许可 | 发布译文 |
|---|---|
| CC0、公有领域 | 可以 |
| CC BY | 可以，须注明作者、许可和改动 |
| CC BY-SA | 可以，须采用相同或兼容的许可 |
| CC BY-NC | 可以，仅限非商业用途 |
| 带 ND 的许可 | 须经作者同意 |
| 一般版权 | 须经权利人同意 |

## 许可

代码和技能文本采用 [MIT](LICENSE)。其余部分各有许可：

- [Shantell Sans](https://github.com/arrowtype/shantell-sans) 字体：[SIL OFL 1.1](plugins/comic-typeset/skills/comic-typeset/assets/LICENSE-shantell-sans.txt)，部分[有修改](plugins/comic-typeset/skills/comic-typeset/assets/FONTS.md)；
- waifu2x 模型：[MIT](plugins/comic-typeset/skills/comic-typeset/assets/waifu2x/LICENSE.txt)；
- LaMa：Apache 2.0，不在仓库中，需要时下载；
- 来自 [manga-image-translator](https://github.com/zyddnys/manga-image-translator) 项目的 comictextdetector 模型：GPL-3.0，不在仓库中，需要时下载；
- `examples/` 和 `docs/` 中的图片：[CC0 和 CC BY 4.0](examples/README.md)。
