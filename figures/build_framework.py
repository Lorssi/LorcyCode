from pathlib import Path

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR, MSO_AUTO_SIZE
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn

OUT_DIR = Path(__file__).resolve().parent
PPTX_PATH = OUT_DIR / "猪业疾病预警_多智能体框架图_v1.pptx"

FONT = "Microsoft YaHei"

INK = "1F2937"
MUTED = "5B6472"
WHITE = "FFFFFF"
CARD_LINE = "D9E2F0"

# palette: soft fill + border + accent
RED_FILL, RED_LINE, RED = "FCEBE9", "E4B1AC", "B84A43"
BLUE_FILL, BLUE_LINE, BLUE = "EAF2FB", "B7CEE8", "2F5F8F"
PURPLE_FILL, PURPLE_LINE, PURPLE = "F2EBF9", "D0C0E6", "70509A"
GREEN_FILL, GREEN_LINE, GREEN = "EAF5EC", "B2D4B9", "3E7D4E"
AMBER_FILL, AMBER_LINE, AMBER = "FFF4E2", "E8C58D", "A66A18"
GREY_FILL, GREY_LINE, GREY = "F4F6F9", "D6DEE8", "596579"


def rgb(value: str) -> RGBColor:
    return RGBColor.from_string(value)


def set_run_font(run, size=10, bold=False, color=INK, name=FONT):
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = rgb(color)
    rpr = run._r.get_or_add_rPr()
    for tag in ("a:latin", "a:ea", "a:cs"):
        el = rpr.find(qn(tag))
        if el is None:
            el = rpr.makeelement(qn(tag), {})
            rpr.append(el)
        el.set("typeface", name)


def add_box(slide, x, y, w, h, fill, line, line_width=1.0, rounded=True, adjust=0.10):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(
        shape_type, Inches(x), Inches(y), Inches(w), Inches(h)
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(fill)
    shape.line.color.rgb = rgb(line)
    shape.line.width = Pt(line_width)
    shape.shadow.inherit = False
    if rounded:
        try:
            shape.adjustments[0] = adjust
        except Exception:
            pass
    return shape


def add_text(
    slide,
    x,
    y,
    w,
    h,
    text,
    size=10,
    bold=False,
    color=INK,
    align=PP_ALIGN.LEFT,
    anchor=MSO_ANCHOR.TOP,
    line_spacing=1.0,
    margins=(0.04, 0.02, 0.02, 0.02),
):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.margin_left = Inches(margins[0])
    tf.margin_right = Inches(margins[1])
    tf.margin_top = Inches(margins[2])
    tf.margin_bottom = Inches(margins[3])
    tf.vertical_anchor = anchor
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    r = p.add_run()
    r.text = text
    set_run_font(r, size=size, bold=bold, color=color)
    return tb


def add_multiline(
    slide,
    x,
    y,
    w,
    h,
    lines,
    size=9,
    color=INK,
    align=PP_ALIGN.LEFT,
    anchor=MSO_ANCHOR.TOP,
    line_spacing=1.0,
    bullet=False,
):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.01)
    tf.margin_bottom = Inches(0.01)
    tf.vertical_anchor = anchor
    first = True
    for line in lines:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.alignment = align
        p.line_spacing = line_spacing
        r = p.add_run()
        r.text = ("· " + line) if bullet else line
        set_run_font(r, size=size, color=color)
    return tb


def add_tag(slide, x, y, w, h, text, fill, line, color, size=9):
    add_box(slide, x, y, w, h, fill, line, line_width=0.8, adjust=0.18)
    add_text(
        slide,
        x,
        y,
        w,
        h,
        text,
        size=size,
        bold=True,
        color=color,
        align=PP_ALIGN.CENTER,
        anchor=MSO_ANCHOR.MIDDLE,
        margins=(0.01, 0.01, 0.01, 0.01),
    )


def add_arrow(slide, x, y, w, h, direction="right", fill="8FA3B8", line="8FA3B8"):
    shape_type = MSO_SHAPE.RIGHT_ARROW if direction == "right" else MSO_SHAPE.UP_ARROW
    shape = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(fill)
    shape.line.color.rgb = rgb(line)
    shape.line.width = Pt(0.5)
    shape.shadow.inherit = False
    return shape


def add_card(slide, x, y, w, h, title, body, skill, accent):
    add_box(slide, x, y, w, h, WHITE, CARD_LINE, line_width=1.0, adjust=0.10)
    add_box(slide, x, y + 0.10, 0.06, h - 0.20, accent, accent, line_width=0.1, rounded=False)
    add_text(slide, x + 0.14, y + 0.07, w - 0.22, 0.28, title, size=11.5, bold=True, color=INK)
    add_text(slide, x + 0.14, y + 0.35, w - 0.22, 0.28, body, size=8.4, color=MUTED)
    add_text(slide, x + 0.14, y + 0.61, w - 0.22, 0.18, skill, size=7.8, bold=True, color=accent)


def add_step(slide, x, y, w, h, text, fill, line, color):
    add_box(slide, x, y, w, h, fill, line, line_width=0.9, adjust=0.12)
    add_text(
        slide,
        x,
        y,
        w,
        h,
        text,
        size=7.9,
        color=color,
        align=PP_ALIGN.CENTER,
        anchor=MSO_ANCHOR.MIDDLE,
        margins=(0.02, 0.02, 0.02, 0.02),
    )


def add_pill(slide, x, y, w, h, text, fill, line, color, size=8.3):
    add_box(slide, x, y, w, h, fill, line, line_width=0.8, adjust=0.25)
    add_text(
        slide,
        x,
        y,
        w,
        h,
        text,
        size=size,
        color=color,
        align=PP_ALIGN.LEFT,
        anchor=MSO_ANCHOR.MIDDLE,
        margins=(0.08, 0.02, 0.02, 0.02),
    )


def setup_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = rgb(WHITE)
    return slide


# ------------------------------------------------------------
# Slide 1: overall framework
# ------------------------------------------------------------
prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)

slide = setup_slide(prs)

add_text(
    slide,
    0.45,
    0.22,
    9.9,
    0.45,
    "图1 基于多技能智能体的猪业疾病风险预警总体框架",
    size=20.5,
    bold=True,
)
add_text(
    slide,
    0.47,
    0.66,
    9.9,
    0.28,
    "领域知识 × 过程技能 × 多智能体协同：把“通用建模流程”落到“猪业风险预警”",
    size=10.4,
    color=MUTED,
)
add_tag(
    slide,
    10.62,
    0.28,
    2.22,
    0.40,
    "研究对象：PRRS相关流产异常",
    RED_FILL,
    RED_LINE,
    RED,
    size=8.8,
)

# application layer
add_box(slide, 0.45, 1.10, 12.42, 0.78, RED_FILL, RED_LINE, line_width=1.0, adjust=0.08)
add_tag(slide, 0.60, 1.18, 0.78, 0.28, "应用层", WHITE, RED_LINE, RED, size=8.8)
add_text(
    slide,
    1.48,
    1.14,
    11.15,
    0.32,
    "猪场级 PRRS 相关流产异常风险预警｜1–7 / 8–14 / 15–21 天",
    size=12.2,
    bold=True,
    color=INK,
)
add_text(
    slide,
    1.48,
    1.44,
    11.15,
    0.24,
    "对象：规模化猪场与繁殖母猪｜输出：场级风险概率与预警决策",
    size=9.0,
    color=MUTED,
)

# agent layer
add_box(slide, 0.45, 2.02, 12.42, 1.40, BLUE_FILL, BLUE_LINE, line_width=1.0, adjust=0.07)
add_tag(slide, 0.60, 2.10, 0.88, 0.28, "智能体层", WHITE, BLUE_LINE, BLUE, size=8.8)
add_text(
    slide,
    1.58,
    2.08,
    10.8,
    0.28,
    "多智能体协同闭环：设计 → 实现 → 评估 → 优化",
    size=11.0,
    bold=True,
    color=BLUE,
)

card_y = 2.47
card_w = 3.78
card_h = 0.82
add_card(
    slide,
    0.60,
    card_y,
    card_w,
    card_h,
    "预警模型架构师",
    "围绕3个预测窗和15维猪场特征设计方案",
    "技能｜建模",
    PURPLE,
)
add_card(
    slide,
    4.78,
    card_y,
    card_w,
    card_h,
    "预警模型工程师",
    "生成可执行代码并完成训练与自修复",
    "技能｜训练调试",
    PURPLE,
)
add_card(
    slide,
    8.96,
    card_y,
    card_w,
    card_h,
    "预警评估分析师",
    "分窗口评估P/R/F1/AUC并诊断瓶颈",
    "技能｜评估诊断",
    PURPLE,
)
add_arrow(slide, 4.40, card_y + 0.28, 0.36, 0.28, direction="right", fill="A9BCD1", line="A9BCD1")
add_arrow(slide, 8.58, card_y + 0.28, 0.36, 0.28, direction="right", fill="A9BCD1", line="A9BCD1")

# source layers
source_y = 3.62
source_h = 1.58

# skill source
add_box(slide, 0.45, source_y, 6.02, source_h, PURPLE_FILL, PURPLE_LINE, line_width=1.0, adjust=0.07)
add_tag(slide, 0.60, source_y + 0.08, 1.62, 0.27, "技能蒸馏（How）", WHITE, PURPLE_LINE, PURPLE, size=8.2)
add_text(
    slide,
    0.60,
    source_y + 0.37,
    5.72,
    0.24,
    "经验源｜工作点1源码 · 提示词 · 工具轨迹 · 运行日志 · 失败案例 · 历史方案",
    size=8.6,
    color=INK,
)
add_text(
    slide,
    0.60,
    source_y + 0.66,
    5.72,
    0.24,
    "采集 → 归纳 → 约束化 → 回放验证 → 版本固化",
    size=9.2,
    bold=True,
    color=PURPLE,
)
add_text(
    slide,
    0.60,
    source_y + 0.98,
    5.72,
    0.42,
    "输出｜建模技能 · 训练调试技能 · 评估诊断技能 · 经验检索技能",
    size=8.8,
    color=INK,
)

# domain knowledge source
add_box(slide, 6.83, source_y, 6.04, source_h, BLUE_FILL, BLUE_LINE, line_width=1.0, adjust=0.07)
add_tag(slide, 6.98, source_y + 0.08, 1.80, 0.27, "领域知识（What）", WHITE, BLUE_LINE, BLUE, size=8.2)
add_text(
    slide,
    6.98,
    source_y + 0.37,
    5.70,
    0.24,
    "领域源｜企业数据字典 · 兽医/生产专家规则 · PRRS文献/行业规范",
    size=8.6,
    color=INK,
)
add_text(
    slide,
    6.98,
    source_y + 0.66,
    5.70,
    0.24,
    "抽取 → 文献核对 → 专家确认 → 知识卡固化",
    size=9.2,
    bold=True,
    color=BLUE,
)
add_text(
    slide,
    6.98,
    source_y + 0.98,
    5.70,
    0.42,
    "输出｜风险定义（7日滚动流产率）· 0.25%阈值 · 特征语义 · 预测窗 · 评价代价",
    size=8.8,
    color=INK,
)

# arrows: source -> agent
add_arrow(slide, 3.25, 3.39, 0.28, 0.22, direction="up", fill="B6A2CF", line="B6A2CF")
add_arrow(slide, 9.62, 3.39, 0.28, 0.22, direction="up", fill="A9C2DE", line="A9C2DE")

# data layer
data_y = 5.55
add_box(slide, 0.45, data_y, 12.42, 1.12, GREEN_FILL, GREEN_LINE, line_width=1.0, adjust=0.07)
add_tag(slide, 0.60, data_y + 0.08, 1.25, 0.27, "猪业数据与任务", WHITE, GREEN_LINE, GREEN, size=8.2)
add_text(
    slide,
    0.60,
    data_y + 0.37,
    11.95,
    0.24,
    "459个猪场（2023.01–2024.12）｜生产数据：存栏、后备母猪、7日离场比例、近7日流产率",
    size=9.0,
    color=INK,
)
add_text(
    slide,
    0.60,
    data_y + 0.68,
    11.95,
    0.30,
    "15维特征 + mask｜标签：1–7 / 8–14 / 15–21天｜风险定义：7日滚动流产率 > 0.25%｜评价：分窗口P/R/F1/AUC，Recall优先",
    size=9.0,
    color=INK,
)

# arrows: data -> source layers
add_arrow(slide, 3.25, 5.22, 0.28, 0.30, direction="up", fill="A8C8AF", line="A8C8AF")
add_arrow(slide, 9.62, 5.22, 0.28, 0.30, direction="up", fill="A8C8AF", line="A8C8AF")

add_text(
    slide,
    0.45,
    6.82,
    12.42,
    0.42,
    "注：技能来自工作点1的研发过程经验，领域知识来自企业数据、兽医/生产专家与文献；两条链在智能体上下文汇合。LLM仅作归纳、结构化与脚本生成工具，不作为知识来源本身。",
    size=7.6,
    color=MUTED,
)

# ------------------------------------------------------------
# Slide 2: provenance and distillation path
# ------------------------------------------------------------
slide = setup_slide(prs)

add_text(
    slide,
    0.45,
    0.22,
    12.1,
    0.45,
    "图2 技能与专家知识的来源、蒸馏与校验路径",
    size=20.5,
    bold=True,
)
add_text(
    slide,
    0.47,
    0.66,
    12.2,
    0.28,
    "把“蒸馏”画成可追溯的知识工程链：每条技能/知识卡都能回到源文件、运行日志或专家确认",
    size=10.4,
    color=MUTED,
)

# track A
add_box(slide, 0.45, 1.30, 10.25, 2.20, PURPLE_FILL, PURPLE_LINE, line_width=1.0, adjust=0.05)
add_tag(slide, 0.60, 1.38, 3.55, 0.27, "A 过程技能（How）｜工作点1的研发轨迹", WHITE, PURPLE_LINE, PURPLE, size=8.2)

src_y = 1.78
src_h = 1.58
add_box(slide, 0.60, src_y, 2.65, src_h, WHITE, CARD_LINE, line_width=0.8, adjust=0.08)
add_text(slide, 0.72, src_y + 0.08, 2.40, 0.24, "经验源｜工作点1", size=9.0, bold=True, color=PURPLE)
add_multiline(
    slide,
    0.72,
    src_y + 0.36,
    2.40,
    1.10,
    ["系统提示词 / 训练模板", "工具调用与执行轨迹", "运行日志 / 失败案例", "历史最优方案与评估记录"],
    size=8.2,
    color=INK,
    bullet=True,
    line_spacing=1.05,
)

add_box(slide, 3.45, src_y, 4.15, src_h, WHITE, CARD_LINE, line_width=0.8, adjust=0.08)
add_text(slide, 3.58, src_y + 0.08, 3.90, 0.24, "蒸馏过程｜每一步保留来源与校验记录", size=9.0, bold=True, color=PURPLE)
step_y = src_y + 0.40
step_w = 0.88
step_h = 0.58
step_x = [3.58, 4.62, 5.66, 6.70]
step_texts = ["采集\n归纳", "约束化\n表达", "回放\n验证", "版本\n固化"]
for idx, (sx, st) in enumerate(zip(step_x, step_texts)):
    add_step(slide, sx, step_y, step_w, step_h, st, PURPLE_FILL, PURPLE_LINE, PURPLE)
    if idx < 3:
        add_arrow(slide, sx + step_w + 0.02, step_y + 0.21, 0.14, 0.16, fill="B6A2CF", line="B6A2CF")
add_text(
    slide,
    3.58,
    src_y + 1.10,
    3.92,
    0.38,
    "产出｜建模 / 训练调试 / 评估诊断 / 经验检索四类技能",
    size=8.4,
    color=INK,
)
add_arrow(slide, 3.26, src_y + 0.72, 0.16, 0.18, direction="right", fill="B6A2CF", line="B6A2CF")

add_box(slide, 7.80, src_y, 2.75, src_h, WHITE, CARD_LINE, line_width=0.8, adjust=0.08)
add_text(slide, 7.92, src_y + 0.08, 2.50, 0.24, "技能库（4类）", size=9.0, bold=True, color=PURPLE)
skill_pills = ["建模技能", "训练调试技能", "评估诊断技能", "经验检索技能"]
for idx, label in enumerate(skill_pills):
    add_pill(
        slide,
        7.92,
        src_y + 0.38 + idx * 0.28,
        2.38,
        0.24,
        label,
        PURPLE_FILL,
        PURPLE_LINE,
        PURPLE,
        size=8.1,
    )
add_arrow(slide, 7.62, src_y + 0.72, 0.16, 0.18, direction="right", fill="B6A2CF", line="B6A2CF")

# track B
add_box(slide, 0.45, 3.93, 10.25, 2.20, BLUE_FILL, BLUE_LINE, line_width=1.0, adjust=0.05)
add_tag(slide, 0.60, 4.01, 3.55, 0.27, "B 领域知识（What）｜猪业数据、专家与文献", WHITE, BLUE_LINE, BLUE, size=8.2)

src_y_b = 4.41
add_box(slide, 0.60, src_y_b, 2.65, src_h, WHITE, CARD_LINE, line_width=0.8, adjust=0.08)
add_text(slide, 0.72, src_y_b + 0.08, 2.40, 0.24, "领域源", size=9.0, bold=True, color=BLUE)
add_multiline(
    slide,
    0.72,
    src_y_b + 0.36,
    2.40,
    1.10,
    ["企业生产数据字典", "兽医 / 生产专家规则", "PRRS与繁殖障碍文献", "行业规范 / 前期业务规则"],
    size=8.2,
    color=INK,
    bullet=True,
    line_spacing=1.05,
)

add_box(slide, 3.45, src_y_b, 4.15, src_h, WHITE, CARD_LINE, line_width=0.8, adjust=0.08)
add_text(slide, 3.58, src_y_b + 0.08, 3.90, 0.24, "抽取与校验｜规则必须可回溯", size=9.0, bold=True, color=BLUE)
step_y_b = src_y_b + 0.40
step_texts_b = ["规则\n抽取", "文献\n核对", "专家\n确认", "知识卡\n固化"]
for idx, (sx, st) in enumerate(zip(step_x, step_texts_b)):
    add_step(slide, sx, step_y_b, step_w, step_h, st, BLUE_FILL, BLUE_LINE, BLUE)
    if idx < 3:
        add_arrow(slide, sx + step_w + 0.02, step_y_b + 0.21, 0.14, 0.16, fill="A9C2DE", line="A9C2DE")
add_text(
    slide,
    3.58,
    src_y_b + 1.10,
    3.92,
    0.38,
    "产出｜知识卡：规则内容、适用范围、来源、版本",
    size=8.4,
    color=INK,
)
add_arrow(slide, 3.26, src_y_b + 0.72, 0.16, 0.18, direction="right", fill="A9C2DE", line="A9C2DE")

add_box(slide, 7.80, src_y_b, 2.75, src_h, WHITE, CARD_LINE, line_width=0.8, adjust=0.08)
add_text(slide, 7.92, src_y_b + 0.08, 2.50, 0.24, "领域知识卡", size=9.0, bold=True, color=BLUE)
knowledge_pills = [
    "风险定义：7日滚动流产率",
    "风险阈值：0.25%",
    "特征语义 / 3个预测窗",
    "评价代价：Recall优先",
]
for idx, label in enumerate(knowledge_pills):
    add_pill(
        slide,
        7.92,
        src_y_b + 0.38 + idx * 0.28,
        2.38,
        0.24,
        label,
        BLUE_FILL,
        BLUE_LINE,
        BLUE,
        size=8.1,
    )
add_arrow(slide, 7.62, src_y_b + 0.72, 0.16, 0.18, direction="right", fill="A9C2DE", line="A9C2DE")

# convergence to agents
add_box(slide, 11.00, 1.56, 1.85, 3.55, BLUE, BLUE, line_width=1.0, adjust=0.10)
add_text(
    slide,
    11.00,
    1.70,
    1.85,
    0.24,
    "多智能体",
    size=11.5,
    bold=True,
    color=WHITE,
    align=PP_ALIGN.CENTER,
)
add_text(
    slide,
    11.04,
    2.04,
    1.77,
    0.70,
    "技能注入\n+\n领域知识注入",
    size=9.0,
    color=WHITE,
    align=PP_ALIGN.CENTER,
    line_spacing=1.15,
)
add_text(
    slide,
    11.04,
    2.88,
    1.77,
    0.30,
    "设计 → 实现",
    size=8.8,
    color=WHITE,
    align=PP_ALIGN.CENTER,
)
add_text(
    slide,
    11.04,
    3.18,
    1.77,
    0.30,
    "→ 评估 → 优化",
    size=8.8,
    color=WHITE,
    align=PP_ALIGN.CENTER,
)
add_text(
    slide,
    11.04,
    4.30,
    1.77,
    0.50,
    "上下文合并\n同一决策入口",
    size=8.0,
    color="DCE8F5",
    align=PP_ALIGN.CENTER,
    line_spacing=1.1,
)
add_arrow(slide, 10.57, 2.35, 0.40, 0.24, direction="right", fill="B6A2CF", line="B6A2CF")
add_arrow(slide, 10.57, 4.96, 0.40, 0.24, direction="right", fill="A9C2DE", line="A9C2DE")

# traceability band
add_box(slide, 0.45, 6.30, 12.42, 0.40, GREY_FILL, GREY_LINE, line_width=0.8, adjust=0.18)
add_text(
    slide,
    0.62,
    6.30,
    12.1,
    0.40,
    "可追溯字段：来源文件 / 日志ID · 抽取方式 · 校验人 / 校验日期 · 版本号 · 适用范围",
    size=8.3,
    bold=True,
    color=GREY,
    anchor=MSO_ANCHOR.MIDDLE,
)
add_text(
    slide,
    0.45,
    6.83,
    12.42,
    0.42,
    "注：本文“蒸馏”指面向智能体的知识工程过程（采集—抽取—校验—固化），不是教师—学生模型参数蒸馏；通用机器学习诊断规则单列为“通用建模经验”，不冒充猪业专家知识。",
    size=7.6,
    color=MUTED,
)

prs.save(PPTX_PATH)
print(f"saved: {PPTX_PATH}")
