"""Build the review PDF and PowerPoint from the checked-in paper text."""
import re
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import BaseDocTemplate, Frame, PageTemplate, Paragraph, Spacer, Image, KeepTogether

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "paper/ParaLLM_paper.md"
PDF = ROOT / "paper/ParaLLM_paper.pdf"


def esc(text):
    from xml.sax.saxutils import escape
    text = escape(text)
    text = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"\*(.*?)\*", r"<i>\1</i>", text)
    return text


def footer(canvas, doc):
    canvas.setFont("Times-Roman", 8)
    canvas.drawCentredString(letter[0] / 2, 24, str(doc.page))


def build_pdf():
    width, height = letter
    margin, gap = 52, 18
    frame_width = (width - 2 * margin - gap) / 2
    frames = [Frame(margin, 58, frame_width, height - 116, leftPadding=0,
                    rightPadding=0, topPadding=0, bottomPadding=0),
              Frame(margin + frame_width + gap, 58, frame_width, height - 116,
                    leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)]
    doc = BaseDocTemplate(str(PDF), pagesize=letter, pageTemplates=[
        PageTemplate(id="paper", frames=frames, onPage=footer)])
    title = ParagraphStyle("title", fontName="Times-Bold", fontSize=15, leading=17,
                           alignment=TA_CENTER, spaceAfter=9)
    body = ParagraphStyle("body", fontName="Times-Roman", fontSize=10, leading=13,
                          alignment=TA_JUSTIFY, spaceAfter=8)
    heading = ParagraphStyle("heading", parent=body, fontName="Times-Bold", fontSize=10,
                             leading=12, spaceBefore=8, spaceAfter=4)
    small = ParagraphStyle("small", parent=body, fontSize=8, leading=9.5)
    story = []
    for block in re.split(r"\n\s*\n", SOURCE.read_text(encoding="utf-8")):
        block = block.strip().replace("\n", " ")
        if not block:
            continue
        if block.startswith("# "):
            story.append(Paragraph(esc(block[2:]), title))
        elif block.startswith("## "):
            if block.startswith("## VI."):
                for number, filename, caption in [
                    (1, "correctness.png", "First-attempt and post-repair correctness."),
                    (2, "runtime_by_method.png", "Recorded runtime by method and kernel."),
                    (3, "speedup_vs_threads.png", "Recorded speedup by thread count."),
                    (4, "selected_threads.png", "Selected thread counts by workload.")]:
                    path = ROOT / "figures" / filename
                    story.append(KeepTogether([Image(str(path), width=252, height=195),
                        Paragraph(f"Fig. {number}. {caption} Primary recorded host only.", small), Spacer(1, 8)]))
            story.append(Paragraph(esc(block[3:]), heading))
        else:
            style = small if block.startswith("[") or block.startswith("**Authors:") else body
            story.append(Paragraph(esc(block), style))
            story.append(Spacer(1, 2))
    doc.build(story)


SLIDES = [
    ("ParaLLM", "Feedback-driven automatic parallelization of C kernels with OpenMP\nMenna Sherief (231001984) | Mazen Ahmed Refaei (231001075)\nOhoud Khaled Abdelazeem (231001119) | Mohanad Elbehairy (231000095)\nZakaria Ahmed Zakaria Hamed (231001137)"),
    ("Problem and goal", "Parallel loops need correct dependence and data-sharing decisions.\nGoal: propose OpenMP automatically, reject wrong code, and measure only valid implementations."),
    ("Six kernels", "Vector addition: independent iterations\nMatrix multiplication: output-row parallelism\nArray sum: reduction\nMoving average: stencil\nPrefix sum: loop-carried dependence\nHistogram: conflicting updates"),
    ("Five comparison methods", "V1 sequential reference\nV2 GCC automatic parallelization\nV3 manual OpenMP\nV4 LLM first attempt\nV5 bounded repair + validated thread selection"),
    ("Pipeline", "Sequential C → Qwen2.5-Coder 3B → GCC compile → output validation\nFailure → diagnostic feedback, at most three attempts\nNo valid candidate → explicit sequential fallback\nValid candidate → tune threads and confirm with fresh runs"),
    ("Correctness results", "18 generation trials: three per kernel\n12/18 validated on first attempt (66.7%)\n13/18 validated after repair (72.2%)\nOne repair succeeded; five fell back\nPrefix sum: 0/3 validated"),
    ("Primary experiment: Ohoud's laptop", "Intel i3-1005G1, two physical cores, four logical CPUs\nWSL2, GCC 15.2.0, seed 42, five repetitions\nSix kernels × three sizes × methods V1–V5\nGCC did not parallelize the tested kernels\nSmall workloads and thread contention produce noisy timing"),
    ("Separate medium-size rerun", "Intel i7-13650HX, 20 logical CPUs, WSL2, GCC 15.2.0\nSix kernels, medium size only, threads 1/2/4/8\n123 project tests passed; three skipped\nGprof reports and GCC loop diagnostics saved on this host\nNever combine timings across the two computers"),
    ("Interpretation and limits", "LLM output needs compile and correctness gates.\nFixed-4 versus selected: median ratio 1.06 across 39 primary-host pairs; 25 faster, 14 slower.\nThis cross-phase comparison is descriptive, not a causal speedup estimate.\nOne timing seed, six kernels, WSL2 variability, and limited primary CPU capacity constrain generalization."),
    ("Conclusion and discussion", "ParaLLM integrates generation, validation, bounded repair, and thread selection.\nCandidate correctness improved from 12/18 to 13/18.\nThe strongest claim is a working, auditable pipeline with honest failures.\nQuestions: why did prefix sum fail, why did GCC abstain, and how does hardware affect timing?"),
]


def build_slides():
    from pptx import Presentation
    from pptx.util import Inches, Pt
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    for index, (name, content) in enumerate(SLIDES, 1):
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        bg = slide.background.fill
        bg.solid(); bg.fore_color.rgb = __import__("pptx").dml.color.RGBColor(12, 25, 47)
        box = slide.shapes.add_textbox(Inches(.7), Inches(.5), Inches(12), Inches(.8))
        p = box.text_frame.paragraphs[0]; p.text = name; p.font.size = Pt(30); p.font.bold = True
        p.font.color.rgb = __import__("pptx").dml.color.RGBColor(255, 255, 255)
        body = slide.shapes.add_textbox(Inches(.9), Inches(1.7), Inches(11.8), Inches(5.2)).text_frame
        body.word_wrap = True
        for line in content.split("\n"):
            p = body.paragraphs[0] if not body.paragraphs[0].text else body.add_paragraph()
            p.text = line; p.font.size = Pt(22); p.space_after = Pt(15)
            p.font.color.rgb = __import__("pptx").dml.color.RGBColor(230, 238, 250)
        slide.notes_slide.notes_text_frame.text = f"Slide {index}: {name}. Discuss the claim using the paper's matching section."
    out = ROOT / "presentation/ParaLLM_presentation.pptx"
    out.parent.mkdir(exist_ok=True)
    prs.save(out)


if __name__ == "__main__":
    build_slides()
    print(ROOT / "presentation/ParaLLM_presentation.pptx")
