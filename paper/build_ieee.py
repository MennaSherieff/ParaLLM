"""Convert the reviewed Markdown manuscript to IEEEtran conference LaTeX."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
lines = (ROOT / "paper/ParaLLM_paper.md").read_text(encoding="utf-8").splitlines()
title = lines[0][2:]
authors = lines[2].removeprefix("**Authors:** ")
author_list = authors.replace(", and ", ", ").split(", ")


def latex(text):
    text = text.replace("`", "")
    for old, new in (("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")):
        text = text.replace(old, new)
    text = re.sub(r"\*\*(.*?)\*\*", r"\\textbf{\1}", text)
    text = re.sub(r"\*(.*?)\*", r"\\emph{\1}", text)
    return text


body = []
in_refs = False
in_abstract = False
for line in lines[3:]:
    if line.startswith("## "):
        heading = line[3:]
        if heading == "Abstract":
            body.append(r"\begin{abstract}")
            in_abstract = True
        elif heading == "References":
            body.append(r"\begin{thebibliography}{00}")
            in_refs = True
        else:
            heading = re.sub(r"^[IVX]+\.\s*", "", heading)
            body.append(r"\section{" + latex(heading) + "}")
    elif line.startswith("**Index Terms:**"):
        body.append(r"\begin{IEEEkeywords}" + latex(line.removeprefix("**Index Terms:** ")) + r"\end{IEEEkeywords}")
    elif line:
        if in_abstract:
            body.append(latex(line))
            body.append(r"\end{abstract}")
            in_abstract = False
        elif in_refs:
            number, entry = re.match(r"\[(\d+)\]\s*(.*)", line).groups()
            body.append(r"\bibitem{ref" + number + "} " + latex(entry))
        else:
            body.append(latex(line) + "\n")

body.append(r"\end{thebibliography}")
figures = [
    ("correctness.png", "First-attempt and post-repair correctness on the primary recorded host."),
    ("runtime_by_method.png", "Runtime by method on the primary recorded host."),
    ("speedup_vs_threads.png", "Speedup by thread count on the primary recorded host."),
    ("selected_threads.png", "Selected thread counts by workload on the primary recorded host."),
]
figure_tex = "\n".join(r"\begin{figure}[t]\centering\includegraphics[width=\columnwidth]{../figures/" + name +
                       r"}\caption{" + caption + r"}\end{figure}" for name, caption in figures)
body.insert(next(i for i, item in enumerate(body) if item.startswith(r"\section{Conclusion")), figure_tex)
content = r"""\documentclass[conference]{IEEEtran}
\usepackage{graphicx}
\usepackage{url}
\title{""" + latex(title) + r"""}
\author{\IEEEauthorblockN{""" + latex(", ".join(author_list[:3])) + r"""}\\
\IEEEauthorblockN{""" + latex(", ".join(author_list[3:])) + r"""}\\
\IEEEauthorblockA{Nile University, Egypt}}
\begin{document}
\maketitle
""" + "\n".join(body) + "\n" + r"\end{document}" + "\n"
(ROOT / "paper/ParaLLM_ieee.tex").write_text(content, encoding="utf-8")
