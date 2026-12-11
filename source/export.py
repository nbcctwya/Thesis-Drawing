"""Build both language editions with XeLaTeX and Poppler. Python 3.9+."""
from pathlib import Path
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from zipfile import ZipFile, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORK = ROOT / "tmp" / "pdfs"
OUT = ROOT / "output"
TEX = HERE / "gru.tex"
URL = "https://en-v2.d2l.ai/chapter_recurrent-modern/gru.html"
NS = "{http://www.w3.org/2000/svg}"
HREF = "{http://www.w3.org/1999/xlink}href"


def make_colour(match):
    return "#" + "".join(f"{round(float(v)*2.55):02x}" for v in match.groups())


def unpack(style):
    style = re.sub(r"rgb\(([\d.]+)%,([\d.]+)%,([\d.]+)%\)", make_colour, style)
    return {k: v for p in style.strip(";").split(";") if p
            for k, v in [p.split(":", 1)] if not k.endswith("opacity")}


def editable_groups(svg_file, dest, zh, equations):
    """Group related objects and expand glyphs for offline SVG import in Office."""
    doc = ET.parse(svg_file).getroot()
    paths = {s.get("id"): s[0].get("d") for s in doc.iter(NS+"symbol")}
    drawing = doc.find(NS+"g")
    assert drawing is not None and all(x.tag in (NS+"path", NS+"g") for x in drawing)
    root = ET.Element("svg", {"xmlns": NS[1:-1], "version": "1.1",
        "width": doc.get("width"), "height": doc.get("height"),
        "viewBox": doc.get("viewBox"), "role": "img", "aria-labelledby": "name summary"})
    ET.SubElement(root, "title", id="name").text = (
        "门控循环单元（GRU）" if zh else "Gated recurrent unit (GRU)")
    ET.SubElement(root, "desc", id="summary").text = (
        ("实心点表示分支，断开处表示交叉。更新门控制上一时刻隐状态的保留比例。"
         if zh else "Dots mark branches. Gaps mark crossings. The update gate weights the previous hidden state. ")
        + "R_t = σ(X_t W_xr + H_{t−1} W_hr + b_r). "
          "Z_t = σ(X_t W_xz + H_{t−1} W_hz + b_z). "
          "H̃_t = tanh(X_t W_xh + (R_t ⊙ H_{t−1}) W_hh + b_h). "
          "H_t = Z_t ⊙ H_{t−1} + (1 − Z_t) ⊙ H̃_t. "
          "Dive into Deep Learning, §10.2. " + URL)

    groups = {}
    def target(name):
        if name not in groups:
            groups[name] = ET.SubElement(root, "g", id=name)
        return groups[name]

    # The first 62 elements follow the drawing order in gru.tex. Poppler
    # splits subsequent captions into variable numbers of font runs.
    parts = [(1,"cell-frame"), (3,"state-input"), (5,"retained-state"),
             (7,"state-output"), (9,"state-to-reset-product"), (15,"state-to-gates"),
             (22,"input-to-gates-and-candidate"), (24,"reset-gate-output"),
             (26,"reset-state-to-candidate"), (28,"update-gate-output"),
             (30,"update-to-complement"), (32,"complement-to-product"),
             (34,"candidate-to-product"), (36,"candidate-term-to-sum"),
             (37,"candidate-leader"), (43,"branch-points"), (46,"reset-product"),
             (49,"retention-product"), (52,"candidate-product"), (54,"complement"),
             (56,"sum"), (58,"reset-sigmoid"), (60,"update-sigmoid"),
             (62,"candidate-tanh")]
    assert drawing[61].tag == NS+"g" and drawing[60].tag == NS+"path"
    for i, element in enumerate(drawing):
        if i < 62:
            name = next(name for end, name in parts if i < end)
        elif element.tag == NS+"path":
            name = "equation-rule"
        else:
            x,y = map(float, (element[0].get("x"), element[0].get("y")))
            if y > 250:
                row = min(range(4), key=lambda k: abs(y-(273+20*k)))
                name = "equation-" + ("reset","update","candidate","state")[row]
            elif y > 210:
                name = "input-label"
            elif y < 60:
                name = "previous-state-label" if x < 225 else "current-state-label"
            elif x > 340:
                name = "candidate-label"
            elif 76 < y < 86:
                name = "complement"
            else:
                name = "reset-label" if x < 238 else "update-label"
        group = target(name)
        style = unpack(element.get("style",""))
        if element.tag == NS+"path":
            attrs = {k:v for k,v in element.attrib.items() if k!="style"}
            ET.SubElement(group, "path", **style, **attrs)
        else:
            for glyph in element:
                x,y = glyph.get("x"), glyph.get("y")
                data = paths[glyph.get(HREF).lstrip("#")]
                if data:
                    ET.SubElement(group, "path", d=data, fill=style["fill"],
                                  transform=f"translate({x} {y})")
    assert ("equation-state" in groups) == equations
    assert {"reset-label", "update-label", "candidate-label", "input-label"} <= groups.keys()
    ET.indent(root)
    ET.ElementTree(root).write(dest, encoding="utf-8", xml_declaration=True)


def build(name, zh, equations):
    flags = (r"\def\ChineseLabels{1}" if zh else "") + (
        r"\def\WithEquations{1}" if equations else "")
    proc = subprocess.run(["xelatex", "-no-shell-escape", "-halt-on-error",
        "-interaction=nonstopmode", "-output-directory=tmp/pdfs", "-jobname="+name,
        flags + r"\input{source/gru.tex}"], cwd=ROOT, stdout=subprocess.PIPE)
    if proc.returncode:
        raise RuntimeError(proc.stdout.decode("utf8","replace")[-2000:])
    pdf = WORK / (name+".pdf")
    svg = WORK / (name+".svg")
    subprocess.run(["pdftocairo", "-svg", pdf.name, svg.name], cwd=WORK, check=True)
    editable_groups(svg, OUT / "svg" / svg.name, zh, equations)
    shutil.copyfile(pdf, OUT / "pdf" / pdf.name)
    print(name)


if __name__ == "__main__":
    for folder in (WORK, OUT/"pdf", OUT/"svg"):
        folder.mkdir(parents=True, exist_ok=True)
    with ZipFile(OUT/"GRU.zip", "w", compression=ZIP_DEFLATED) as bundle:
        for zh in (True, False):
            for eq in (False, True):
                name = ("GRU-zh" if zh else "GRU-en") + ("-equations" if eq else "")
                build(name, zh, eq)
                for fmt in ("svg", "pdf"):
                    path = Path(fmt) / (name + "." + fmt)
                    bundle.write(OUT/path, str(Path("output")/path))
        bundle.write(TEX, "source/gru.tex")
        bundle.write(__file__, "source/export.py")
