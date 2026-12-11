"""Build both attention figures and their bilingual variants.

From the extracted project, run python source/export_attention.py (Python 3.9+).
The build needs XeLaTeX, pdftocairo, pdftoppm, TeX Gyre Termes, STIX Two Math,
Arial, SimSun and Microsoft YaHei. The SVGs contain paths and need no installed fonts.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET
from zipfile import ZipFile, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
# Keep each revision together, including when an earlier PDF is open in a reader.
OUT = ROOT / "output" / "Attention-v2"
TEMP = ROOT / "tmp" / "pdfs"
NS = "{http://www.w3.org/2000/svg}"
HREF = "{http://www.w3.org/1999/xlink}href"
D2L = "https://d2l.ai/chapter_attention/queries-keys-values.html"
TRANSFORMER = "https://arxiv.org/html/1706.03762v7#S3.SS2"
FIGURES = ("Attention", "MultiHeadAttention")


def metadata(multi, zh, equations):
    if multi:
        title = "多头注意力" if zh else "Multi-head attention"
        desc = ("每个头分别对三个输入做线性投影。将各头输出沿特征维拼接，再做输出投影。"
                "自注意力情况下，X_Q = X_K = X_V = X。"
                if zh else "Each head independently projects the three inputs. "
                "Concatenate the head outputs along the feature dimension and project the result. "
                "For self-attention, X_Q = X_K = X_V = X. ")
        desc += ("Q_i = X_Q W_Q^(i), K_i = X_K W_K^(i), V_i = X_V W_V^(i). "
                 "head_i = softmax(Q_i K_iᵀ / √d_k) V_i, i = 1, …, H. "
                 "C = Concat(head_1, …, head_H). O = C W_O. ")
    else:
        title = "缩放点积注意力" if zh else "Scaled dot-product attention"
        desc = ("一个查询与各键分别计算缩放点积分数。用 softmax 将分数转为权重，再对对应的值加权求和。"
                if zh else "Score each key against one query by scaled dot product. Apply softmax across keys, "
                "then take the weighted sum of the corresponding values. ")
        desc += "s_i = qᵀ k_i / √d_k, α_i = exp(s_i) / Σ_j exp(s_j), o = Σ_i α_i v_i. "
        desc += "Dive into Deep Learning, Queries, Keys, and Values. " + D2L + " "
    if equations:
        title += "（附公式）" if zh else " with equations"
    desc += ("实心点表示分支，断开处表示交叉。" if zh else
             "Dots mark branches. Gaps mark crossings. ")
    return title, desc + "Vaswani et al. (2017), §3.2. " + TRANSFORMER


def style_attrs(css):
    def to_hex(match):
        return "#" + "".join(f"{round(float(n) * 2.55):02x}" for n in match.groups())
    css = re.sub(r"rgb\(([\d.]+)%,([\d.]+)%,([\d.]+)%\)", to_hex, css)
    return {key: value for item in css.strip().split(";") if item
            for key, value in [item.split(":", 1)]
            if not (key.endswith("opacity") and value == "1")}


def export_svg(raw, destination, names, title, desc):
    """Expand glyphs and preserve the TikZ drawing order and component groups."""
    src = ET.parse(raw).getroot()
    glyphs = {s.get("id"): s[0].get("d") for s in src.iter(NS + "symbol")}
    root = ET.Element("svg", {"xmlns": NS[1:-1], "version": "1.1",
        "width": src.get("width"), "height": src.get("height"),
        "viewBox": src.get("viewBox"), "role": "img", "aria-labelledby": "name summary"})
    ET.SubElement(root, "title", id="name").text = title
    ET.SubElement(root, "desc", id="summary").text = desc
    assert names and names[0] == "cell-frame" and len(names) == len(set(names))
    group = None
    used = 0
    for item in src.find(NS + "g"):
        style = style_attrs(item.get("style", ""))
        if item.tag == NS + "path" and style.get("fill") == "#ff0000":
            # Temporary separators are only present in the SVG compilation pass.
            group = ET.SubElement(root, "g", id=names[used])
            used += 1
            continue
        assert group is not None
        if item.tag == NS + "path":
            attrs = {k: v for k, v in item.attrib.items() if k != "style"}
            ET.SubElement(group, "path", {**style, **attrs})
        elif item.tag == NS + "g":
            for ref in item:
                assert ref.tag == NS + "use"
                data = glyphs[ref.get(HREF).lstrip("#")]
                if data:
                    x, y = ref.get("x"), ref.get("y")
                    ET.SubElement(group, "path", d=data, fill=style["fill"],
                                  transform=f"translate({x} {y})")
        else:
            raise ValueError("Unexpected element from pdftocairo: " + item.tag)
    assert used == len(names) and all(len(g) for g in root.findall("g"))
    ET.indent(root)
    ET.ElementTree(root).write(destination, encoding="utf-8", xml_declaration=True)


def build(args):
    work, figure, lang, equations = args
    name = figure + "-" + lang + ("-equations" if equations else "")
    multi, zh = figure == "MultiHeadAttention", lang == "zh"
    flags = (r"\def\MultiHead{1}" if multi else "") + (
             r"\def\ChineseLabels{1}" if zh else "") + (
             r"\def\WithEquations{1}" if equations else "")
    names = []
    for tagged in (False, True):
        job = name + ("-layers" if tagged else "")
        directive = flags + (r"\def\SvgPass{1}" if tagged else "")
        run = subprocess.run(["xelatex", "-no-shell-escape", "-halt-on-error",
            "-interaction=nonstopmode", "-output-directory=" + work.relative_to(ROOT).as_posix(),
            "-jobname=" + job, directive + r"\input{source/attention.tex}"],
            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        log = run.stdout.decode("utf-8", "replace")
        if run.returncode or re.search(r"Missing character|Overfull \\[hv]box", log):
            raise RuntimeError(job + "\n" + log[-3000:])
        if tagged:
            names = re.findall(r"ATTENTION-GROUP:([\w-]+)", log)
    assert ("equations" in names) == equations
    subprocess.run(["pdftocairo", "-svg", name + "-layers.pdf", name + "-raw.svg"],
                   cwd=work, check=True)
    export_svg(work / (name + "-raw.svg"), work / (name + ".svg"), names,
               *metadata(multi, zh, equations))
    files = [Path("pdf", name + ".pdf"), Path("svg", name + ".svg")]
    if zh and not equations:
        stem = figure + "-preview"
        subprocess.run(["pdftoppm", "-r", "216", "-singlefile", "-png",
                        name + ".pdf", stem], cwd=work, check=True)
        files.append(Path(stem + ".png"))
    return files


def main():
    for folder in (TEMP, OUT / "pdf", OUT / "svg"):
        folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="attention-", dir=TEMP) as build_dir:
        work = Path(build_dir)
        tasks = [(work, figure, lang, eq) for figure in FIGURES
                 for lang in ("zh", "en") for eq in (False, True)]
        with ThreadPoolExecutor(max_workers=4) as pool:
            artifacts = [p for result in pool.map(build, tasks) for p in result]
        archive = OUT.with_suffix(".zip")
        with ZipFile(work / archive.name, "w", compression=ZIP_DEFLATED) as bundle:
            for target in artifacts:
                bundle.write(work / target.name, (OUT / target).relative_to(ROOT).as_posix())
            for source in (HERE / "attention.tex", Path(__file__).resolve()):
                bundle.write(source, "source/" + source.name)
        for target in artifacts:
            shutil.copyfile(work / target.name, OUT / target)
            print((OUT / target).relative_to(ROOT).as_posix())
        shutil.copyfile(work / archive.name, archive)
        print(archive.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()
