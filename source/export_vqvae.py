"""Run python source/export_vqvae.py with Python 3.9+, XeLaTeX and Poppler.

Fonts for rebuilding: TeX Gyre Termes, STIX Two Math, Arial, Microsoft YaHei.
The exported SVGs have named components and outlined text.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile

SCRIPT = Path(__file__).resolve()
TEX = SCRIPT.with_name("vqvae.tex")
ROOT = SCRIPT.parent.parent
OUT = ROOT / "output" / "VQVAE"
TEMP = ROOT / "tmp" / "pdfs"
SVG = "{http://www.w3.org/2000/svg}"
HREF = "{http://www.w3.org/1999/xlink}href"


def metadata(zh, equations):
    if zh:
        title = "向量量化变分自编码器（VQ-VAE）" + (" · 附公式" if equations else "")
        description = ("从左向右，编码器将输入 x 映射为连续潜在表示 z_e。"
                       "向量量化模块从可学习码本 E 中选出与 z_e 距离最近的码字 e_{k*}，"
                       "将它作为量化表示 z_q 交给解码器，得到重构结果 x̂。"
                       "高亮码字与量化表示的色块一一对应。")
    else:
        title = "Vector-quantized variational autoencoder (VQ-VAE)" + (" with equations" if equations else "")
        description = ("Read from left to right. The encoder maps x to a continuous latent vector z_e. "
                       "Vector quantization selects the nearest codeword in the learnable codebook E. The highlighted "
                       "codeword and the quantized vector z_q have the same entries. The decoder "
                       "reconstructs x from z_q. ")
    description += "E = {e_1, e_2, …, e_K}. "
    if equations:
        description += "k* = arg min_{k∈{1,…,K}} ‖z_e − e_k‖₂². "
    return title, (description + "z_q = e_{k*}. Van den Oord et al. (2017), "
                   "Neural Discrete Representation Learning, §3.1. https://arxiv.org/abs/1711.00937")


def attributes(node):
    """Convert Cairo's percentage colors and inline styles to SVG attributes."""
    def rgb(match):
        return "#" + "".join(f"{round(float(v) * 255 / 100):02x}" for v in match.groups())

    attrs = dict(node.attrib)
    css = re.sub(r"rgb\(([\d.]+)%,([\d.]+)%,([\d.]+)%\)", rgb, attrs.pop("style", ""))
    for entry in css.split(";"):
        key, sep, value = entry.strip().partition(":")
        if sep and not (key.endswith("opacity") and value == "1"):
            attrs[key] = value
    return attrs


def write_svg(raw, target, groups, title, description):
    src = ET.parse(raw).getroot()
    dimensions = {key: src.attrib[key] for key in ("width", "height", "viewBox")}
    root = ET.Element("svg", {"xmlns": SVG[1:-1], "version": "1.1", **dimensions,
                              "role": "img", "aria-labelledby": "name summary"})
    ET.SubElement(root, "title", id="name").text = title
    ET.SubElement(root, "desc", id="summary").text = description
    glyphs = {"#" + s.attrib["id"]: s[0].get("d") for s in src.iter(SVG + "symbol")}
    # Each red separator belongs to the marked pass only. It becomes a group,
    # so the SVG does not depend on glyph counts or on local font availability.
    if not groups or len(set(groups)) != len(groups):
        raise ValueError("Missing or duplicate component names")
    names = iter(groups)
    group = None
    for item in src.find(SVG + "g"):
        props = attributes(item)
        if item.tag == SVG + "path" and props.get("fill") == "#ff0000":
            group = ET.SubElement(root, "g", id=next(names))
        elif group is None:
            raise ValueError("Missing SVG group marker")
        elif item.tag == SVG + "path":
            ET.SubElement(group, "path", props)
        elif item.tag == SVG + "g":
            for glyph in item:
                outline = glyphs[glyph.attrib[HREF]]
                if outline:
                    move = "translate({x} {y})".format(**glyph.attrib)
                    ET.SubElement(group, "path", d=outline, transform=move, fill=props["fill"])
        else:
            raise ValueError(f"Unexpected Cairo element {item.tag}")
    if next(names, None) or any(len(g) == 0 for g in root.findall("g")):
        raise ValueError("Incomplete SVG groups")
    ET.indent(root)
    ET.ElementTree(root).write(target, encoding="utf-8", xml_declaration=True)


def compile_tex(work, name, switches):
    flags = "".join(rf"\def\{switch}{{1}}" for switch in switches)
    run = subprocess.run(["xelatex", "-no-shell-escape", "-halt-on-error", "-interaction=nonstopmode",
                          "-output-directory=" + work.relative_to(ROOT).as_posix(), "-jobname=" + name,
                          flags + r"\input{source/vqvae.tex}"], cwd=ROOT, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT)
    log = run.stdout.decode("utf-8", "replace")
    if run.returncode or re.search(r"Missing character|Overfull \\[hv]box", log):
        raise RuntimeError(name + "\n" + log[-3000:])
    return re.findall(r"VQVAE-GROUP:([\w-]+)", log)


def build(work, lang, equations):
    name = "VQVAE-" + lang + ("-equation" if equations else "")
    switches = ["ChineseLabels"] if lang == "zh" else []
    if equations:
        switches.append("WithEquations")
    compile_tex(work, name, switches)
    groups = compile_tex(work, name + "-groups", switches + ["SvgPass"])
    subprocess.run(["pdftocairo", "-svg", name + "-groups.pdf", name + "-raw.svg"], cwd=work, check=True)
    write_svg(work / (name + "-raw.svg"), work / (name + ".svg"), groups,
              *metadata(lang == "zh", equations))
    files = [OUT / "pdf" / (name + ".pdf"), OUT / "svg" / (name + ".svg")]
    if lang == "zh" and equations:
        subprocess.run(["pdftoppm", "-png", "-singlefile", "-r", "216", name + ".pdf",
                        "VQVAE-preview"], cwd=work, check=True)
        files.append(OUT / "VQVAE-preview.png")
    return files


def main():
    TEMP.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=TEMP, prefix="vqvae-") as folder:
        work = Path(folder)
        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs = [pool.submit(build, work, lang, eq) for lang in ("zh", "en") for eq in (False, True)]
            files = [path for job in jobs for path in job.result()]
        archive = OUT.with_suffix(".zip")
        with ZipFile(work / archive.name, "w", compression=ZIP_DEFLATED) as bundle:
            for target in files:
                bundle.write(work / target.name, target.relative_to(ROOT).as_posix())
            for source in (TEX, SCRIPT):
                bundle.write(source, source.relative_to(ROOT).as_posix())
        for target in files + [archive]:
            target.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(work / target.name, target)
            print(target.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()
