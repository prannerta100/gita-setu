"""Convert vivaranam_sa.md to a styled PDF report using WeasyPrint."""

import base64
import re
import urllib.request
from pathlib import Path

import markdown
from weasyprint import HTML

DOCS_DIR = Path(__file__).parent
MD_FILE = DOCS_DIR / "vivaranam_sa.md"
PDF_FILE = DOCS_DIR / "vivaranam_sa.pdf"

CSS = """
@page {
    size: A4;
    margin: 2.5cm 2cm;
    @bottom-center {
        content: counter(page);
        font-size: 10pt;
        color: #666;
    }
}
body {
    font-family: "Noto Sans Devanagari", "Devanagari MT", "Kohinoor Devanagari",
                 "ITF Devanagari", "Arial Unicode MS", sans-serif;
    font-size: 11pt;
    line-height: 1.7;
    color: #1a1a1a;
}
h1 {
    font-size: 20pt;
    color: #2c3e50;
    border-bottom: 2px solid #c0392b;
    padding-bottom: 8pt;
    margin-top: 0;
}
h2 {
    font-size: 15pt;
    color: #8b4513;
    margin-top: 24pt;
    border-bottom: 1px solid #ddd;
    padding-bottom: 4pt;
}
h3 {
    font-size: 12pt;
    color: #2c3e50;
}
p {
    text-align: justify;
    margin-bottom: 10pt;
}
code {
    font-family: "Menlo", "Courier New", monospace;
    font-size: 9pt;
    background: #f4f4f4;
    padding: 1pt 3pt;
    border-radius: 2pt;
}
pre {
    background: #f8f8f8;
    border: 1px solid #ddd;
    border-radius: 4pt;
    padding: 12pt;
    font-size: 8.5pt;
    line-height: 1.4;
    overflow-wrap: break-word;
    white-space: pre-wrap;
}
strong {
    color: #2c3e50;
}
.mermaid-diagram {
    text-align: center;
    margin: 16pt 0;
}
.mermaid-diagram img {
    max-width: 100%;
    height: auto;
}
.appendix-title {
    page-break-before: always;
}
.screenshot {
    text-align: center;
    margin: 16pt 0;
}
.screenshot img {
    max-width: 100%;
    height: auto;
    border: 1px solid #ccc;
    border-radius: 4pt;
}
.screenshot .caption {
    font-size: 9pt;
    color: #666;
    margin-top: 6pt;
}
"""


DEVANAGARI_RANGE = re.compile(r"[ऀ-ॿ]")

SYSTEM_ARCH_EN = """flowchart LR
    A[Browser] -->|query| B[Flask Server<br>app.py]
    B -->|text| C[Embedding API<br>text-embedding-3-large]
    C -->|3072-dim vector| B
    B -->|dot product| D[(embeddings.pkl<br>701 x 3072)]
    B -->|top 5 indices| E[(verses.json)]
    B -->|context + prompt| F[Gemini 2.5 Flash]
    F -->|JSON response| B
    B -->|answer| A
"""

RAG_FLOW_EN = """flowchart TD
    Q["User Query"] --> E1["1. Embed query<br>to 3072-dim vector"]
    E1 --> S["2. Cosine similarity<br>cos theta = query . verse_i<br>701 scores"]
    S --> T["3. Top-5 selection<br>argsort descending"]
    T --> C["4. Context building<br>5 x verse + 22 commentaries"]
    C --> G["5. Gemini synthesis<br>system prompt + context to JSON"]
    G --> R["Answer<br>english, hindi, citations"]
"""


def render_mermaid_to_img(code: str) -> str:
    """Render mermaid code to an image via mermaid.ink and return a data-URI img tag."""
    if DEVANAGARI_RANGE.search(code):
        if "flowchart LR" in code:
            code = SYSTEM_ARCH_EN
        else:
            code = RAG_FLOW_EN
    encoded = base64.urlsafe_b64encode(code.encode()).decode()
    url = f"https://mermaid.ink/img/{encoded}?type=png&bgColor=white"
    req = urllib.request.Request(url, headers={"User-Agent": "gita-setu-pdf-builder"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        img_data = resp.read()
    mime = "image/png" if img_data[:4] == b"\x89PNG" else "image/jpeg"
    b64_img = base64.b64encode(img_data).decode()
    return f'<div class="mermaid-diagram"><img src="data:{mime};base64,{b64_img}"></div>'


def convert_mermaid_blocks(md_text: str) -> str:
    """Replace mermaid code blocks with rendered diagram images."""

    def replace_mermaid(match):
        code = match.group(1).strip()
        try:
            return render_mermaid_to_img(code)
        except Exception as e:
            print(f"Warning: mermaid render failed ({e}), using code fallback")
            return f'<pre><code>{code}</code></pre>'

    return re.sub(r"```mermaid\s*\n(.*?)```", replace_mermaid, md_text, flags=re.DOTALL)


SCREENSHOTS = [
    ("screenshot1.png", "प्राप्तश्लोकाः — Retrieved verses with similarity scores"),
    ("screenshot2.png", "द्विभाषोत्तरम् — Bilingual answer (English & Hindi)"),
    ("screenshot3.png", "उद्धरणानि — Citations from commentators"),
]


def build_appendix_html() -> str:
    """Build appendix HTML with screenshot images embedded as data URIs."""
    parts = ['<h2 class="appendix-title">परिशिष्टम् — Screenshots</h2>']
    for filename, caption in SCREENSHOTS:
        img_path = DOCS_DIR / filename
        if not img_path.exists():
            print(f"Warning: {filename} not found, skipping")
            continue
        img_data = img_path.read_bytes()
        b64 = base64.b64encode(img_data).decode()
        parts.append(
            f'<div class="screenshot">'
            f'<img src="data:image/png;base64,{b64}">'
            f'<p class="caption">{caption}</p>'
            f'</div>'
        )
    return "\n".join(parts)


def build_pdf():
    md_text = MD_FILE.read_text(encoding="utf-8")

    md_text = convert_mermaid_blocks(md_text)

    html_body = markdown.markdown(md_text, extensions=["fenced_code", "tables"])

    appendix_html = build_appendix_html()

    full_html = f"""<!DOCTYPE html>
<html lang="sa">
<head>
<meta charset="utf-8">
<style>{CSS}</style>
</head>
<body>
{html_body}
{appendix_html}
</body>
</html>"""

    HTML(string=full_html).write_pdf(str(PDF_FILE))
    print(f"PDF generated: {PDF_FILE}")
    print(f"Size: {PDF_FILE.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    build_pdf()
