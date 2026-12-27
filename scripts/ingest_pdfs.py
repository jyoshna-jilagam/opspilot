"""PDF -> page-aware chunks (documents/knowledge/chunks.json). Run: python -m scripts.ingest_pdfs
Needs pdfplumber; the scanned Rules also need pytesseract, the Tesseract binary and poppler's pdftoppm."""
import json, re, subprocess, tempfile
from pathlib import Path
import pdfplumber

ROOT = Path(__file__).resolve().parent.parent
DOCS = {
    "cp_act_2019.pdf": dict(title="Consumer Protection Act, 2019 (as enacted)", jurisdiction="India", kind="law", offset=0),
    "ecom_rules_2020.pdf": dict(title="Consumer Protection (E-Commerce) Rules, 2020 (with 17-5-2021 amendment to rule 4(1))", jurisdiction="India", kind="law", offset=78, ocr=True),
    "nist_si_rmf_ipd.pdf": dict(title="NIST SP 2400-101 SI RMF 2.0, Initial Public Draft (Dec 2026)", jurisdiction="United States, voluntary", kind="ai_governance", offset=0),
}
LIMIT_NOTE = ("Outdated money limits: the Jurisdiction Rules of 30-12-2021 (not among the uploaded files) revised them to "
              "District up to Rs 50 lakh, State above 50 lakh to 2 crore, National above 2 crore.")

def text_of(path, page_no, page, ocr):
    if ocr:
        with tempfile.TemporaryDirectory() as d:
            subprocess.run(["pdftoppm", "-r", "200", "-png", "-f", str(page_no), "-l", str(page_no), str(path), f"{d}/p"], check=True)
            import pytesseract
            t = pytesseract.image_to_string(str(next(Path(d).glob("p*.png"))))
        # drop footnotes: they quote superseded wording of rule 4(1) and gazette references
        return re.split(r"\n\s*(?:2\.\s*Subs\. by|1\.\s*Ministry of Consumer)", t)[0]
    if "cp_act" in path.name:  # margin notes are set in 8pt, body text in 10pt
        page = page.filter(lambda o: o.get("object_type") != "char" or o["size"] >= 9.4)
    return page.extract_text() or ""

def split(text, max_words=170):
    """Split before numbered sections/rules/headings, then pack up to max_words."""
    parts = re.split(r"\n(?=\s*(?:\d{1,3}\.\s|\(\d{1,2}\)\s|(?:GOVERN|MAP|MEASURE|MANAGE) \d|\d\.\d{1,2}\s))", text)
    out, cur = [], []
    for p in parts:
        w = p.split()
        if cur and len(cur) + len(w) > max_words:
            out.append(" ".join(cur)); cur = cur[-25:]
        cur += w
        while len(cur) > max_words * 1.5:
            out.append(" ".join(cur[:max_words])); cur = cur[max_words - 25:]
    if cur: out.append(" ".join(cur))
    return [c for c in out if len(c.split()) >= 25]

def main():
    chunks = []
    for name, m in DOCS.items():
        path = ROOT / "documents" / "pdfs" / name
        # pdfplumber reports 0 pages for the scanned Rules file, so OCR documents are counted with pdfinfo
        with pdfplumber.open(path) as pdf:
            pages = pdf.pages
            if m.get("ocr"):
                info = subprocess.run(["pdfinfo", str(path)], capture_output=True, text=True, check=True).stdout
                pages = [None] * int(re.search(r"Pages:\s+(\d+)", info).group(1))
            assert pages, f"no pages read from {name}"
            for n, page in enumerate(pages, 1):
                if name.startswith("nist") and n <= 6: continue   # cover and contents
                if name.startswith("ecom") and n == 1: continue
                text = text_of(path, n, page, m.get("ocr"))
                text = re.sub(r"SI RMF 2\.0 Initial Public Draft for Public Comment, December 9, 2026|^Page \d+$|.*GAZETTE OF INDIA EXTRAORDINARY.*", "", text, flags=re.M)
                for i, body in enumerate(split(text), 1):
                    c = dict(source=name, title=m["title"], jurisdiction=m["jurisdiction"], kind=m["kind"],
                             page=n, printed_page=n + m["offset"], chunk_id=f"p{n}-{i}", text=body)
                    if name.startswith("cp_act") and re.search(r"(one|ten) crore", body): c["note"] = LIMIT_NOTE
                    chunks.append(c)
    out = ROOT / "documents" / "knowledge" / "chunks.json"
    out.write_text(json.dumps(chunks, indent=1, ensure_ascii=False), encoding="utf-8")
    print(len(chunks), "chunks;", {n: sum(c["source"] == n for c in chunks) for n in DOCS})

if __name__ == "__main__": main()
