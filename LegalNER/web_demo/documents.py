"""Đọc văn bản từ tệp .txt, .docx và .pdf."""
import io
import re
import zipfile
from xml.etree import ElementTree

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
MAX_XML = 50_000_000


class CannotRead(Exception):
    """Lỗi có lời giải thích để hiện cho người dùng."""


def read(name, data):
    ext = name.lower().rsplit(".", 1)[-1]
    if ext in ("txt", "md"):
        text = _txt(data)
    elif ext == "docx":
        text = _docx(data)
    elif ext == "pdf":
        text = _pdf(data)
    elif ext == "doc":
        raise CannotRead("Tệp .doc là định dạng cũ. Mở bằng Word, lưu thành .docx rồi chọn lại.")
    else:
        raise CannotRead("Chỉ mở được tệp .txt, .docx và .pdf.")
    text = re.sub(r"[ \t\u00a0]+", " ", text.replace("\r\n", "\n").replace("\r", "\n"))
    text = re.sub(r"\n\s*\n+", "\n\n", text).strip()
    if not text:
        raise CannotRead("Không tìm thấy chữ trong tệp này.")
    return text


def _txt(data):
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16", "replace")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1258", "replace")


def _docx(data):
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            if z.getinfo("word/document.xml").file_size > MAX_XML:
                raise CannotRead("Tệp quá lớn. Hãy tách thành tệp nhỏ hơn.")
            root = ElementTree.fromstring(z.read("word/document.xml"))
    except (zipfile.BadZipFile, KeyError, ElementTree.ParseError):
        raise CannotRead("Tệp .docx bị hỏng hoặc có mật khẩu.")
    lines = []
    for p in root.iter(W + "p"):
        line = "".join(
            n.text or "" if n.tag == W + "t" else " " if n.tag in (W + "tab", W + "br") else "" for n in p.iter()
        )
        lines.append(line)
    return "\n".join(lines)


def _pdf(data):
    from pypdf import PdfReader

    try:
        pages = [page.extract_text() or "" for page in PdfReader(io.BytesIO(data)).pages]
    except Exception:
        raise CannotRead("Không đọc được tệp PDF. Tệp có thể bị hỏng hoặc có mật khẩu.")
    text = "\n".join(pages)
    if not text.strip():
        raise CannotRead("PDF này là ảnh quét nên không có chữ để dịch.")
    return _join_lines(text)


def _join_lines(text):
    """PDF ngắt dòng theo trang giấy; ghép lại thành đoạn."""
    new = re.compile(r"\s*(?:Điều|Chương|Mục|Article|Chapter|Section|Căn cứ|Pursuant)\b|\s*(?:\d+[.)]|[a-zđ]\)|[-•+])\s")
    out = []
    for line in (x.strip() for x in text.splitlines()):
        if not line:
            out.append("")
        elif out and out[-1] and not re.search(r"[.;:!?]$", out[-1]) and not new.match(line) and len(out[-1]) > 40:
            out[-1] += ("" if re.search(r"\w[-/]$", out[-1]) else " ") + line  # số hiệu bị ngắt ở gạch nối
        else:
            out.append(line)
    return "\n".join(out)
