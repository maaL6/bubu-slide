"""Nhận diện thực thể, dịch và dịch lại có chọn lọc cho web demo LegalNER-Zero."""
import re
import unicodedata
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
MT_MODEL = "tencent/Hy-MT2-1.8B"
BASE_NER = "urchade/gliner_multi-v2.1"
OWN_NER = HERE / "models" / "legalgliner"  # chép checkpoint LegalGLiNER vào đây
GLOSSARY = HERE / "glossary.tsv"

# Hai mô tả nhãn đưa vào GLiNER và ngưỡng hiển thị.
LABELS = {"cơ quan nhà nước": "org", "văn bản quy phạm pháp luật": "doc"}
BASE_THRESHOLD = {"org": 0.50, "doc": 0.45}
OWN_THRESHOLD = {"org": 0.60, "doc": 0.45}  # ngưỡng trong báo cáo
CANDIDATE = 0.30  # dưới ngưỡng hiển thị nhưng đủ để tra từ điển

DOC_NUMBER = re.compile(r"\b\d{1,4}(?:/\d{4})?/[A-ZĐ]{1,6}\d{0,2}(?:-[A-ZĐ]{1,10}\d{0,2})*(?![\w/])")
VI_CHAR = re.compile(r"[ăâđêôơưàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ]", re.I)


def is_vietnamese(text):
    letters = sum(c.isalpha() for c in text)
    return letters > 0 and len(VI_CHAR.findall(unicodedata.normalize("NFC", text))) / letters > 0.05


# ---------- Từ điển ----------
def _pattern(term):
    """Khớp một thuật ngữ, bỏ qua hoa thường, kiểu gạch nối, dấu nháy và cách bỏ dấu uỷ/ủy."""
    out = []
    for word in term.split():
        w = re.escape(word)
        w = w.replace("'", "['’]").replace(r"\-", "[-–]")
        w = re.sub("[Ủủ]y|[Uu][Ỷỷ]", "(?:ủy|uỷ)", w)
        w = re.sub("[Hh]óa|[Hh]oá", "(?:hóa|hoá)", w)
        out.append("[-–]" if word in "-–" else w)
    return re.compile(r"(?<!\w)" + r"\s*,?\s+".join(out).replace(r"\s*,?\s+[-–]\s*,?\s+", r"\s*[-–]\s*") + r"s?(?!\w)", re.I)


class Glossary:
    """Mỗi dòng: tiếng Việt <tab> tiếng Anh; các cách viết được chấp nhận ngăn bằng |, cách đầu là cách ưu tiên."""

    def __init__(self, path=GLOSSARY):
        self.pairs = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.startswith("#"):
                vi, en = line.split("\t")[:2]
                self.pairs.append(([x.strip() for x in vi.split("|")], [x.strip() for x in en.split("|")]))
        self.rx = {
            side: [[_pattern(v) for v in pair[k]] for pair in self.pairs] for k, side in enumerate(("vi", "en"))
        }

    def find(self, text, side):
        """Các thuật ngữ trong văn bản, ưu tiên cụm dài: [(đầu, cuối, chỉ số cặp)]."""
        hits = [(m.start(), m.end(), i) for i, rxs in enumerate(self.rx[side]) for rx in rxs for m in rx.finditer(text)]
        taken = []
        for h in sorted(hits, key=lambda h: (h[0] - h[1], h[0])):
            if all(h[1] <= t[0] or h[0] >= t[1] for t in taken):
                taken.append(h)
        return sorted(taken)

    def name(self, i, side):
        return self.pairs[i][0 if side == "vi" else 1][0]


# ---------- Chia văn bản ----------
def chunks(text, limit=600):
    """Chia đoạn dài theo câu; trả về [(vị trí, câu)] để ghép lại đúng vị trí."""
    if len(text) <= limit:
        return [(0, text)]
    cuts = [m.end() for m in re.finditer(r"(?<!\bNo)(?<!\bArt)(?<!\bTP)[.;!?]\s+", text)] + [len(text)]
    out, start, last = [], 0, 0
    for cut in cuts:
        if cut - start > limit and last > start:
            out.append((start, text[start:last]))
            start = last
        last = cut
    out.append((start, text[start:]))
    return out


# ---------- Hậu kiểm bản dịch lại ----------
def _numbers(text):
    return Counter(re.findall(r"\d+", text))


def _codes(text):
    return Counter(c.replace("Đ", "D") for c in DOC_NUMBER.findall(text))


def accept(first, new, finished, before, after, target):
    """Chỉ thay bản dịch đầu khi bản mới sửa được tên và không làm hỏng phần còn lại."""
    return (
        finished
        and bool(new.strip())
        and len(after) > len(before)
        and before <= after
        and _codes(new) == _codes(first)
        and _numbers(new) == _numbers(first)
        and 0.7 <= len(new) / max(1, len(first)) <= 1.4
        and (target != "en" or len(VI_CHAR.findall(new)) <= len(VI_CHAR.findall(first)))
    )


# ---------- Chuẩn hóa biên ----------
LEAD = re.compile(r"^(?:the|các|những)\s+|^cơ quan\s+(?=(?:sở|bộ|cục|ủy|uỷ|ubnd)\b)", re.I)
CLAUSE = re.compile(r"^(?:(?:điều|khoản|điểm|article|clause|point)\s+[\da-zđ]+(?:\s+of(?:\s+the)?)?[\s,]*)+", re.I)
MARKER = re.compile(r"(?:\d+(?:\.\d+)*[.)]|[a-zđ][.)]|[-•+])\s+")  # số khoản, chữ điểm, gạch đầu dòng: giữ nguyên, không dịch
GENERIC = re.compile(
    r"^(?:(?:cơ quan|đơn vị|tổ chức)(?: nhà nước)?(?: có)?(?: thẩm quyền)?|(?:competent |state |relevant )*(?:agency|agencies|authority|authorities|bodies)"
    r"|(?:luật|nghị định|thông tư|văn bản|quyết định|báo cáo|hồ sơ)(?: này)?|(?:this |the )?(?:law|decree|circular|decision|report|document|dossier)s?)$", re.I)


def trim(text, start, end, kind):
    for rx in ((LEAD, CLAUSE, LEAD) if kind == "doc" else (LEAD,)):
        m = rx.match(text[start:end])
        if m:
            start += m.end()
    while end > start and text[end - 1] in " ,.;:":
        end -= 1
    return None if end - start < 2 or GENERIC.match(text[start:end]) else (start, end)


class Engine:
    def __init__(self):
        import torch
        from gliner import GLiNER
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.own_ner = (OWN_NER / "gliner_config.json").exists()
        self.threshold = OWN_THRESHOLD if self.own_ner else BASE_THRESHOLD
        self.ner = GLiNER.from_pretrained(str(OWN_NER) if self.own_ner else BASE_NER).eval()
        self.tok = AutoTokenizer.from_pretrained(MT_MODEL)
        dtype = torch.float32 if self.device == "cpu" else torch.bfloat16
        self.mt = AutoModelForCausalLM.from_pretrained(MT_MODEL, dtype=dtype).to(self.device).eval()
        self.glossary = Glossary()

    def info(self):
        return {
            "ner": "LegalGLiNER" if self.own_ner else "GLiNER gốc",
            "own_ner": self.own_ner,
            "mt": "HY-MT2-1.8B",
            "terms": len(self.glossary.pairs),
        }

    # ----- Nhận diện -----
    def entities(self, text, side):
        """Thực thể trong văn bản; mỗi mục có vị trí, loại và các thuật ngữ từ điển nằm trong tên."""
        found = []
        terms = self.glossary.find(text, side)
        for offset, part in chunks(text, 1200):
            if not part.strip():
                continue
            for e in self.ner.predict_entities(part, list(LABELS), threshold=CANDIDATE):
                kind = LABELS[e["label"]]
                span = trim(text, offset + e["start"], offset + e["end"], kind)
                if not span:
                    continue
                s, t = span
                inside = [i for a, b, i in terms if a >= s and b <= t]
                if e["score"] >= self.threshold[kind] or (kind == "org" and inside):
                    found.append({"start": s, "end": t, "kind": kind, "score": e["score"], "terms": inside if kind == "org" else []})
        keep = []
        for e in sorted(found, key=lambda e: -e["score"]):
            if all(e["end"] <= k["start"] or e["start"] >= k["end"] for k in keep):
                keep.append(e)
        return sorted(keep, key=lambda e: e["start"])

    # ----- Dịch -----
    def generate(self, text, target, hints=(), on_text=None):
        from transformers import TextStreamer

        class Stream(TextStreamer):
            def on_finalized_text(self, piece, stream_end=False):
                if piece:
                    on_text(piece)

        lang = "English" if target == "en" else "Vietnamese"
        prompt = ""
        if hints:
            prompt = "Reference the following translations:\n" + "".join(f"{a} translates to {b}\n" for a, b in hints) + "\n"
        prompt += (f"Translate the following text into {lang}. Note that you should only output the translated result "
                   f"without any additional explanation:\n\n{text}")
        x = self.tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                         return_tensors="pt", return_dict=True).to(self.device)
        size = x["input_ids"].shape[1]
        streamer = Stream(self.tok, skip_prompt=True, skip_special_tokens=True) if on_text else None
        with self.torch.inference_mode():
            out = self.mt.generate(**x, max_new_tokens=min(2048, 3 * size + 64), do_sample=False, temperature=None,
                                   top_p=None, top_k=None, streamer=streamer)[0][size:]
        eos = self.mt.generation_config.eos_token_id
        finished = int(out[-1]) in (eos if isinstance(eos, list) else [eos])
        return re.sub(r"\s*\n\s*", " ", self.tok.decode(out, skip_special_tokens=True)).strip(), finished

    def translate(self, text, source, emit):
        """Dịch từng đoạn, phát sự kiện qua emit(dict)."""
        target = "en" if source == "vi" else "vi"
        rows = [unicodedata.normalize("NFC", p).strip() for p in text.splitlines()]
        rows = [r for r in rows if r]
        src = [self.entities(r, source) for r in rows]
        emit({"type": "source", "rows": [{"text": r, "ents": self._public(e)} for r, e in zip(rows, src)]})
        for i, row in enumerate(rows):
            emit({"type": "start", "row": i})
            m = MARKER.match(row)
            marker = m.group() if m else ""
            if marker:
                emit({"type": "text", "row": i, "text": marker})
            parts, fixes, missing = [], [], []
            for offset, part in chunks(row[len(marker):]):
                offset += len(marker)
                want = {t for e in src[i] if e["start"] >= offset and e["end"] <= offset + len(part) for t in e["terms"]}
                out, fixed, left = self._one(part.strip(), target, source, want, i, emit)
                parts.append(out)
                fixes += fixed
                missing += left
                if offset + len(part) < len(row):
                    emit({"type": "text", "row": i, "text": " "})
            out = marker + " ".join(parts)
            ents = self._target_entities(out, target, src[i])
            self._link(row, src[i], out, ents)
            emit({"type": "done", "row": i, "text": out, "ents": self._public(ents), "source_ents": self._public(src[i]),
                  "fixes": fixes, "missing": missing})
        emit({"type": "end"})

    def _one(self, part, target, source, want, row, emit):
        if not re.search(r"[^\W\d_]{2}", part):
            return part, [], []  # chỉ có số hoặc ký hiệu
        first, _ = self.generate(part, target, on_text=lambda t: emit({"type": "text", "row": row, "text": t}))
        g = self.glossary
        before = want & {i for _, _, i in g.find(first, target)}
        missing = sorted(want - before)
        if not missing:
            return first, [], []
        emit({"type": "retry", "row": row, "names": [g.name(i, target) for i in missing]})
        spelled = {i: part[a:b] for a, b, i in g.find(part, source)}  # gợi ý theo đúng cách viết trong câu
        hints = [(spelled.get(i, g.name(i, source)), g.name(i, target)) for i in sorted(want)]
        new, finished = self.generate(part, target, hints)
        after = want & {i for _, _, i in g.find(new, target)}
        if not accept(first, new, finished, before, after, target):
            return first, [], [g.name(i, target) for i in missing]
        return new, [{"names": [g.name(i, target) for i in sorted(after - before)], "before": first}], [
            g.name(i, target) for i in sorted(want - after)]

    def _target_entities(self, text, side, source_ents):
        """NER trên bản dịch, bổ sung tên khớp từ điển của các cơ quan đã nhận diện ở bản gốc."""
        ents = self.entities(text, side)
        want = {t for e in source_ents for t in e["terms"]}
        for a, b, i in self.glossary.find(text, side):
            if i in want and all(b <= e["start"] or a >= e["end"] for e in ents):
                ents.append({"start": a, "end": b, "kind": "org", "score": 1.0, "terms": [i]})
        return sorted(ents, key=lambda e: e["start"])

    @staticmethod
    def _link(src_text, src, out_text, out):
        """Nối tên gốc với tên dịch: theo từ điển, theo số hiệu, rồi cặp duy nhất còn lại của mỗi loại."""
        for e in src + out:
            e["link"] = None
        n = 0

        def pair(a, b):
            nonlocal n
            a["link"] = b["link"] = n
            n += 1

        def code(text, e):
            return _codes(text[e["start"]:e["end"]])

        same = (
            lambda a, b: a["terms"] and a["terms"] == b["terms"],
            lambda a, b: a["kind"] == b["kind"] == "doc" and code(src_text, a) and code(src_text, a) == code(out_text, b),
        )
        for rule in same:
            for a in src:
                b = next((b for b in out if a["link"] is None and b["link"] is None and rule(a, b)), None)
                if b:
                    pair(a, b)
        for kind in ("org", "doc"):
            left = [e for e in src if e["link"] is None and e["kind"] == kind]
            right = [e for e in out if e["link"] is None and e["kind"] == kind]
            if len(left) == len(right) == 1:
                pair(left[0], right[0])

    @staticmethod
    def _public(ents):
        return [{"start": e["start"], "end": e["end"], "kind": e["kind"], "link": e.get("link")} for e in ents]
