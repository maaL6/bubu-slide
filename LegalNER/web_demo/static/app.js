const $ = id => document.getElementById(id);
const TEN = { vi: "Tiếng Việt", en: "Tiếng Anh" };
let goc = "vi", sanSang = false, dangDich = null, cacDong = [], ghim = null;

function bao(chu, loi = false) {
  $("trang-thai").textContent = chu;
  $("trang-thai").classList.toggle("loi", loi);
}

// ---------- Nhập văn bản ----------
function datChieu(ngu) {
  goc = ngu;
  $("ngu-goc").textContent = TEN[goc];
  $("ngu-dich").textContent = TEN[goc === "vi" ? "en" : "vi"];
}
function doanNgu(chu) {
  const cai = (chu.match(/\p{L}/gu) || []).length;
  const dau = (chu.normalize("NFC").match(/[ăâđêôơưàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ]/gi) || []).length;
  if (cai > 10) datChieu(dau / cai > 0.05 ? "vi" : "en");
}
function sua() {
  dangDich?.abort();
  $("nhap").hidden = false;
  $("ket").hidden = $("sua").hidden = $("chep").hidden = true;
}
function datVanBan(chu) {
  sua();
  $("vb").value = chu;
  $("vb").scrollTop = 0;
  doanNgu(chu);
  capNhat();
}
async function moTep(tep) {
  if (!tep) return;
  $("mau").value = "";
  bao(`Đang đọc ${tep.name}`);
  try {
    const r = await fetch("/api/open", { method: "POST", body: tep, headers: { "Content-Type": "application/octet-stream", "X-File-Name": encodeURIComponent(tep.name) } });
    const d = await r.json();
    if (!r.ok) return bao(d.error, true);
    datVanBan(d.text);
    bao(`Đã mở ${tep.name}`);
  } catch { bao("Không mở được tệp. Kiểm tra cửa sổ dòng lệnh xem chương trình còn chạy không.", true); }
}

// ---------- Hiện kết quả ----------
function to(p, chu, ents = []) {
  p.replaceChildren();
  let i = 0;
  for (const e of ents) {
    p.append(chu.slice(i, e.start));
    const s = document.createElement("span");
    s.className = e.kind;
    s.textContent = chu.slice(e.start, e.end);
    if (e.link !== null) { s.dataset.n = e.link; s.tabIndex = 0; s.setAttribute("role", "button"); }
    p.append(s);
    i = e.end;
  }
  p.append(chu.slice(i));
}
function taoDong(d) {
  const dong = document.createElement("div");
  dong.className = "dong";
  dong.innerHTML = "<div><p></p></div><div><p></p></div>";
  const [a, b] = dong.querySelectorAll("p");
  a.lang = goc; b.lang = goc === "vi" ? "en" : "vi";
  to(a, d.text, d.ents);
  $("ket").append(dong);
  return { dong, a, b, goc: d.text, dich: "" };
}
function ghiChu(o, e) {
  const cot = o.dong.lastElementChild;
  for (const f of e.fixes) {
    const d = document.createElement("details");
    d.className = "ghi";
    d.innerHTML = "<summary></summary><p></p>";
    d.firstChild.textContent = `Đã dịch lại cho đúng tên: ${f.names.join("; ")}`;
    d.lastChild.textContent = `Bản dịch đầu: ${f.before}`;
    cot.append(d);
  }
  if (e.missing.length) {
    const p = document.createElement("p");
    p.className = "ghi thieu";
    p.textContent = `Tên chưa khớp từ điển: ${e.missing.join("; ")}`;
    cot.append(p);
  }
}
const XU_LY = {
  source(e) { $("ket").replaceChildren(); cacDong = e.rows.map(taoDong); },
  start(e) { cacDong[e.row].dong.classList.add("dang"); bao(`Đang dịch đoạn ${e.row + 1}/${cacDong.length}`); },
  text(e) { const o = cacDong[e.row]; o.dich += e.text; o.b.textContent = o.dich; },
  retry(e) { cacDong[e.row].dong.classList.add("lai"); bao(`Đang dịch lại cho đúng tên: ${e.names.join("; ")}`); },
  done(e) {
    const o = cacDong[e.row];
    o.dong.classList.remove("dang", "lai");
    o.dich = e.text;
    to(o.a, o.goc, e.source_ents);
    to(o.b, e.text, e.ents);
    ghiChu(o, e);
  },
  end() {
    const dem = k => $("ket").querySelectorAll(`.dong > div:first-child .${k}`).length;
    bao(`Đã dịch xong. Bản gốc có ${dem("org")} tên cơ quan, ${dem("doc")} văn bản pháp luật.`);
    $("chep").hidden = false;
  },
  error(e) { throw new Error(e.message); },
};

async function dich() {
  if (dangDich) return dangDich.abort();
  const chu = $("vb").value;
  const viec = dangDich = new AbortController();
  ghim = null;
  $("nhap").hidden = true;
  $("ket").replaceChildren();
  $("ket").hidden = $("sua").hidden = false;
  $("chep").hidden = true;
  $("bang").scrollTop = 0;
  bao("Đang tìm tên cơ quan và văn bản");
  capNhat();
  let xong = false;
  try {
    const r = await fetch("/api/translate", { method: "POST", signal: viec.signal, headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text: chu, source: goc }) });
    if (!r.ok) { sua(); throw new Error((await r.json()).error); }
    const doc = r.body.pipeThrough(new TextDecoderStream()).getReader();
    for (let du = ""; ;) {
      const { value, done } = await doc.read();
      if (done) break;
      const dong = (du + value).split("\n");
      du = dong.pop();
      for (const d of dong) { const e = JSON.parse(d); XU_LY[e.type](e); xong ||= e.type === "end"; }
    }
    if (!xong) throw new Error("Mất kết nối khi đang dịch. Bấm Dịch để thử lại.");
  } catch (e) {
    cacDong.forEach(o => o.dong.classList.remove("dang", "lai"));
    if (e.name === "AbortError") bao("Đã dừng.");
    else bao(e instanceof TypeError ? "Không kết nối được. Kiểm tra cửa sổ dòng lệnh xem chương trình còn chạy không." : e.message, true);
  } finally {
    if (dangDich === viec) dangDich = null;
    capNhat();
  }
}
function capNhat() {
  $("dich").textContent = dangDich ? "Dừng" : "Dịch";
  $("dich").classList.toggle("dung", !!dangDich);
  $("dich").disabled = !dangDich && (!sanSang || !$("vb").value.trim());
  $("dao").disabled = !!dangDich;
}

// ---------- Nối tên gốc với tên dịch ----------
function sang(ten) {
  $("ket").querySelectorAll(".sang").forEach(e => e.classList.remove("sang"));
  if (ten?.isConnected) ten.closest(".dong").querySelectorAll(`[data-n="${ten.dataset.n}"]`).forEach(e => e.classList.add("sang"));
}
const tenO = e => e.target.closest?.("[data-n]");
$("ket").addEventListener("mouseover", e => sang(tenO(e) || ghim));
$("ket").addEventListener("mouseleave", () => sang(ghim));
$("ket").addEventListener("focusin", e => sang(tenO(e) || ghim));
$("ket").addEventListener("click", e => { const t = tenO(e); ghim = t === ghim ? null : t; sang(ghim); });
$("ket").addEventListener("keydown", e => { if (tenO(e) && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); tenO(e).click(); } });

// ---------- Nút bấm ----------
$("dich").onclick = dich;
$("sua").onclick = () => { sua(); bao(""); capNhat(); $("vb").focus(); };
$("mo").onclick = () => $("tep").click();
$("tep").onchange = () => { moTep($("tep").files[0]); $("tep").value = ""; };
$("vb").oninput = capNhat;
$("vb").onpaste = () => setTimeout(() => doanNgu($("vb").value));
$("vb").onkeydown = e => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey) && !$("dich").disabled) dich(); };
$("dao").onclick = () => {
  const xong = !$("chep").hidden, ban = cacDong.map(o => o.dich).join("\n");
  const moi = goc === "vi" ? "en" : "vi";
  if (xong) { sua(); $("vb").value = ban; $("mau").value = ""; }
  datChieu(moi);
  capNhat();
};
$("chep").onclick = async () => {
  await navigator.clipboard.writeText(cacDong.map(o => o.dich).join("\n"));
  bao("Đã chép bản dịch.");
};
addEventListener("dragover", e => { e.preventDefault(); $("bang").classList.add("tha"); });
addEventListener("dragleave", e => { if (!e.relatedTarget) $("bang").classList.remove("tha"); });
addEventListener("drop", e => { e.preventDefault(); $("bang").classList.remove("tha"); moTep(e.dataTransfer.files[0]); });

async function khoiDong() {
  try {
    const s = await (await fetch("/api/status")).json();
    if (s.error) return bao(`Không tải được mô hình: ${s.error}`, true);
    if (s.ready) {
      sanSang = true;
      bao("");
      $("mo-hinh").textContent = `Dịch: ${s.info.mt}. Nhận diện tên: ${s.info.ner}. Từ điển: ${s.info.terms} cặp.`;
      return capNhat();
    }
    bao("Đang tải mô hình. Lần chạy đầu có thể mất vài phút.");
  } catch { bao("Không kết nối được với chương trình.", true); }
  setTimeout(khoiDong, 1000);
}
fetch("/api/examples").then(r => r.json()).then(ds => {
  ds.forEach((d, i) => $("mau").add(new Option(d.name, i)));
  $("mau").onchange = () => { const d = ds[$("mau").value]; if (d) { datVanBan(d.text); bao(""); } };
});
datChieu("vi");
capNhat();
khoiDong();
