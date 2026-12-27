const $ = (id) => document.getElementById(id);
const NAMES = { cut_off: "Terpotong", blur: "Buram", glare: "Silau", dark: "Gelap", overexposed: "Terlalu terang" };
let latest = 0;

function showVerdict(text, good) {
  $("empty").hidden = true;
  $("result").hidden = false;
  $("verdict").textContent = text;
  $("verdict").classList.toggle("good", good);
}

function fill(parent, tag, items, write) {
  parent.replaceChildren(...items.map((item) => {
    const element = document.createElement(tag);
    write(element, item);
    return element;
  }));
}

function showProblem(row, problem) {
  const percent = problem.name === "cut_off";
  const show = (value) => (percent ? `${value.toFixed(1)}%` : value.toFixed(2)).replace(".", ",");
  const cells = [NAMES[problem.name], show(problem.score), show(problem.limit), problem.detected ? "Bermasalah" : "Baik"];
  fill(row, "td", cells, (cell, text) => { cell.textContent = text; });
  row.lastChild.className = problem.detected ? "bad" : "good";
}

function showReport(report) {
  const title = !report.document_found ? "Dokumen tidak ditemukan" : report.accepted ? "Foto layak dipakai" : "Foto perlu diulang";
  showVerdict(title, report.accepted);
  fill($("messages"), "li", report.accepted ? [] : report.messages, (item, text) => { item.textContent = text; });
  $("details").hidden = !report.document_found;
  $("timing").textContent = `Diproses dalam ${Math.round(report.milliseconds)} milidetik.`;
  if (!report.document_found) return;
  $("overlay").setAttribute("viewBox", `0 0 ${report.image_size[0]} ${report.image_size[1]}`);
  $("outline").setAttribute("points", report.corners.map((corner) => corner.join(",")).join(" "));
  fill($("problems"), "tr", report.problems, showProblem);
  $("document").src = `data:image/jpeg;base64,${report.document_image}`;
}

async function check(file) {
  const request = ++latest;
  $("outline").setAttribute("points", "");
  URL.revokeObjectURL($("preview").src);
  $("preview").src = URL.createObjectURL(file);
  $("stage").hidden = false;
  showVerdict("Memeriksa...", true);
  $("messages").replaceChildren();
  $("details").hidden = true;
  $("timing").textContent = "";
  const body = new FormData();
  body.append("photo", file);
  try {
    const response = await fetch("/api/v1/check", { method: "POST", body });
    const answer = await response.json();
    if (request !== latest) return; // pengguna sudah memilih foto lain
    if (response.ok) showReport(answer);
    else showVerdict(typeof answer.detail === "string" ? answer.detail : "Foto ini tidak bisa diproses.", false);
  } catch {
    if (request === latest) showVerdict("Server tidak menjawab. Coba lagi.", false);
  }
}

$("photo").addEventListener("change", (event) => { if (event.target.files[0]) check(event.target.files[0]); });
$("drop").addEventListener("dragover", (event) => { event.preventDefault(); $("drop").classList.add("over"); });
$("drop").addEventListener("dragleave", () => $("drop").classList.remove("over"));
$("drop").addEventListener("drop", (event) => {
  event.preventDefault();
  $("drop").classList.remove("over");
  if (event.dataTransfer.files[0]) check(event.dataTransfer.files[0]);
});
