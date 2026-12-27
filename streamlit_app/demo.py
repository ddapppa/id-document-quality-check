"""Halaman demo pemeriksa foto identitas. Jalankan dari folder proyek: streamlit run streamlit_app/demo.py

Tab pertama menirukan pemakaiannya di aplikasi bank: foto diperiksa, data paspornya dibaca, lalu nasabah membetulkan yang
salah. Tab kedua untuk mencoba foto lain. Pemeriksanya sama dengan yang dipakai API, jadi jawaban keduanya selalu sama.
"""
import base64
from datetime import date
import io
import sys
from pathlib import Path

import streamlit as st
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT / "FastAPI"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from app.core.config import Settings, get_settings
from app.core.exceptions import InvalidImageError
from app.schemas.check import CheckResponse, Problem
from app.services.document_service import DocumentService, read_photo
from src.passport import CODE_FROM, PassportData

SAMPLE_DIR = ROOT / "data" / "samples"
SAMPLES = {"Kartu": "accepted.jpg", "Paspor": "bank_3_accepted.jpg", "Silau": "glare.jpg", "Terpotong": "cut_off.jpg", "Menyamping": "sideways.jpg"}
UPLOAD = "Unggah foto"
ATTEMPTS = ("bank_1_cut_off.jpg", "bank_2_glare.jpg", "bank_3_accepted.jpg")  # tiga foto dari dokumen yang sama
STAGES = ("photo", "data", "finished")
STEPS = ("Foto identitas", "Periksa data", "Selfie", "Rekening jadi")  # tiga yang pertama sepasang dengan STAGES
FIELDS = {"surname": "Nama belakang", "given_names": "Nama depan", "number": "Nomor paspor", "nationality": "Kewarganegaraan",
          "birth_date": "Tanggal lahir", "expiry_date": "Berlaku sampai", "sex": "Jenis kelamin"}
SEXES = {"M": "Laki-laki", "F": "Perempuan"}
PROBLEMS = {"cut_off": "Terpotong", "blur": "Buram", "glare": "Silau", "dark": "Gelap", "overexposed": "Terlalu terang"}
BLUE = "#257de0"


@st.cache_resource(show_spinner="Memuat model...")
def load_service() -> DocumentService:
    return DocumentService(get_settings())


@st.cache_data(show_spinner="Memeriksa foto...")
def check_sample(name: str) -> CheckResponse:
    """Hanya jawaban foto contoh yang diingat. Foto unggahan tidak pernah disimpan."""
    return load_service().check((SAMPLE_DIR / name).read_bytes())


def draw_outline(photo: Image.Image, corners: list[tuple[float, float]] | None, width: int, height: int) -> Image.Image:
    """Foto dengan garis di tepi dokumen yang ditemukan. Ukurannya dua kali width x height supaya tajam di layar."""
    preview = photo.copy()
    preview.thumbnail((2 * width, 2 * height))
    if corners:
        scale = preview.width / photo.width
        points = [(x * scale, y * scale) for x, y in corners]
        ImageDraw.Draw(preview).line([*points, *points[:2]], fill=BLUE, width=8, joint="curve")
    return preview


def show_verdict(report: CheckResponse) -> None:
    advice = " ".join(report.messages)
    if report.accepted:
        st.success(f"**{advice}**", icon=":material/check_circle:")
    elif report.document_found:
        st.error(f"**Foto perlu diulang.** {advice}", icon=":material/replay:")
    else:
        st.warning(advice, icon=":material/search_off:")


# ---------------------------------------------------------------- Tab 1: simulasi buka rekening


def go_to(stage: str, attempt: int = 0) -> None:
    st.session_state.update(stage=stage, attempt=attempt % len(ATTEMPTS))


def send_data() -> None:
    """Simpan isi kolom, karena Streamlit melupakannya begitu kolomnya tidak tampil lagi."""
    st.session_state.update(stage="finished", answers={name: st.session_state[name] for name in FIELDS})


def show_steps(current: int) -> None:
    done = [f":green-badge[:material/check: {name}]" for name in STEPS[:current]]
    later = [f":gray-badge[{name}]" for name in STEPS[current + 1:]]
    st.markdown(" :material/chevron_right: ".join([*done, f":blue-badge[{STEPS[current]}]", *later]))


def quality_badges(problems: list[Problem]) -> str:
    names = [(PROBLEMS[problem.name], problem.detected) for problem in problems]
    return " ".join(f":red-badge[{name}]" if detected else f":green-badge[Tidak {name.lower()}]" for name, detected in names)


def as_text(name: str, value: str | date | None) -> str:
    if isinstance(value, date):
        return value.strftime("%d/%m/%Y")
    return (SEXES.get(value) if name == "sex" else value) or "-"


def changed_fields(data: PassportData | None, answers: dict) -> list[str]:
    """Kolom yang isinya berbeda dari paspor. Beda huruf besar, huruf kecil, dan spasi tidak dihitung."""
    def plain(name: str, value: str | date | None) -> str:
        return " ".join(as_text(name, value).split()).upper()

    return [name for name in FIELDS if plain(name, answers[name]) != plain(name, getattr(data, name, None))]


def show_photo(photo: Image.Image, report: CheckResponse, attempt: int) -> None:
    st.caption(f"Foto ke-{attempt + 1}")
    preview = draw_outline(photo, report.corners, 300, 380)
    st.image(preview, width=preview.width // 2)
    show_verdict(report)
    if report.accepted:
        st.button("Lanjut", type="primary", width="stretch", on_click=go_to, args=("data", attempt))
    else:
        st.button("Foto ulang", icon=":material/photo_camera:", type="primary", width="stretch", on_click=go_to, args=("photo", attempt + 1))


def show_form(data: PassportData | None) -> dict:
    """Kolomnya sudah terisi dari paspor, dan semuanya boleh diubah. Kembaliannya isi kolom saat ini."""
    st.markdown("Cocokkan dengan paspormu. Betulkan kalau ada yang salah." if data else "Kode paspornya tidak terbaca. Isi datanya sendiri.")
    first = {name: getattr(data, name, None) for name in FIELDS}
    answers = {name: st.text_input(FIELDS[name], first[name] or "", max_chars=longest, key=name)
               for name, longest in (("surname", 39), ("given_names", 39), ("number", 9), ("nationality", 3))}
    for name, earliest, latest in (("birth_date", date(1900, 1, 1), "today"), ("expiry_date", date(2000, 1, 1), date(2099, 12, 31))):
        answers[name] = st.date_input(FIELDS[name], first[name], earliest, latest, key=name, format="DD/MM/YYYY")
    answers["sex"] = st.segmented_control(FIELDS["sex"], list(SEXES), format_func=SEXES.get, default=first["sex"] or None, key="sex")
    complete = all(value for name, value in answers.items() if name != "given_names")  # ada orang yang namanya hanya satu kata
    st.button("Data sudah benar", type="primary", width="stretch", disabled=not complete, on_click=send_data)
    return answers


def show_finish(changed: list[str]) -> None:
    st.success("**Data diterima.** Lanjut ambil selfie.", icon=":material/check_circle:")
    if changed:
        st.warning(f"Akan dicek ulang oleh petugas: **{', '.join(FIELDS[name] for name in changed)}**.", icon=":material/person_search:")
    st.markdown("Di aplikasi sungguhan, sistem lain lalu memeriksa keaslian dokumennya dan mencocokkan wajahnya. Keduanya di luar proyek ini.")
    st.button("Ulangi simulasi", icon=":material/restart_alt:", width="stretch", on_click=go_to, args=("photo",))


def explain_check(report: CheckResponse) -> None:
    st.markdown("1\\. Dokumen dicari di foto, lalu ditandai garis biru.")
    st.markdown("2\\. Dokumen diluruskan supaya mudah dibaca.")
    st.image(base64.b64decode(report.document_image), width=430)
    st.markdown("3\\. Kualitas fotonya dinilai.")
    st.markdown(quality_badges(report.problems))
    decision = "foto diterima, lalu datanya dibaca" if report.accepted else "nasabah diminta memotret ulang"
    st.markdown(f"4\\. Keputusan: **{decision}**.")
    st.caption(f"Semuanya selesai dalam {report.milliseconds:.0f} milidetik.")


def explain_reading(report: CheckResponse, answers: dict) -> None:
    data, changed = report.passport, changed_fields(report.passport, answers)
    page = Image.open(io.BytesIO(base64.b64decode(report.document_image)))
    st.markdown("1\\. Kode dua baris di bagian bawah paspor dibaca.")
    st.image(page.crop((0, round(page.height * CODE_FROM), page.width, page.height)), width="stretch")
    if data:
        st.markdown("2\\. Angka pemeriksanya dihitung ulang, dan cocok.")
        st.markdown(" ".join(f":green-badge[:material/check: {FIELDS[name]}]" for name in ("number", "birth_date", "expiry_date")))
        st.caption("Angka pemeriksa ikut tercetak di kode itu, jadi nomor dan tanggal yang salah baca langsung ketahuan. "
                   "Nama tidak punya angka pemeriksa, jadi nasabah diminta mengeceknya.")
        if data.expiry_date < date.today():
            st.caption("Paspor tiruan ini sudah habis masa berlakunya. Aplikasi sungguhan akan meminta paspor yang masih berlaku.")
    st.markdown("3\\. Isian nasabah dibandingkan dengan isi paspor.")
    status = {True: ":orange-badge[Berbeda, dicek ulang]", False: ":green-badge[Sama]"}
    st.table([{"Data": label, "Terbaca di paspor": as_text(name, getattr(data, name, None)), "Isian nasabah": as_text(name, answers[name]),
               "Hasil": status[name in changed]} for name, label in FIELDS.items()])


@st.fragment
def show_simulation(settings: Settings) -> None:
    stage, attempt = st.session_state.get("stage", "photo"), st.session_state.get("attempt", 0)
    report = check_sample(ATTEMPTS[attempt])
    show_steps(STAGES.index(stage))
    customer, system = st.columns([1, 2], gap="medium")
    with customer.container(border=True):
        st.markdown("**Layar HP nasabah**")
        if stage == "photo":
            show_photo(Image.fromarray(read_photo((SAMPLE_DIR / ATTEMPTS[attempt]).read_bytes(), settings)), report, attempt)
        elif stage == "data":
            answers = show_form(report.passport)
        else:
            answers = st.session_state["answers"]
            show_finish(changed_fields(report.passport, answers))
    with system.container(border=True):
        st.markdown("**Yang dikerjakan sistem**")
        if stage == "photo":
            explain_check(report)
        else:
            explain_reading(report, answers)
    st.caption("Ini simulasi. Tidak terhubung ke bank mana pun, dan ketiga fotonya berasal dari satu paspor tiruan.")


# ---------------------------------------------------------------- Tab 2: coba foto lain


def choose_photo(settings: Settings) -> bytes | None:
    choice = st.segmented_control("Pilih foto", [*SAMPLES, UPLOAD], default="Kartu", required=True)
    if choice != UPLOAD:
        return (SAMPLE_DIR / SAMPLES[choice]).read_bytes()
    upload = st.file_uploader("Foto JPEG, PNG, atau WebP", type=["jpg", "jpeg", "png", "webp"], max_upload_size=settings.max_upload_mb)
    st.caption("Jangan unggah KTP atau dokumen asli. Pakai contoh dari dataset MIDV-2020. Foto diproses di memori dan tidak disimpan.")
    return upload.getvalue() if upload else None


def problem_row(problem: Problem) -> dict[str, str]:
    def show(value: float) -> str:
        return (f"{value:.1f}%" if problem.name == "cut_off" else f"{value:.2f}").replace(".", ",")

    result = ":red-badge[Bermasalah]" if problem.detected else ":green-badge[Baik]"
    return {"Masalah": PROBLEMS[problem.name], "Nilai": show(problem.score), "Batas": show(problem.limit), "Hasil": result}


@st.fragment
def show_trial(settings: Settings) -> None:
    data = choose_photo(settings)
    if data is None:
        return
    try:
        photo = Image.fromarray(read_photo(data, settings))
    except InvalidImageError as error:
        st.error(error.message)
        return
    report = load_service().check(data)
    show_verdict(report)

    find, straighten, judge = st.columns(3, gap="medium")
    preview = draw_outline(photo, report.corners, 420, 460)
    find.markdown("**1. Dokumen dicari**")
    find.image(preview, width=preview.width // 2)
    if report.document_found:
        straighten.markdown("**2. Dokumen diluruskan**")
        straighten.image(base64.b64decode(report.document_image))
        judge.markdown("**3. Kualitas foto dinilai**")
        judge.table([problem_row(problem) for problem in report.problems])
        judge.caption("Nilai di atas batas berarti bermasalah. Nilai untuk Terpotong adalah persen bagian dokumen yang berada di luar foto.")
        if report.passport:
            judge.markdown("**4. Data paspor dibaca**")
            judge.table([{"Data": label, "Isi": as_text(name, getattr(report.passport, name))} for name, label in FIELDS.items()])
        elif report.accepted:
            judge.caption("Datanya tidak dibaca, karena dokumen ini tidak punya kode paspor atau kodenya tidak terbaca.")
        judge.caption(f"Diproses dalam {report.milliseconds:.0f} milidetik.")


def main() -> None:
    st.set_page_config(page_title="Periksa foto identitas", page_icon=":material/badge:", layout="wide")
    st.title("Periksa Foto Identitas")
    st.caption("Memastikan foto dokumen identitas jelas dan lengkap, lalu membaca data paspornya supaya nasabah tinggal mengecek.")
    settings = get_settings()
    simulation, trial = st.tabs(["Simulasi buka rekening", "Coba foto lain"])
    with simulation:
        show_simulation(settings)
    with trial:
        show_trial(settings)
    st.caption("Prototipe portofolio. Dilatih dengan dokumen tiruan MIDV-2020, bukan KTP Indonesia, dan belum layak untuk e-KYC sungguhan.")


if __name__ == "__main__":
    main()
