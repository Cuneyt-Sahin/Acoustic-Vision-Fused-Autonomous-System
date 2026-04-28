from __future__ import annotations

import tempfile
from pathlib import Path

from pygments import highlight
from pygments.formatters import ImageFormatter
from pygments.formatters.img import FontNotFound
from pygments.lexers import PythonLexer
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


ROOT_DIR = Path(__file__).resolve().parent
OUTPUT_PDF = ROOT_DIR / "Ek_Belge_Kaynak_Kodlari_ve_Yazilim_Mimarisi.pdf"


MODULES = [
	{
		"file": "audio_engine.py",
		"function": "Bu modül, `librosa` kullanarak ses sinyallerini STFT yöntemine göre analiz eder ve zaman tabanlı akustik güven skorları üretir.",
	},
	{
		"file": "vision_engine.py",
		"function": "Bu modül, OpenCV tabanlı HSV segmentasyonu ile bitkide yeşil/sarı piksel oranlarını çıkarır ve stres indeksini hesaplar.",
	},
	{
		"file": "decision_logic.py",
		"function": "Bu modül, akustik tespit ve görsel stres çıktısını birleştirerek pompaya noktasal müdahale kararı üretir.",
	},
	{
		"file": "main_ui.py",
		"function": "Bu modül, Streamlit arayüzünde ses/görüntü yükleme, gerçek zamanlı simülasyon ve karar çıktılarının görselleştirilmesini yönetir.",
	},
]


def draw_page_background(canvas, doc):
	canvas.saveState()
	width, height = A4
	canvas.setFillColor(colors.HexColor("#0F172A"))
	canvas.rect(0, 0, width, height, stroke=0, fill=1)
	canvas.setFillColor(colors.HexColor("#111827"))
	canvas.rect(1 * cm, 1 * cm, width - 2 * cm, height - 2 * cm, stroke=0, fill=1)
	canvas.restoreState()


def _register_pdf_fonts() -> dict[str, str]:
	font_paths = {
		"regular": Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf"),
		"bold": Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
		"italic": Path("/System/Library/Fonts/Supplemental/Arial Italic.ttf"),
	}

	if all(path.exists() for path in font_paths.values()):
		pdfmetrics.registerFont(TTFont("DocRegular", str(font_paths["regular"])))
		pdfmetrics.registerFont(TTFont("DocBold", str(font_paths["bold"])))
		pdfmetrics.registerFont(TTFont("DocItalic", str(font_paths["italic"])))
		return {
			"regular": "DocRegular",
			"bold": "DocBold",
			"italic": "DocItalic",
		}

	return {
		"regular": "Helvetica",
		"bold": "Helvetica-Bold",
		"italic": "Helvetica-Oblique",
	}


def _build_styles(fonts: dict[str, str]):
	styles = getSampleStyleSheet()
	styles.add(
		ParagraphStyle(
			name="TitleBig",
			parent=styles["Title"],
			fontName=fonts["bold"],
			fontSize=20,
			leading=25,
			textColor=colors.HexColor("#E5E7EB"),
			alignment=1,
			spaceAfter=16,
		)
	)
	styles.add(
		ParagraphStyle(
			name="Subtitle",
			parent=styles["Heading2"],
			fontName=fonts["bold"],
			fontSize=14,
			leading=18,
			textColor=colors.HexColor("#93C5FD"),
			alignment=1,
			spaceAfter=22,
		)
	)
	styles.add(
		ParagraphStyle(
			name="BodyDark",
			parent=styles["BodyText"],
			fontName=fonts["regular"],
			fontSize=10.8,
			leading=16,
			textColor=colors.HexColor("#E5E7EB"),
			spaceAfter=10,
		)
	)
	styles.add(
		ParagraphStyle(
			name="HeadingDark",
			parent=styles["Heading2"],
			fontName=fonts["bold"],
			fontSize=13,
			leading=18,
			textColor=colors.HexColor("#A7F3D0"),
			spaceBefore=6,
			spaceAfter=10,
		)
	)
	styles.add(
		ParagraphStyle(
			name="CodeCaption",
			parent=styles["BodyText"],
			fontName=fonts["italic"],
			fontSize=9,
			leading=12,
			textColor=colors.HexColor("#CBD5E1"),
			spaceAfter=8,
		)
	)
	return styles


def _render_code_to_image(code: str, output_path: Path) -> None:
	base_options = {
		"font_size": 14,
		"line_numbers": True,
		"line_number_bg": "#0B1220",
		"line_number_fg": "#8FA6C9",
		"image_format": "PNG",
		"style": "monokai",
		"bgcolor": "#0B1020",
		"hl_lines": [],
		"line_pad": 3,
		"image_pad": 16,
	}

	candidate_fonts = ["Menlo", "Monaco", "Courier New", "Courier", ""]
	formatter = None
	for font_name in candidate_fonts:
		try:
			options = dict(base_options)
			if font_name:
				options["font_name"] = font_name
			formatter = ImageFormatter(**options)
			break
		except FontNotFound:
			continue

	if formatter is None:
		formatter = ImageFormatter(**base_options)

	image_bytes = highlight(code, PythonLexer(), formatter)
	output_path.write_bytes(image_bytes)


def _chunk_code(code: str, lines_per_chunk: int = 65) -> list[str]:
	lines = code.splitlines()
	if not lines:
		return [""]
	chunks = []
	for index in range(0, len(lines), lines_per_chunk):
		chunks.append("\n".join(lines[index : index + lines_per_chunk]))
	return chunks


def _safe_read(path: Path) -> str:
	if not path.exists():
		return f"# Dosya bulunamadı: {path.name}\n"
	return path.read_text(encoding="utf-8")


def _collect_libraries(req_path: Path) -> list[str]:
	if not req_path.exists():
		return ["streamlit", "numpy", "opencv-python", "librosa", "matplotlib", "soundfile"]
	libraries = []
	for line in req_path.read_text(encoding="utf-8").splitlines():
		clean = line.strip()
		if not clean or clean.startswith("#"):
			continue
		libraries.append(clean)
	extras = ["reportlab>=4.0.0", "Pygments>=2.17.0", "Pillow>=10.0.0"]
	for item in extras:
		if item.split(">=")[0].lower() not in " ".join(libraries).lower():
			libraries.append(item)
	return libraries


def build_pdf() -> Path:
	fonts = _register_pdf_fonts()
	styles = _build_styles(fonts)

	document = SimpleDocTemplate(
		str(OUTPUT_PDF),
		pagesize=A4,
		rightMargin=1.6 * cm,
		leftMargin=1.6 * cm,
		topMargin=1.6 * cm,
		bottomMargin=1.6 * cm,
		title="Ek Belge: Kaynak Kodları ve Yazılım Mimarisi",
	)

	story = []

	story.append(Spacer(1, 5.5 * cm))
	story.append(
		Paragraph(
			"Akustik Spektroskopi ve Multimodal Görüntü İşleme ile Otonom Noktasal Müdahale Sistemi",
			styles["TitleBig"],
		)
	)
	story.append(Paragraph("Ek Belge: Kaynak Kodları ve Yazılım Mimarisi", styles["Subtitle"]))
	story.append(Spacer(1, 1.1 * cm))
	story.append(Paragraph("Tarih: 23 Nisan 2026", styles["BodyDark"]))
	story.append(PageBreak())

	story.append(Paragraph("Sistem Mimarisi Özeti", styles["HeadingDark"]))
	architecture_summary = (
		"Sistem, dört ana modül üzerinden boru hattı mantığıyla çalışır: `audio`, `vision`, `decision` ve `ui`. "
		"`audio_engine.py`, ses sinyalinden STFT tabanlı özellikler üretip zaman ekseninde güven skorları çıkarır; "
		"`vision_engine.py` ise görsel girdiden bitki stres metriklerini hesaplar. "
		"Bu iki çıktı `decision_logic.py` içinde birleştirilerek pompa tetikleme kararı üretilir. "
		"`main_ui.py`, tüm süreci Streamlit arayüzü üzerinden orkestre eder, kullanıcı girdisini alır ve sonuçları gerçek zamanlı sunar."
	)
	story.append(Paragraph(architecture_summary, styles["BodyDark"]))
	story.append(Spacer(1, 0.4 * cm))

	with tempfile.TemporaryDirectory(prefix="pdf_code_images_") as temp_dir:
		temp_dir_path = Path(temp_dir)
		for module in MODULES:
			file_name = module["file"]
			file_path = ROOT_DIR / file_name
			code = _safe_read(file_path)

			story.append(Paragraph("Modül Detayları", styles["HeadingDark"]))
			label_col_width = 3.2 * cm
			value_col_width = document.width - label_col_width
			data = [
				[Paragraph("Dosya Adı", styles["BodyDark"]), Paragraph(file_name, styles["BodyDark"])],
				[Paragraph("İşlev", styles["BodyDark"]), Paragraph(module["function"], styles["BodyDark"])],
			]
			table = Table(data, colWidths=[label_col_width, value_col_width])
			table.setStyle(
				TableStyle(
					[
						("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#0B1324")),
						("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#334155")),
						("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#334155")),
						("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#E2E8F0")),
						("FONTNAME", (0, 0), (0, -1), fonts["bold"]),
						("FONTNAME", (1, 0), (1, -1), fonts["regular"]),
						("FONTSIZE", (0, 0), (-1, -1), 10),
						("VALIGN", (0, 0), (-1, -1), "TOP"),
						("LEFTPADDING", (0, 0), (-1, -1), 8),
						("RIGHTPADDING", (0, 0), (-1, -1), 8),
						("TOPPADDING", (0, 0), (-1, -1), 6),
						("BOTTOMPADDING", (0, 0), (-1, -1), 6),
					]
				)
			)
			story.append(table)
			story.append(Spacer(1, 0.25 * cm))

			code_chunks = _chunk_code(code, lines_per_chunk=65)
			for chunk_idx, code_chunk in enumerate(code_chunks, start=1):
				if chunk_idx == 1:
					story.append(Paragraph("Kod Bloğu (Syntax Highlight)", styles["CodeCaption"]))
				else:
					story.append(PageBreak())
					story.append(Paragraph(f"Kod Bloğu Devam ({chunk_idx}/{len(code_chunks)})", styles["CodeCaption"]))

				image_path = temp_dir_path / f"{file_name}_{chunk_idx}.png"
				_render_code_to_image(code_chunk, image_path)

				img_reader = ImageReader(str(image_path))
				img_width, img_height = img_reader.getSize()
				max_width = document.width
				max_height = document.height - 1.8 * cm
				width_scale = max_width / float(img_width)
				height_scale = max_height / float(img_height)
				scale = min(width_scale, height_scale)
				final_width = float(img_width) * scale
				final_height = float(img_height) * scale
				code_image = Image(str(image_path), width=final_width, height=final_height)
				story.append(code_image)

			story.append(PageBreak())

		story.append(Paragraph("Kütüphane Listesi", styles["HeadingDark"]))
		library_items = _collect_libraries(ROOT_DIR / "requirements.txt")
		for item in library_items:
			story.append(Paragraph(f"• {item}", styles["BodyDark"]))

		document.build(story, onFirstPage=draw_page_background, onLaterPages=draw_page_background)

	return OUTPUT_PDF


if __name__ == "__main__":
	output = build_pdf()
	print(f"PDF oluşturuldu: {output}")
