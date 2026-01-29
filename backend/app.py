from flask import Flask, render_template, request, redirect, url_for, send_from_directory, send_file
import os
import json
from io import BytesIO
import pandas as pd

from detector import detect_image_and_check_buslane, detect_video_and_check_buslane

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TEMPLATES_DIR = os.path.join(BASE_DIR, "frontend", "templates")
STATIC_DIR = os.path.join(BASE_DIR, "frontend", "static")

app = Flask(__name__, template_folder=TEMPLATES_DIR, static_folder=STATIC_DIR)
UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}
HISTORY_PATH = os.path.join(os.path.dirname(__file__), "history.json")


def _ext(name: str) -> str:
    return os.path.splitext(name)[1].lower()


def _load_history():
    if not os.path.exists(HISTORY_PATH):
        return []
    try:
        with open(HISTORY_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def _history_rows():
    rows = []
    for item in _load_history():
        stats = item.get("stats", {})
        rows.append({
            "timestamp": item.get("timestamp", ""),
            "file": item.get("image", ""),
            "total_motorcycles": stats.get("total_motorcycles", ""),
            "in_buslane": stats.get("in_buslane", ""),
            "violation": "??" if stats.get("violation") else "???",
            "total_frames": stats.get("total_frames", ""),
        })
    return rows


@app.route("/static/<path:filename>")
def static_files(filename):
    return send_from_directory(STATIC_DIR, filename, conditional=True)


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/save_polygon", methods=["POST"])
def save_polygon():
    polygon_json = request.form.get("polygon_json", "").strip()
    if not polygon_json:
        return render_template("index.html", error="Нет полигона полосы.")
    try:
        polygon = json.loads(polygon_json)
        polygon = [(int(p[0]), int(p[1])) for p in polygon if isinstance(p, (list, tuple)) and len(p) == 2]
        if len(polygon) < 3:
            return render_template("index.html", error="Для построения полигона полосы общественного транспорта требуется минимум 3 точки.")
    except Exception:
        return render_template("index.html", error="Возникла ошибка.")

    roi_path = os.path.join(os.path.dirname(__file__), "roi_config.py")
    lines = [
        "# ?????? ??? ????????? ?? ?????????",
        "BUS_LANE_POLYGON = [",
    ]
    for x, y in polygon:
        lines.append(f"    ({x}, {y}),")
    lines.append("]")
    with open(roi_path, "w", encoding="utf-8") as f:
        f.writelines(lines)

    return render_template("index.html", info="Ошибка загрузки")


def _load_history():
    history_path = os.path.join(os.path.dirname(__file__), "history.json")
    if not os.path.exists(history_path):
        return []
    try:
        with open(history_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


@app.route("/export/history.json", methods=["GET"])
def export_history_json():
    data = _load_history()
    payload = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
    return send_file(BytesIO(payload), mimetype="application/json", as_attachment=True, download_name="history.json")


@app.route("/export/history.xlsx", methods=["GET"])
def export_history_xlsx():
    data = _load_history()
    rows = []
    for item in data:
        row = {
            "timestamp": item.get("timestamp"),
            "image": item.get("image"),
        }
        stats = item.get("stats", {})
        for k, v in stats.items():
            if isinstance(v, (dict, list)):
                continue
            row[k] = v
        rows.append(row)

    df = pd.DataFrame(rows)
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="history")
        ws = writer.sheets["history"]
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        widths = {"A": 22, "B": 28, "C": 18, "D": 14, "E": 12, "F": 14}
        for col, w in widths.items():
            ws.column_dimensions[col].width = w
        from openpyxl.styles import Font, PatternFill, Alignment
        header_fill = PatternFill("solid", fgColor="1F4E78")
        header_font = Font(color="FFFFFF", bold=True)
        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center")
    buf.seek(0)
    return send_file(buf, mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                     as_attachment=True, download_name="history.xlsx")


@app.route("/export/history.pdf", methods=["GET"])
def export_history_pdf():
    rows = _history_rows()
    try:
        from reportlab.lib.pagesizes import A4, landscape   
        from reportlab.lib import colors
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
    except Exception:
        return render_template("index.html", error="??? PDF ????? ????? reportlab. ??????????: pip install reportlab")

    font_name = "Helvetica"
    for path in [r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\arialuni.ttf", r"C:\Windows\Fonts\DejaVuSans.ttf"]:
        if os.path.exists(path):
            try:
                pdfmetrics.registerFont(TTFont("ReportFont", path))
                font_name = "ReportFont"
                break
            except Exception:
                pass

    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=landscape((842, 595)), rightMargin=10, leftMargin=10, topMargin=30, bottomMargin=18)
    styles = getSampleStyleSheet()
    title_style = styles["Title"]
    title_style.fontName = font_name
    subtitle_style = styles["Normal"]
    subtitle_style.fontName = font_name
    title = Paragraph("История обнаружения", title_style)
    subtitle = Paragraph("Отчет: история обнаружения мотоциклов в полосе", subtitle_style)

    table_data = [["Дата", "Файл", "Мотоциклы", "Мотоциклов вполосе", "Кадры"]]
    for r in rows:
        table_data.append([r["timestamp"], r["file"], r["total_motorcycles"], r["in_buslane"],r["total_frames"]])

    table = Table(table_data, repeatRows=1, colWidths=[180, 300, 80, 80, 80, 80])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F4E78")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, -1), font_name),
        ("FONTSIZE", (0, 0), (-1, 0), 10),
        ("FONTSIZE", (0, 1), (-1, -1), 9),
        ("ALIGN", (2, 1), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.lightgrey]),
    ]))

    story = [title, Spacer(1, 6), subtitle, Spacer(1, 12), table]
    doc.build(story)
    buf.seek(0)
    return send_file(buf, mimetype="application/pdf", as_attachment=True, download_name="history.pdf")


@app.route("/detect", methods=["POST"])
def detect():
    stream_url = request.form.get("stream_url", "").strip()
    if stream_url:
        return render_template("index.html", error="Ошибка загрузки")

    polygon = None
    polygon_json = request.form.get("polygon_json", "").strip()
    if polygon_json:
        try:
            polygon = json.loads(polygon_json)
            polygon = [(int(p[0]), int(p[1])) for p in polygon if isinstance(p, (list, tuple)) and len(p) == 2]
            if len(polygon) < 3:
                polygon = None
        except Exception:
            polygon = None

    image_name = request.form.get("image_name", "").strip()
    if ("file" not in request.files or request.files.get("file").filename == "") and image_name:
        safe_name = os.path.basename(image_name)
        saved_path = os.path.join(UPLOAD_FOLDER, safe_name)
        if not os.path.exists(saved_path):
            return render_template("index.html", error="ошибка загрузки")
        file = None
    else:
        if "file" not in request.files:
            return redirect(url_for("index"))
        file = request.files["file"]
        if file.filename == "":
            return redirect(url_for("index"))
        saved_path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(saved_path)

    ext = _ext(saved_path)
    if ext not in IMAGE_EXTS and ext not in VIDEO_EXTS:
        return render_template("index.html", error="Не получилось загрузить изображение или видео")

    try:
        if ext in IMAGE_EXTS:
            out_name = "result.jpg"
            out_path = os.path.join(STATIC_DIR, out_name)
            _out_path, stats = detect_image_and_check_buslane(saved_path, out_path=out_path, polygon=polygon)
            return render_template("index.html", result_image=f"/static/{out_name}", stats=stats)

        out_name = "result.mp4"
        out_path = os.path.join(STATIC_DIR, out_name)
        _out_path, stats = detect_video_and_check_buslane(saved_path, out_path=out_path, polygon=polygon)
        return render_template("index.html", result_video=f"/static/{out_name}", stats=stats)
    except Exception as exc:
        return render_template("index.html", error=f"Ошибка: {exc}")


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000, use_reloader=False)
