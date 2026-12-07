"""Generate the ERI architecture figures with Python and Matplotlib.

Run: python System_Architecture_Source.py

The source is based on backend/services/{log,attack,relevance,correlation,
investigation}_service.py and their callers in backend/api and dashboard.
See data/ml/features.md for the feature count. The bundled relevance_model.joblib
contains a RandomForestClassifier. The predictor can load other trained models.
The filter retains candidates if the model cannot score them. SHAP runs during
relevance scoring when enabled. Its aggregate feeds the deterministic summary.
Timeline reconstruction uses graph-node IDs, correlated edges and relevance
scores, then supplies timeline evidence to the summary.
"""

from pathlib import Path

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Arc, Ellipse, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as DrawingPath
from matplotlib.transforms import Bbox


WIDTH, HEIGHT = 1920, 1080
OUTPUT = Path(__file__).resolve().parent
PROJECT = "Intelligent Post-Attack Information Filtering and Attack Analysis System"

COLOR = {
    "heading": "#142849", "text": "#202A36", "secondary": "#46576D",
    "flow": "#46576D", "service": "#634981",
    "neutral": "#F7F9FC", "neutral_line": "#9CAABD",
    "blue": "#EAF4FF", "blue_line": "#88A8CF",
    "orange": "#FFF2E5", "orange_card": "#FFFCF8", "orange_line": "#BE8855",
    "green": "#EDF7EF", "green_card": "#FAFEFA", "green_line": "#79A88A",
    "purple": "#F0EAF8", "purple_card": "#FCFAFF", "purple_line": "#A793BF",
    "white": "#FFFFFF",
}

MONO = {
    **dict.fromkeys(("heading", "text", "secondary", "flow", "service"), "#101010"),
    **dict.fromkeys(("neutral_line", "blue_line", "orange_line", "green_line", "purple_line"), "#505050"),
    "neutral": "#FBFBFB", "blue": "#F3F3F3", "orange": "#F5F5F5",
    "green": "#F5F5F5", "purple": "#EDEDED", "white": "#FFFFFF",
    **dict.fromkeys(("orange_card", "green_card", "purple_card"), "#FFFFFF"),
}


def draw(palette):
    figure = Figure(figsize=(WIDTH / 72, HEIGHT / 72), dpi=72, facecolor="white")
    FigureCanvasAgg(figure)
    ax = figure.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    ax.set_axis_off()

    def box(x, y, w, h, fill, outline, *, layer=3):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=palette[fill],
                               edgecolor=palette[outline], linewidth=1.45, zorder=layer))

    def label(x, y, value, *, size=21, bold=False, ink="text", align="center"):
        ax.text(x, y, value, fontsize=size, weight="bold" if bold else "normal",
                color=palette[ink], ha=align, va="center", linespacing=1.13,
                zorder=6)

    def arrowhead(tip, previous, ink):
        dx, dy = tip[0] - previous[0], tip[1] - previous[1]
        length = (dx * dx + dy * dy) ** 0.5
        ux, uy = dx / length, dy / length
        bx, by = tip[0] - 9 * ux, tip[1] - 9 * uy
        points = [tip, (bx - 4.5 * uy, by + 4.5 * ux), (bx + 4.5 * uy, by - 4.5 * ux)]
        ax.add_patch(Polygon(points, closed=True, facecolor=palette[ink],
                             edgecolor="none", zorder=5))

    def flow(*points, end=True, start=False, service=False):
        ink = "service" if service else "flow"
        xs, ys = zip(*points)
        ax.plot(xs, ys, color=palette[ink], linewidth=1.8,
                linestyle=(0, (5, 3)) if service else "-",
                solid_capstyle="butt", dash_capstyle="butt", zorder=4)
        if end:
            arrowhead(points[-1], points[-2], ink)
        if start:
            arrowhead(points[0], points[1], ink)

    def junction(x, y):
        ax.add_patch(Ellipse((x, y), 5.6, 5.6, facecolor=palette["flow"],
                             edgecolor="none", zorder=5))

    def module(x, y, w, h, name, fill, outline, *, detail=None, size=20):
        box(x, y, w, h, fill, outline)
        if detail:
            label(x + w / 2, y + h / 2 - 9, name, size=size, bold=True)
            label(x + w / 2, y + h / 2 + (19 if "\n" in name else 16),
                  detail, size=16, ink="secondary")
        else:
            label(x + w / 2, y + h / 2, name, size=size, bold=True)

    def area(x, y, w, h, name, fill, outline, *, detail=None):
        box(x, y, w, h, fill, outline, layer=1)
        label(x + 29, y + 30, name, size=24, bold=True, ink="heading", align="left")
        if detail:
            label(x + w - 25, y + 30, detail, size=17, ink="secondary", align="right")

    def database():
        x, y, w, h = 796, 321, 328, 66
        curve = 10
        control = curve / 3
        points = [
            (x, y + curve), (x, y - control), (x + w, y - control), (x + w, y + curve),
            (x + w, y + h - curve), (x + w, y + h + control), (x, y + h + control),
            (x, y + h - curve), (x, y + curve), (x, y + curve),
        ]
        codes = [DrawingPath.MOVETO, *([DrawingPath.CURVE4] * 3),
                 DrawingPath.LINETO, *([DrawingPath.CURVE4] * 3),
                 DrawingPath.LINETO, DrawingPath.CLOSEPOLY]
        ax.add_patch(PathPatch(DrawingPath(points, codes), facecolor=palette["neutral"],
                               edgecolor=palette["neutral_line"], linewidth=1.8, zorder=3))
        ax.add_patch(Arc((960, y + curve), w, 2 * curve, theta1=0, theta2=180,
                         linewidth=1.45, color=palette["neutral_line"], zorder=3))
        label(960, 356, "SQLite + SQLAlchemy", size=22, bold=True, ink="heading")
        label(960, 376, "database/", size=16, ink="secondary")

    label(45, 56, "ERI System Architecture", size=44, bold=True, ink="heading", align="left")
    label(46, 100, PROJECT, size=23, ink="secondary", align="left")
    flow((1482, 55), (1525, 55))
    label(1538, 55, "Data and evidence flow", size=17, ink="secondary", align="left")
    flow((1482, 86), (1525, 86), start=True, service=True)
    label(1538, 86, "API and service interaction", size=17, ink="secondary", align="left")
    ax.plot([45, 1875], [124, 124], color=palette["neutral_line"], linewidth=1.1)

    label(45, 166, "Input Data Sources", size=24, bold=True, ink="heading", align="left")
    label(45, 194, "Synthetic sample logs for the demo",
          size=17, ink="secondary", align="left")
    sources = (
        (390, "SSH Authentication Logs"),
        (903, "Firewall Logs"),
        (1416, "Web Server Logs"),
    )
    for x, name in sources:
        module(x, 148, 459, 52, name, "neutral", "neutral_line", size=21)
    flow((619.5, 200), (619.5, 216), (1645.5, 216), (1645.5, 200), end=False)
    flow((1132.5, 200), (1132.5, 216), end=False)
    flow((659, 216), (659, 239))
    for x in (659, 1132.5):
        junction(x, 216)

    label(45, 267, "Ingestion & Preprocessing", size=24, bold=True, ink="heading", align="left")
    module(390, 239, 538, 61, "Log Ingestion and Parsers", "blue", "blue_line",
           detail="preprocessing/parsers/")
    module(1010, 239, 550, 61, "Log Normalization", "blue", "blue_line",
           detail="preprocessing/normalizer.py")
    flow((928, 269.5), (1010, 269.5))
    flow((1285, 300), (1285, 312), (960, 312), (960, 321))
    label(1320, 311, "Store normalized events", size=17, ink="secondary", align="left")
    database()

    # The shared store supplies the same normalized event stream to both services.
    flow((960, 387), (960, 404), (62, 404), (62, 500), (149, 500), (149, 521))
    flow((658, 404), (658, 472), (807, 472), (807, 486))
    flow((149, 500), (479, 500), (479, 521))
    flow((314, 500), (314, 521))
    for x, y in ((658, 404), (149, 500), (314, 500)):
        junction(x, y)
    label(319, 390, "Read normalized security events", size=18, ink="secondary")

    area(45, 419, 538, 369, "Part 1  Rule-Based Detection Engine", "orange", "orange_line")
    label(74, 473, "detection/", size=17, ink="secondary", align="left")
    area(642, 419, 1233, 369, "Part 2  Intelligent Post-Attack Investigation Pipeline",
         "green", "green_line")

    for x, name in (
        (71, "SSH Brute-Force\nDetection"),
        (236, "Port Scan\nDetection"),
        (401, "Suspicious Web\nRequest\nDetection"),
    ):
        module(x, 521, 156, 98, name, "orange_card", "orange_line", size=18)
    flow((149, 619), (149, 649), (479, 649), (479, 619), end=False)
    flow((314, 619), (314, 682))
    junction(314, 649)
    module(139, 682, 350, 70, "Detected Security Incidents", "orange_card", "orange_line",
           detail="Persisted in SQLite", size=21)
    flow((489, 717), (613, 717), (613, 520), (674, 520))

    # The main investigation path folds at the right margin. SHAP is an
    # optional scoring-time branch whose aggregate is available to the summary.
    for x, name, detail in (
        (674, "Candidate Event\nRetrieval", "relevance/"),
        (971, "43-Feature Pairwise\nExtraction", None),
        (1268, "ML Relevance\nClassification", "Random Forest"),
        (1565, "Threshold-Based\nInformation Filtering", None),
    ):
        module(x, 486, 266, 68, name, "green_card", "green_line", detail=detail)
    for x in (940, 1237, 1534):
        flow((x, 520), (x + 31, 520))
    module(1268, 581, 266, 57, "SHAP Explainability", "green_card", "green_line",
           detail="explainability/  ·  optional", size=19)
    flow((1401, 554), (1401, 581))
    flow((1401, 638), (1401, 657), (807, 657), (807, 682))
    label(1102, 646, "Aggregate feature attributions", size=16, ink="secondary")
    flow((1698, 554), (1698, 682))

    for x, name, detail in (
        (1565, "Weighted Event\nCorrelation", "correlation/"),
        (1268, "Attack Graph Generation", None),
        (971, "Chronological Timeline\nReconstruction", "timeline/"),
        (674, "Deterministic Incident\nSummary", "summarization/"),
    ):
        module(x, 682, 266, 70, name, "green_card", "green_line", detail=detail)
    for x in (1565, 1268, 971):
        flow((x, 717), (x - 31, 717))

    area(45, 841, 1830, 70, "FastAPI Backend", "purple", "purple_line",
         detail="backend/api/")
    label(960, 875, "Log uploads, detection requests and investigation results", size=20)
    flow((314, 841), (314, 788), start=True, service=True)
    label(331, 815, "Run detection / return incidents", size=18, ink="secondary", align="left")
    flow((1123, 841), (1123, 788), start=True, service=True)
    label(1140, 815, "Run investigation / return evidence", size=18, ink="secondary", align="left")
    flow((45, 876), (25, 876), (25, 224), (422, 224), (422, 239), service=True)
    label(386, 214, "Upload endpoint", size=17, ink="secondary", align="right")
    flow((1875, 876), (1895, 876), (1895, 364), (1124, 364), start=True, service=True)
    label(1510, 351, "Read records and persist results via services", size=18, ink="secondary")

    flow((960, 951), (960, 911), start=True, service=True)
    label(977, 931, "HTTP requests and responses", size=17, ink="secondary", align="left")
    area(45, 951, 1830, 102, "Streamlit Dashboard", "purple", "purple_line", detail="dashboard/")
    for x, w, name in (
        (74, 169, "Log Upload"),
        (255, 303, "Attack Detection Results"),
        (570, 247, "Relevant Events"),
        (829, 219, "Attack Graph"),
        (1060, 234, "Attack Timeline"),
        (1306, 278, "SHAP Explanations"),
        (1596, 250, "Incident Summary"),
    ):
        module(x, 1000, w, 39, name, "purple_card", "purple_line", size=19)

    return figure


def main():
    mpl.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "svg.fonttype": "none",
                         "svg.hashsalt": "eri-system-architecture"})
    figure = draw(COLOR)
    vector = OUTPUT / "System_Architecture.svg"
    figure.savefig(vector, metadata={
        "Title": "ERI System Architecture",
        "Description": PROJECT,
        "Date": None,
    })
    svg = vector.read_text(encoding="utf-8")
    svg = svg.replace('width="1920pt" height="1080pt"', 'width="1920" height="1080"', 1)
    vector.write_text(svg, encoding="utf-8")
    figure.savefig(OUTPUT / "System_Architecture_PPT.png", dpi=144)
    # The cropped figure's print resolution sets its natural width to 6.2 inches.
    report_crop = Bbox.from_extents(12 / 72, 18 / 72, 1908 / 72, 1059 / 72)
    figure.savefig(OUTPUT / "System_Architecture_Report.png", dpi=120,
                   bbox_inches=report_crop, pil_kwargs={"dpi": (510, 510)})
    draw(MONO).savefig(OUTPUT / "System_Architecture_Monochrome.png", dpi=144)


if __name__ == "__main__":
    main()
