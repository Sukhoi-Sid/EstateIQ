"""Build the editable academic report from verified project artifacts."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIRECTORY = PROJECT_ROOT / "src"
if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

from house_price_prediction.data import load_ames_housing  # noqa: E402

EXPECTED_ARFF_MD5 = "d5ca59f8d02b1b1c127034392c0f995f"
REPORT_PATH = PROJECT_ROOT / "reports" / "final_project_report.docx"
FIGURES_DIRECTORY = PROJECT_ROOT / "reports" / "figures"
RESULTS_DIRECTORY = PROJECT_ROOT / "reports" / "results"

NAVY = "17324D"
TEAL = "147D78"
PALE_BLUE = "EAF1F6"
PALE_TEAL = "E8F4F2"
MID_GREY = "596675"

SECTIONS = [
    "Cover Page",
    "Certificate Page Placeholder",
    "Declaration",
    "Acknowledgement",
    "Abstract",
    "Table of Contents",
    "Introduction",
    "Problem Statement",
    "Project Objectives",
    "Scope of the Project",
    "Literature Review / Background",
    "Dataset Description",
    "Software and Hardware Requirements",
    "System Architecture",
    "Methodology",
    "Exploratory Data Analysis",
    "Data Preprocessing",
    "Feature Engineering",
    "Regression Algorithms",
    "Model Training and Optimization",
    "Evaluation Metrics",
    "Experimental Results",
    "Graphs and Visualizations",
    "Application Implementation",
    "Testing",
    "Results and Discussion",
    "Limitations",
    "Future Scope",
    "Conclusion",
    "References",
]


def load_verified_artifacts() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], pd.DataFrame]:
    """Load project data and reports, rejecting missing or mismatched evidence."""
    data_path = PROJECT_ROOT / "data" / "raw" / "house_prices.arff"
    if not data_path.is_file():
        raise FileNotFoundError(f"Verified Ames data is missing: {data_path}")
    checksum = hashlib.md5(data_path.read_bytes(), usedforsecurity=False).hexdigest()
    if checksum != EXPECTED_ARFF_MD5:
        raise ValueError(f"Unexpected ARFF checksum: {checksum}")

    frame = load_ames_housing(data_path)
    comparison = pd.read_csv(RESULTS_DIRECTORY / "model_comparison.csv")
    evaluation = json.loads(
        (RESULTS_DIRECTORY / "final_evaluation.json").read_text(encoding="utf-8")
    )
    importance = pd.read_csv(RESULTS_DIRECTORY / "feature_importance.csv")

    if len(frame) != evaluation["dataset"]["rows"]:
        raise ValueError("Dataset row count differs from the saved evaluation report.")
    if len(comparison) != 8:
        raise ValueError("Expected the eight measured Phase 4 model results.")
    if evaluation["final_holdout_evaluation"]["status"] != "unavailable":
        raise ValueError("Unexpected final-holdout status; review report wording.")
    return frame, comparison, evaluation, importance


def save_eda_figure(frame: pd.DataFrame) -> Path:
    """Create two exploratory plots directly from the verified labeled records."""
    destination = FIGURES_DIRECTORY / "dataset_eda.png"
    missing = frame.isna().sum().sort_values(ascending=False)
    missing = missing[missing > 0].head(12).sort_values()

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.7))
    axes[0].hist(frame["SalePrice"], bins=35, color="#4472C4", alpha=0.88)
    axes[0].axvline(
        frame["SalePrice"].median(),
        color="#D97925",
        linestyle="--",
        label=f"Median: ${frame['SalePrice'].median():,.0f}",
    )
    axes[0].set(
        title="SalePrice distribution",
        xlabel="SalePrice (USD)",
        ylabel="Number of homes",
    )
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", alpha=0.2)

    axes[1].barh(missing.index, missing.values, color="#16877F")
    axes[1].set(
        title="Columns with most missing entries",
        xlabel="Missing rows",
        ylabel="Ames feature",
    )
    axes[1].grid(axis="x", alpha=0.2)
    figure.suptitle("Exploratory view of the labeled Ames training data", color=f"#{NAVY}")
    figure.tight_layout()
    figure.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return destination


def save_architecture_figure() -> Path:
    """Draw the data/model/application flow implemented by this project."""
    destination = FIGURES_DIRECTORY / "system_architecture.png"
    figure, axis = plt.subplots(figsize=(11, 6.2))
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.axis("off")

    nodes = [
        (0.50, 0.88, "Ames labeled training data\nOpenML 42165 / Kaggle training mirror"),
        (0.50, 0.70, "Target separation + seeded split / CV"),
        (0.50, 0.52, "Fold-fitted feature engineering + preprocessing"),
        (0.50, 0.34, "Log-target regression\nlog1p fit → expm1 price prediction"),
        (0.50, 0.16, "Joblib pipeline → Streamlit property form and estimate"),
    ]
    for x, y, label in nodes:
        box = plt.Rectangle(
            (x - 0.32, y - 0.055),
            0.64,
            0.11,
            facecolor=f"#{PALE_BLUE}",
            edgecolor=f"#{TEAL}",
            linewidth=1.6,
            joinstyle="round",
        )
        axis.add_patch(box)
        axis.text(x, y, label, ha="center", va="center", fontsize=10, color=f"#{NAVY}")
    for index in range(len(nodes) - 1):
        x, y, _ = nodes[index]
        next_x, next_y, _ = nodes[index + 1]
        axis.annotate(
            "",
            xy=(next_x, next_y + 0.065),
            xytext=(x, y - 0.065),
            arrowprops={"arrowstyle": "->", "color": f"#{TEAL}", "lw": 1.6},
        )
    axis.set_title("Implemented project workflow", fontsize=15, color=f"#{NAVY}", pad=12)
    figure.tight_layout()
    figure.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return destination


def shade_cell(cell: Any, color: str) -> None:
    properties = cell._tc.get_or_add_tcPr()
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), color)
    properties.append(shading)


def add_page_number(paragraph: Any) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run("Page ")
    run.font.size = Pt(8)
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    paragraph._p.append(field)


def add_toc_field(paragraph: Any) -> None:
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instruction = OxmlElement("w:instrText")
    instruction.set(qn("xml:space"), "preserve")
    instruction.text = ' TOC \\o "1-1" \\h \\z \\u '
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    placeholder = OxmlElement("w:t")
    placeholder.text = "Open in Word and update the field to populate this table of contents."
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(begin)
    run._r.append(instruction)
    run._r.append(separate)
    run._r.append(placeholder)
    run._r.append(end)


def add_table(
    document: Document,
    headers: list[str],
    rows: list[list[Any]],
    *,
    font_size: float = 8.5,
) -> Any:
    table = document.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    table.autofit = True
    for cell, heading in zip(table.rows[0].cells, headers, strict=True):
        cell.text = str(heading)
        shade_cell(cell, NAVY)
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        for paragraph in cell.paragraphs:
            for run in paragraph.runs:
                run.bold = True
                run.font.color.rgb = RGBColor(255, 255, 255)
                run.font.size = Pt(font_size)
    for row_index, values in enumerate(rows):
        cells = table.add_row().cells
        for cell, value in zip(cells, values, strict=True):
            cell.text = str(value)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            if row_index % 2 == 1:
                shade_cell(cell, "F2F6F8")
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_after = Pt(1)
                for run in paragraph.runs:
                    run.font.size = Pt(font_size)
    document.add_paragraph().paragraph_format.space_after = Pt(2)
    return table


def add_paragraph(document: Document, text: str, *, italic: bool = False) -> Any:
    paragraph = document.add_paragraph()
    paragraph.paragraph_format.space_after = Pt(6)
    paragraph.paragraph_format.line_spacing = 1.08
    run = paragraph.add_run(text)
    run.italic = italic
    return paragraph


def add_bullets(document: Document, entries: list[str]) -> None:
    for text in entries:
        paragraph = document.add_paragraph(style="List Bullet")
        paragraph.paragraph_format.space_after = Pt(3)
        paragraph.add_run(text)


def add_figure(document: Document, path: Path, caption: str, width: float = 6.25) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required report figure is missing: {path}")
    with Image.open(path) as image:
        image.verify()
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.add_run().add_picture(str(path), width=Inches(width))
    caption_paragraph = document.add_paragraph()
    caption_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption_paragraph.paragraph_format.space_after = Pt(8)
    run = caption_paragraph.add_run(caption)
    run.italic = True
    run.font.size = Pt(8.5)
    run.font.color.rgb = RGBColor.from_string(MID_GREY)


def add_section(document: Document, number: int, title: str, *, page_break: bool = False) -> None:
    if page_break:
        document.add_page_break()
    heading = document.add_heading(f"{number}. {title}", level=1)
    heading.paragraph_format.keep_with_next = True


def money(value: float) -> str:
    return f"${value:,.2f}"


def build_document() -> Path:
    frame, comparison, evaluation, importance = load_verified_artifacts()
    eda_figure = save_eda_figure(frame)
    architecture_figure = save_architecture_figure()
    report = Document()
    section = report.sections[0]
    section.top_margin = Inches(0.72)
    section.bottom_margin = Inches(0.7)
    section.left_margin = Inches(0.8)
    section.right_margin = Inches(0.8)
    section.header_distance = Inches(0.32)
    section.footer_distance = Inches(0.32)

    styles = report.styles
    styles["Normal"].font.name = "Aptos"
    styles["Normal"].font.size = Pt(10)
    styles["Normal"].font.color.rgb = RGBColor.from_string(NAVY)
    for style_name, size, color in (
        ("Title", 25, NAVY),
        ("Heading 1", 16, NAVY),
        ("Heading 2", 12, TEAL),
        ("Heading 3", 10, NAVY),
    ):
        style = styles[style_name]
        style.font.name = "Aptos Display"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor.from_string(color)
    styles["Heading 1"].paragraph_format.space_before = Pt(8)
    styles["Heading 1"].paragraph_format.space_after = Pt(6)

    header = section.header.paragraphs[0]
    header.text = "INTERNSHIP PROJECT REPORT  |  HOUSE PRICE PREDICTION"
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    for run in header.runs:
        run.font.size = Pt(8)
        run.font.color.rgb = RGBColor.from_string(MID_GREY)
    add_page_number(section.footer.paragraphs[0])

    settings = report.settings.element
    update_fields = OxmlElement("w:updateFields")
    update_fields.set(qn("w:val"), "true")
    settings.append(update_fields)

    # 1. Cover Page
    add_section(report, 1, "Cover Page")
    report.add_paragraph()
    title = report.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_before = Pt(36)
    run = title.add_run("PREDICTING HOUSE PRICES\nUSING ADVANCED REGRESSION TECHNIQUES")
    run.bold = True
    run.font.name = "Aptos Display"
    run.font.size = Pt(23)
    run.font.color.rgb = RGBColor.from_string(NAVY)
    subtitle = report.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = subtitle.add_run("Internship Project Report")
    run.font.size = Pt(16)
    run.font.color.rgb = RGBColor.from_string(TEAL)
    report.add_paragraph()
    for label, value in [
        ("Student / Author", "[To be completed by the author]"),
        ("Institution", "[To be completed by the author]"),
        ("Programme / Department", "[To be completed by the author]"),
        ("Internship organization", "[To be completed by the author, if applicable]"),
        ("Supervisor", "[To be completed only after confirmation]"),
        ("Submission date", "[To be completed by the author]"),
    ]:
        paragraph = report.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.add_run(f"{label}: ").bold = True
        paragraph.add_run(value)
    note = report.add_paragraph()
    note.alignment = WD_ALIGN_PARAGRAPH.CENTER
    note.paragraph_format.space_before = Pt(20)
    run = note.add_run(
        "Project evidence and results are reported as recorded in the accompanying code and artifacts."
    )
    run.italic = True
    run.font.color.rgb = RGBColor.from_string(MID_GREY)

    # 2. Certificate placeholder
    report.add_page_break()
    add_section(report, 2, "Certificate Page Placeholder")
    add_paragraph(
        report,
        "PLACEHOLDER — this is not an issued certificate. It has not been approved, signed, "
        "or attributed to any institution, supervisor, or organization.",
        italic=True,
    )
    add_paragraph(
        report,
        "If a formal certificate is required, the authorized institution or internship "
        "organization must replace this page using its approved wording and obtain all "
        "required approvals. Do not treat this placeholder as certification.",
    )
    add_table(
        report,
        ["Field", "Authorized completion"],
        [
            ["Institution / organization", "[To be completed by authorized issuer]"],
            ["Student name / project period", "[To be completed and verified]"],
            ["Supervisor / authorized signatory", "[To be completed by authorized issuer]"],
            ["Issue date / official seal", "[To be completed by authorized issuer]"],
        ],
    )

    # 3. Declaration
    report.add_page_break()
    add_section(report, 3, "Declaration")
    add_paragraph(
        report,
        "Author declaration template: I, [author name], confirm that I have reviewed this "
        "report and that its claims are supported by the project files and cited sources. "
        "I have not represented validation or cross-validation results as final test "
        "performance, and I have not used the unlabeled Kaggle competition test file to "
        "calculate accuracy. Any institutional declaration wording must be reviewed and "
        "adapted by the submitting author before signing.",
    )
    add_table(
        report,
        ["Author name", "Signature", "Date"],
        [["[To be completed]", "[To be completed by author]", "[To be completed]"]],
    )

    # 4. Acknowledgement
    report.add_page_break()
    add_section(report, 4, "Acknowledgement")
    add_paragraph(
        report,
        "The project acknowledges the authors and maintainers of the Ames Housing data, "
        "the Kaggle competition data page, the OpenML dataset record, and the open-source "
        "Python libraries used to implement and evaluate the workflow. No supervisor, "
        "institution, or internship organization is named here because those details were "
        "not provided for this report.",
    )

    # 5. Abstract
    report.add_page_break()
    add_section(report, 5, "Abstract")
    cv = evaluation["tuned_cross_validation"]["metrics_on_out_of_fold_predictions"]
    selection = evaluation["model_selection"]
    tuning = evaluation["baseline_comparison"]
    add_paragraph(
        report,
        "This project implements an end-to-end house-price prediction workflow for the "
        "Ames Housing competition data. The verified source contains 1,460 labeled homes, "
        "80 candidate predictors, and the SalePrice target. A scikit-learn pipeline "
        "combines Ames-specific feature engineering, train-fitted missing-value handling, "
        "one-hot encoding, selected log transforms for skewed predictors, numeric scaling, "
        "and regression in log-price space with predictions returned to the original "
        "price scale. Eight baseline regressors were compared. A later randomized search "
        "evaluated six candidates and selected "
        f"{selection['selected_model']} using the lowest mean three-fold CV RMSE. The "
        f"selected model's out-of-fold development diagnostics were MAE "
        f"{money(cv['mae'])}, RMSE {money(cv['rmse'])}, R² {cv['r2']:.4f}, and RMSLE "
        f"{cv['rmsle']:.4f}. These are not final test metrics: all labeled rows had "
        "already participated in earlier model fitting, CV, or model selection, and no "
        "untouched labeled holdout remains. Kaggle test labels were unavailable and "
        "Kaggle test.csv was not used. The project includes a reusable serialized "
        "pipeline, diagnostic figures, a Streamlit interface, and automated tests.",
    )
    add_paragraph(
        report,
        "Keywords: Ames Housing; regression; data preprocessing; cross-validation; "
        "feature engineering; Streamlit.",
        italic=True,
    )

    # 6. Table of Contents
    report.add_page_break()
    add_section(report, 6, "Table of Contents")
    add_paragraph(
        report,
        "The table is a Word field. If it is not populated automatically, right-click "
        "inside it and select Update Field, then Update entire table.",
        italic=True,
    )
    add_toc_field(report.add_paragraph())

    # 7. Introduction
    report.add_page_break()
    add_section(report, 7, "Introduction")
    add_paragraph(
        report,
        "Residential sale prices depend on interacting physical, locational, and "
        "transaction attributes. This project uses the Ames, Iowa housing records to "
        "build a supervised regression workflow that estimates SalePrice from property "
        "features. The source schema contains numeric and categorical fields, with "
        "substantial missingness in features where a missing value may mean a structure "
        "is absent rather than unknown [1, 2].",
    )
    add_paragraph(
        report,
        "The work emphasizes reproducible preprocessing and honest evaluation as much "
        "as estimator choice. The complete fitted pipeline is reused by a local "
        "Streamlit application. The report distinguishes the Phase 4 validation "
        "comparison from the later Phase 5 cross-validation diagnostics and does not "
        "claim an independent final accuracy score.",
    )

    # 8. Problem Statement
    add_section(report, 8, "Problem Statement")
    add_paragraph(
        report,
        "Given historical labeled sales with mixed property attributes, estimate the "
        "sale price of a home while handling incomplete records, structural absences, "
        "nonlinear relationships, and unseen categorical levels. The engineering "
        "problem also requires that preprocessing be fitted within each training fold, "
        "that evaluation metrics be reported in price units where applicable, and that "
        "an end-user prediction use the same transformations as model development.",
    )
    add_paragraph(
        report,
        "A key evaluation constraint is that the labeled rows were reused across the "
        "baseline and tuning phases. Accordingly, the available numbers describe "
        "development validation or CV and cannot be presented as an untouched final "
        "test score.",
    )

    # 9. Project Objectives
    add_section(report, 9, "Project Objectives")
    add_bullets(
        report,
        [
            "Use authentic Ames Housing records and preserve dataset provenance.",
            "Build reusable, leakage-aware preprocessing and feature-engineering steps.",
            "Compare linear, regularized, tree, and boosting regressors with reproducible splits.",
            "Measure MAE, RMSE, R², and RMSLE rather than a classification-style accuracy percentage.",
            "Tune promising candidates by cross-validation and save the selected full pipeline.",
            "Analyze residuals and permutation importance while disclosing their evaluation limitations.",
            "Provide a local prediction interface with input validation and session history.",
        ],
    )

    # 10. Scope
    add_section(report, 10, "Scope of the Project")
    add_paragraph(
        report,
        "The implemented scope includes labeled-data loading from a checksum-verified "
        "OpenML record, an Ames schema-aware preprocessing pipeline, baseline model "
        "comparison, randomized hyperparameter search, diagnostic reporting, a serialized "
        "model, a Streamlit application, and automated tests. The project does not use "
        "Kaggle test.csv for scoring, does not submit predictions to Kaggle, does not "
        "deploy online, and does not provide an official appraisal or current-market "
        "valuation.",
    )
    add_paragraph(
        report,
        "The final holdout evaluation is explicitly unavailable. Establishing one "
        "requires a new independent labeled dataset or a newly designed experiment "
        "before model selection.",
    )

    # 11. Literature Review / Background
    add_section(report, 11, "Literature Review / Background")
    add_paragraph(
        report,
        "De Cock introduced the Ames, Iowa housing data as an instructional regression "
        "dataset, documenting a rich set of property descriptors and sale outcomes [1]. "
        "The Kaggle competition repackages a labeled training subset for prediction "
        "practice and provides a separate competition test file without SalePrice labels "
        "[2]. This project uses the competition-style labeled subset mirrored in OpenML "
        "record 42165 [3].",
    )
    add_paragraph(
        report,
        "Linear regression provides a transparent baseline, while Ridge, Lasso, and "
        "ElasticNet add coefficient regularization. Decision trees partition feature "
        "space; random forests aggregate randomized trees [5]; gradient boosting builds "
        "an additive model by sequentially reducing loss [4]. These families have "
        "different bias, variance, and interpretability characteristics, so their "
        "measured performance—not model complexity alone—motivates selection.",
    )
    add_paragraph(
        report,
        "Scikit-learn Pipeline and ColumnTransformer make preprocessing and estimation "
        "composable, allowing fold-local fitting during cross-validation [6]. The "
        "project follows this approach so imputers, category vocabularies, scaling "
        "statistics, and skew-feature selection are learned from each training partition.",
    )

    # 12. Dataset Description
    add_section(report, 12, "Dataset Description")
    rows = [
        ["Source file", "data/raw/house_prices.arff"],
        ["Dataset record", "OpenML 42165; checksum-verified Kaggle training mirror"],
        ["MD5 checksum", EXPECTED_ARFF_MD5],
        ["Labeled homes", f"{len(frame):,}"],
        ["Total columns including target", f"{len(frame.columns):,}"],
        ["Predictors", f"{len(frame.columns) - 1:,}"],
        ["Target", "SalePrice (USD, positive numeric values)"],
        ["Categorical predictors", f"{len(frame.select_dtypes(include=['object', 'category', 'string']).columns):,}"],
        ["Numeric predictors", f"{len(frame.select_dtypes(include='number').columns) - 1:,}"],
        ["Missing cells", f"{int(frame.isna().sum().sum()):,}"],
        ["Duplicate rows", f"{int(frame.duplicated().sum()):,}"],
        ["SalePrice missing values", f"{int(frame['SalePrice'].isna().sum()):,}"],
    ]
    add_table(report, ["Dataset property", "Observed value"], rows)
    target = frame["SalePrice"]
    add_table(
        report,
        ["SalePrice statistic", "Observed value (USD)"],
        [
            ["Mean", money(target.mean())],
            ["Standard deviation", money(target.std())],
            ["Minimum", money(target.min())],
            ["25th percentile", money(target.quantile(0.25))],
            ["Median", money(target.median())],
            ["75th percentile", money(target.quantile(0.75))],
            ["Maximum", money(target.max())],
            ["Skewness", f"{target.skew():.3f}"],
        ],
    )
    top_missing = frame.isna().sum().sort_values(ascending=False).head(8)
    add_table(
        report,
        ["Feature", "Missing rows"],
        [[name, f"{int(count):,}"] for name, count in top_missing.items()],
    )
    add_paragraph(
        report,
        "The project trained from the checksum-matched OpenML mirror because local "
        "Kaggle train.csv/test.csv files were not present in the inspected project "
        "directory. The mirror supplies the labeled training records only; the "
        "competition test file was not loaded. The count of missing cells is not a "
        "count of missing homes, and some missing category entries encode structural "
        "absence (for example, no garage).",
    )

    # 13. Software and Hardware Requirements
    add_section(report, 13, "Software and Hardware Requirements")
    add_table(
        report,
        ["Component", "Observed / used version or status"],
        [
            ["Operating system", "Windows x64 (project execution environment)"],
            ["Python", "3.12.10"],
            ["Pandas", "3.1.2"],
            ["NumPy", "2.6.0"],
            ["Scikit-learn", "1.7.2"],
            ["Matplotlib", "3.11.2"],
            ["Streamlit", "1.69.0"],
            ["Joblib", "Used for model serialization; exact installed version not recorded here"],
            ["Hardware", "CPU, RAM, and GPU model were not recorded; no GPU code path is configured"],
        ],
    )
    add_paragraph(
        report,
        "The listed versions are the versions observed in the project virtual "
        "environment during verification, not minimum hardware guarantees. Because "
        "CPU/RAM/GPU specifications were not captured, no benchmark or specific "
        "hardware claim is made. Dependency ranges are maintained in requirements.txt.",
    )

    # 14. System Architecture
    add_section(report, 14, "System Architecture")
    add_paragraph(
        report,
        "The training workflow passes raw predictors through a fitted feature "
        "engineering and column transformation pipeline before a log-target regressor. "
        "The serialized object contains preprocessing and estimator state together. "
        "At prediction time the Streamlit application assembles the expected raw "
        "feature row, validates user-supplied values, loads the saved pipeline, and "
        "shows the returned estimate.",
    )
    add_figure(report, architecture_figure, "Figure 1. Implemented project data and application flow.")

    # 15. Methodology
    add_section(report, 15, "Methodology")
    add_bullets(
        report,
        [
            "Load the target-bearing Ames training data and separate SalePrice from predictors before transformation.",
            "For Phase 4, use a seeded 80/20 train/validation split (random_state 42); run five-fold shuffled CV on the training partition.",
            "Fit complete preprocessing-plus-estimator pipelines within each CV fold; compare validation predictions in original price units.",
            "Select six candidates for Phase 5 using measured Phase 4 validation/CV results; evaluate baseline and randomized configurations on the same three-fold shuffled CV protocol.",
            "Select the tuned candidate by the lowest mean three-fold CV RMSE; generate out-of-fold predictions for development diagnostics.",
            "Save the selected pipeline and report all final holdout metrics as unavailable because no untouched labeled holdout remains.",
        ],
    )

    # 16. Exploratory Data Analysis
    add_section(report, 16, "Exploratory Data Analysis")
    add_paragraph(
        report,
        f"The labeled target has mean {money(target.mean())}, median {money(target.median())}, "
        f"range {money(target.min())} to {money(target.max())}, and right-skewness "
        f"{target.skew():.3f}. In the observed records, the Pearson correlation of "
        f"SalePrice with OverallQual is {frame['OverallQual'].corr(target):.3f}; the "
        f"correlation with GrLivArea is {frame['GrLivArea'].corr(target):.3f}. These "
        "are descriptive, unadjusted associations and are not causal effects.",
    )
    add_paragraph(
        report,
        "Missingness is concentrated in several categorical attributes, including "
        "PoolQC, MiscFeature, Alley, and Fence. Feature-level interpretation is "
        "required before imputation because some empty entries represent absence of "
        "the corresponding structure, not an unknown measurement.",
    )
    add_figure(report, eda_figure, "Figure 2. SalePrice distribution and the most-missing training features.")

    # 17. Data Preprocessing
    add_section(report, 17, "Data Preprocessing")
    add_bullets(
        report,
        [
            "Separate SalePrice before preprocessing; reject it if supplied among predictors.",
            "Impute numeric missing values with the median learned during fit; keep empty columns stable.",
            "Impute remaining categorical missingness with an explicit Missing category and one-hot encode with handle_unknown='ignore'.",
            "Map known structural absence markers to None; set related numeric measures to zero only when absence is established by the corresponding category.",
            "Identify nonnegative skewed numeric features using training-fold skew only, apply log1p to selected columns, and standardize numeric inputs.",
            "Fit all imputation, category encoding, skew selection, and scaling inside the scikit-learn pipeline; do not fit preprocessing on Kaggle test data.",
            "Do not blindly remove unusual houses; no automatic extreme-value row deletion is performed.",
        ],
    )

    # 18. Feature Engineering
    add_section(report, 18, "Feature Engineering")
    add_table(
        report,
        ["Engineered feature", "Definition"],
        [
            ["TotalSF", "GrLivArea + TotalBsmtSF"],
            ["TotalBathrooms", "FullBath + 0.5×HalfBath + BsmtFullBath + 0.5×BsmtHalfBath"],
            ["TotalPorchSF", "OpenPorchSF + EnclosedPorch + 3SsnPorch + ScreenPorch"],
            ["HouseAge", "YrSold − YearBuilt"],
            ["RemodeledAge", "YrSold − YearRemodAdd"],
        ],
    )
    add_paragraph(
        report,
        "The feature transformer is row-wise and does not learn from the target. It "
        "removes Id and the source columns consumed by aggregate features to avoid "
        "duplicating those inputs in the transformed representation. The same fitted "
        "feature logic is used by training and inference.",
    )

    # 19. Regression Algorithms
    add_section(report, 19, "Regression Algorithms")
    add_table(
        report,
        ["Algorithm family", "Role in comparison", "Key trade-off"],
        [
            ["Linear Regression", "Unregularized linear baseline", "Interpretable baseline; sensitive to collinearity and nonlinear structure"],
            ["Ridge", "L2-regularized linear model", "Shrinks coefficients; does not perform hard feature elimination"],
            ["Lasso", "L1-regularized linear model", "Can shrink coefficients to zero; selection may vary with correlated inputs"],
            ["ElasticNet", "Combined L1/L2 regularization", "Balances shrinkage and sparsity; depends on tuning"],
            ["Decision Tree", "Single nonlinear tree", "Captures interactions; can overfit without depth/leaf constraints"],
            ["Random Forest", "Bagged tree ensemble", "Reduces variance; less transparent and more computationally expensive"],
            ["Gradient Boosting", "Sequential additive trees", "Flexible nonlinear fit; tuning and overfitting require care"],
            ["HistGradientBoosting", "Histogram-based boosting", "Efficient boosting for tabular data; performance remains data-dependent"],
            ["XGBoost", "Optional candidate", "Not included in recorded run because it was not installed/usable"],
        ],
        font_size=8,
    )
    add_paragraph(
        report,
        "Eight algorithms produced Phase 4 results. XGBoost was conditional in code and "
        "was skipped in the recorded environment; it has no measured score in this "
        "report.",
    )

    # 20. Model Training and Optimization
    add_section(report, 20, "Model Training and Optimization")
    add_paragraph(
        report,
        "The Phase 4 comparison used random_state 42, a 20% validation portion, and "
        "five-fold shuffled CV on the remaining training partition. Each fold fitted "
        "its own whole pipeline. Phase 5 compared six candidates using three-fold "
        "shuffled CV with the same seed and five RandomizedSearchCV parameter draws "
        "per candidate. The selected model was refit on the available labeled data "
        "and serialized to models/tuned_best_model.joblib.",
    )
    add_paragraph(
        report,
        "The tuning search is modest rather than exhaustive. Since every available "
        "labeled row had already taken part in earlier fitting, CV, or validation-based "
        "selection, the final artifact is suitable for the application demonstration "
        "but does not have an independent final test score.",
    )

    # 21. Evaluation Metrics
    add_section(report, 21, "Evaluation Metrics")
    add_table(
        report,
        ["Metric", "Interpretation in this project"],
        [
            ["MAE", "Mean absolute difference between actual and predicted SalePrice; USD-scale error."],
            ["RMSE", "Square root of mean squared error; USD-scale and more sensitive to large errors."],
            ["R²", "Proportion of target variation explained relative to a mean baseline; not a percent accuracy."],
            ["RMSLE", "Root mean squared logarithmic error; computed for nonnegative actual values with negative predictions clipped only for this metric."],
        ],
    )
    add_paragraph(
        report,
        "All reported prices and price-scale error metrics are in the dataset's SalePrice "
        "units (treated as USD per the competition context). A high R² does not make "
        "the output an official valuation and is not interchangeable with classification accuracy.",
    )

    # 22. Experimental Results
    add_section(report, 22, "Experimental Results")
    add_paragraph(
        report,
        "The table below reports the actual Phase 4 comparison values. Validation "
        "metrics come from the seeded 20% development validation split; CV RMSE is "
        "the mean over five folds on the training partition. They are different "
        "estimates, and neither is an untouched final test score.",
    )
    ordered = comparison.sort_values("validation_rmse", ascending=True)
    model_rows = []
    for _, row in ordered.iterrows():
        model_rows.append(
            [
                row["model"],
                f"{row['cv_rmse_mean']:,.0f} ± {row['cv_rmse_std']:,.0f}",
                f"{row['validation_mae']:,.0f}",
                f"{row['validation_rmse']:,.0f}",
                f"{row['validation_r2']:.4f}",
            ]
        )
    add_table(
        report,
        ["Model", "5-fold CV RMSE mean ± SD", "Validation MAE", "Validation RMSE", "Validation R²"],
        model_rows,
        font_size=8,
    )
    phase4_selected = comparison.loc[comparison["selected_by_validation_rmse"]].iloc[0]
    add_paragraph(
        report,
        f"ElasticNet had the lowest Phase 4 validation RMSE ({money(phase4_selected['validation_rmse'])}) "
        f"and validation MAE ({money(phase4_selected['validation_mae'])}), with "
        f"R² {phase4_selected['validation_r2']:.4f}. Its five-fold CV RMSE was "
        f"{money(phase4_selected['cv_rmse_mean'])} with standard deviation "
        f"{money(phase4_selected['cv_rmse_std'])}; the large fold variability cautions "
        "against generalizing from the single validation split.",
    )
    baseline = tuning["phase5_baseline_same_cv"]
    tuned_rmse = tuning["phase5_tuned_search_cv_rmse_mean"]
    baseline_rmse = baseline["rmse_mean"]
    relative_gain = (baseline_rmse - tuned_rmse) / baseline_rmse * 100
    add_table(
        report,
        ["Phase 5 selected-model evidence", "Measured value"],
        [
            ["Selected candidate", evaluation["model_selection"]["selected_model"]],
            ["Selection rule", "Lowest mean 3-fold tuning CV RMSE"],
            ["Same-fold baseline CV RMSE", money(baseline_rmse)],
            ["Tuned search mean CV RMSE", money(tuned_rmse)],
            ["Baseline-to-tuned change", f"{money(baseline_rmse - tuned_rmse)} lower ({relative_gain:.2f}%)"],
            ["Out-of-fold MAE", money(cv["mae"])],
            ["Out-of-fold RMSE", money(cv["rmse"])],
            ["Out-of-fold R²", f"{cv['r2']:.4f}"],
            ["Out-of-fold RMSLE", f"{cv['rmsle']:.4f}"],
            ["Untouched final holdout", "Unavailable; metrics are null"],
        ],
    )
    add_paragraph(
        report,
        "The Phase 5 baseline and tuned mean use the same three-fold CV protocol; "
        "the comparison is a development result and may be optimistic because the "
        "same labeled dataset informed selection. The Phase 4 and Phase 5 figures "
        "must not be treated as directly interchangeable.",
    )

    # 23. Graphs and Visualizations
    report.add_page_break()
    add_section(report, 23, "Graphs and Visualizations")
    add_figure(
        report,
        FIGURES_DIRECTORY / "model_comparison.png",
        "Figure 3. Phase 4 five-fold CV and development-validation RMSE comparison.",
    )
    add_figure(
        report,
        FIGURES_DIRECTORY / "actual_vs_predicted.png",
        "Figure 4. Phase 5 actual versus out-of-fold predicted SalePrice; development diagnostics.",
    )
    add_figure(
        report,
        FIGURES_DIRECTORY / "residual_distribution.png",
        "Figure 5. Out-of-fold residual distribution; residual = actual minus prediction.",
    )
    add_figure(
        report,
        FIGURES_DIRECTORY / "residuals_vs_predicted.png",
        "Figure 6. Out-of-fold residuals versus predicted SalePrice.",
    )
    add_figure(
        report,
        FIGURES_DIRECTORY / "error_distribution.png",
        "Figure 7. Absolute out-of-fold error distribution.",
    )
    add_figure(
        report,
        FIGURES_DIRECTORY / "feature_importance.png",
        "Figure 8. Training-set permutation importance; descriptive and not independent validation.",
    )

    # 24. Application Implementation
    add_section(report, 24, "Application Implementation")
    add_paragraph(
        report,
        "The Streamlit app is implemented in app/app.py. It loads the serialized "
        "tuned model with Joblib and does not retrain during startup. The property "
        "form exposes key physical and categorical characteristics; the complete "
        "fitted model schema is preserved. Inputs not exposed in the form are filled "
        "using medians or modes derived from the labeled training data, and this "
        "assumption is disclosed to users.",
    )
    add_bullets(
        report,
        [
            "Pages provide project overview, prediction form, model insights, and model information/limitations.",
            "Input checks reject impossible year sequences and contradictory no-garage/no-basement entries.",
            "Unknown categories are supported by the fitted one-hot encoder's ignore behavior.",
            "Successful estimates are shown in USD, and history is kept only for the current Streamlit session.",
            "The interface labels outputs as estimates, not official appraisals; it discloses the lack of an untouched final holdout.",
        ],
    )

    # 25. Testing
    add_section(report, 25, "Testing")
    add_paragraph(
        report,
        "The project test suite was executed in the project virtual environment. "
        "The recorded verification completed 14 unit and Streamlit AppTest cases "
        "successfully. AppTest produced harmless missing-ScriptRunContext warnings "
        "in headless mode; the tests themselves passed.",
    )
    add_table(
        report,
        ["Area", "Verified behavior"],
        [
            ["Data validation", "Missing Kaggle files produce manual-download instructions; no substitute data is silently fabricated."],
            ["Preprocessing", "Structural absence, missing values, train-only statistics, skew transform, and target separation."],
            ["Inference pipeline", "Original-scale price prediction after log-target inversion and support for unseen categories."],
            ["Application", "Typical property prediction, session history, absent structures, unseen neighborhood, invalid years, and contradictory inputs."],
            ["Artifact checks", "Saved model reloads and prediction compatibility verified by the training/evaluation workflow."],
        ],
    )
    add_paragraph(
        report,
        "A live local Streamlit smoke check returned HTTP 200 and a manually submitted "
        "sample form produced a model-generated output. That one interaction is a "
        "functional check, not an accuracy evaluation.",
    )

    # 26. Results and Discussion
    add_section(report, 26, "Results and Discussion")
    error = evaluation["systematic_error_analysis"]
    quintiles = error["by_actual_price_quintile"]
    lower = quintiles[0]
    upper = quintiles[-1]
    add_paragraph(
        report,
        f"The tuned HistGradientBoosting pipeline was selected from six candidates "
        f"by the lowest mean three-fold CV RMSE ({money(tuned_rmse)}). The resulting "
        f"out-of-fold development diagnostics were MAE {money(cv['mae'])}, RMSE "
        f"{money(cv['rmse'])}, and R² {cv['r2']:.4f}. The RMSE exceeds MAE, which "
        "is consistent with some larger errors having greater influence on the "
        "squared-error metric; it does not by itself identify their cause.",
    )
    add_paragraph(
        report,
        f"In the out-of-fold residual summary, mean actual-minus-predicted error was "
        f"{money(error['mean_residual'])}; {error['underprediction_fraction']:.1%} "
        f"of records had positive residuals (underprediction). The lowest actual-price "
        f"quintile had mean residual {money(lower['mean_actual_minus_predicted'])}, "
        f"while the highest quintile had mean residual "
        f"{money(upper['mean_actual_minus_predicted'])}. This descriptive pattern "
        "suggests predictions were high on average for the lowest-price group and "
        "low on average for the highest-price group in these CV predictions.",
    )
    top_features = importance.sort_values("importance_mean", ascending=False).head(5)
    add_table(
        report,
        ["Feature", "Mean permutation importance", "Std. dev."],
        [
            [row["feature"], f"{row['importance_mean']:,.0f}", f"{row['importance_std']:,.0f}"]
            for _, row in top_features.iterrows()
        ],
    )
    add_paragraph(
        report,
        "The top measured features are OverallQual, GrLivArea, TotalBsmtSF, "
        "GarageCars, and YearRemodAdd. Importance was computed by permuting features "
        "on all labeled rows used to refit the selected model, with negative RMSE "
        "scoring. It is an in-sample descriptive ranking and should not be read as "
        "causal influence or independent generalization evidence.",
    )

    # 27. Limitations
    add_section(report, 27, "Limitations")
    add_bullets(
        report,
        [
            "The labeled sample is small and specific to Ames, Iowa sales during the historical period represented by the competition data.",
            "All 1,460 labeled rows participated in Phase 4 fitting/CV/selection or Phase 5 tuning; no untouched labeled holdout remains.",
            "Cross-validation diagnostics informed model selection, so they can be optimistic and are not an independent final test.",
            "Kaggle test.csv has no SalePrice labels and was not used to calculate metrics.",
            "Phase 5 used five random parameter settings per candidate; broader search could find different configurations.",
            "Permutation importance is computed on training rows and does not establish causality.",
            "Application defaults for unentered features may not describe a user's property and can materially affect the estimate.",
            "The model is not validated for current real-estate markets, other locations, or official lending/appraisal use.",
        ],
    )

    # 28. Future Scope
    add_section(report, 28, "Future Scope")
    add_bullets(
        report,
        [
            "Design and reserve a new independent labeled holdout before further model selection; alternatively, use nested cross-validation for selection and performance estimation.",
            "If competition test predictions are needed, produce them only for submission-style output and do not describe them as scored results without labels.",
            "Evaluate temporal and geographic generalization using appropriately licensed and documented labeled data.",
            "Expand tuning budgets using computationally justified randomized or Bayesian search and compare against simple baselines.",
            "Assess prediction intervals and calibration so users can understand uncertainty, not only a point estimate.",
            "Improve the property form to capture more predictors directly and show how defaults affect the estimate.",
            "Recheck data drift and model validity before any real-world decision support.",
        ],
    )

    # 29. Conclusion
    add_section(report, 29, "Conclusion")
    add_paragraph(
        report,
        "The project delivers a reproducible Ames Housing regression pipeline, "
        "measured comparisons of eight baseline algorithms, a modest cross-validated "
        "tuning experiment, diagnostic visualizations, and a tested local Streamlit "
        "prediction interface. ElasticNet had the lowest Phase 4 validation RMSE, "
        "while HistGradientBoosting was selected later by Phase 5 three-fold tuning "
        "CV. These are separate development decisions under different evaluation "
        "designs. The available evidence does not support a final independent test "
        "score; this report therefore leaves final holdout metrics unavailable and "
        "presents the model as an educational estimate rather than an official valuation.",
    )

    # 30. References
    report.add_page_break()
    add_section(report, 30, "References")
    references = [
        "[1] De Cock, D. (2011). Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project. Journal of Statistics Education, 19(3). https://doi.org/10.1080/10691898.2011.11889627",
        "[2] Kaggle. House Prices: Advanced Regression Techniques — competition data and description. https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data",
        "[3] OpenML. House Prices dataset, data ID 42165. https://www.openml.org/d/42165",
        "[4] Friedman, J. H. (2001). Greedy Function Approximation: A Gradient Boosting Machine. The Annals of Statistics, 29(5), 1189–1232. https://doi.org/10.1214/aos/1013203451",
        "[5] Breiman, L. (2001). Random Forests. Machine Learning, 45, 5–32. https://doi.org/10.1023/A:1010933404324",
        "[6] Scikit-learn Developers. Scikit-learn 1.7 User Guide: Pipelines and composite estimators; model evaluation and cross-validation. https://scikit-learn.org/1.7/modules/compose.html and https://scikit-learn.org/1.7/modules/cross_validation.html",
        "[7] Streamlit, Inc. Streamlit documentation. https://docs.streamlit.io/",
    ]
    for reference in references:
        paragraph = report.add_paragraph()
        paragraph.paragraph_format.left_indent = Inches(0.22)
        paragraph.paragraph_format.first_line_indent = Inches(-0.22)
        paragraph.paragraph_format.space_after = Pt(7)
        paragraph.add_run(reference)

    # Keep pagination changes from splitting table rows across pages.
    for table in report.tables:
        for row in table.rows:
            row_properties = row._tr.get_or_add_trPr()
            cant_split = OxmlElement("w:cantSplit")
            row_properties.append(cant_split)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report.save(REPORT_PATH)
    return REPORT_PATH


def main() -> int:
    output = build_document()
    check = Document(output)
    heading_text = [paragraph.text for paragraph in check.paragraphs]
    missing_sections = [
        f"{index}. {title}"
        for index, title in enumerate(SECTIONS, start=1)
        if not any(paragraph.startswith(f"{index}. {title}") for paragraph in heading_text)
    ]
    if missing_sections:
        raise RuntimeError(f"Report sections missing after save: {missing_sections}")
    if len(check.tables) < 8 or len(check.inline_shapes) < 8:
        raise RuntimeError("Report did not include the expected data tables and figures.")
    print(
        f"Created and reopened {output} "
        f"({len(check.paragraphs)} paragraphs, {len(check.tables)} tables, "
        f"{len(check.inline_shapes)} embedded figures)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
