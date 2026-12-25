"""Typer CLI for CMUL8 invoice-lab. Every command enforces the frozen split manifest."""

from __future__ import annotations

import json
import pathlib

import typer

from invoice_lab.config import (
    DEFAULT_RENDER_DPI,
    DEFAULT_SPLIT_SEED,
    EXTRACTIONS_DIR,
    LABEL_STUDIO_DIR,
    PREDICTIONS_DIR,
    PROJECT_ROOT,
    PROPOSALS_DIR,
    RAW_ANNO_DIR,
    RAW_PDF_DIR,
    RENDERED_DIR,
    REPORTS_DIR,
    REVIEW_DIR,
    SPLIT_MANIFEST_CSV,
    SPLIT_MANIFEST_JSON,
    SPLITS_DIR,
    TEST_SET_LIST_PATH,
    sha256_file,
)
from invoice_lab.data.dataset_audit import audit_annotations_structural, audit_pdfs
from invoice_lab.data.split import create_frozen_split
from invoice_lab.data.split_guard import (
    get_split_records,
    validate_split_manifest,
)
from invoice_lab.pipeline import (
    resolve_output_paths,
    run_ocr_split,
    run_predict_split,
    run_render_split,
    validate_outputs_split,
)
from invoice_lab.reproducibility.env import write_environment_inventory

app = typer.Typer(name="invoice-lab", help="CMUL8 Invoice Understanding & Extraction CLI", no_args_is_help=True)
split_app = typer.Typer(help="Create and validate the frozen 200/150 split manifest.")
ls_app = typer.Typer(help="Offline Label Studio export and reviewed-export diffing.")
app.add_typer(split_app, name="split")
app.add_typer(ls_app, name="label-studio")


@app.command("inventory")
def cmd_inventory(
    root: pathlib.Path = typer.Option(PROJECT_ROOT / "data" / "raw", "--root", help="Dataset root folder."),
) -> None:
    """Write environment_inventory.json, dataset_inventory.json, annotation_schema_audit.json, input_validation.json."""
    env = write_environment_inventory(REPORTS_DIR / "environment_inventory.json", PROJECT_ROOT)
    anno_dir = root / "inv_cdip" / "annotation" if (root / "inv_cdip" / "annotation").exists() else RAW_ANNO_DIR
    id_list = root / "inv_cdip" / "test_set.txt" if (root / "inv_cdip" / "test_set.txt").exists() else TEST_SET_LIST_PATH
    pdf_dir = root / "pdfs" if (root / "pdfs").exists() else RAW_PDF_DIR

    anno_audit = audit_annotations_structural(anno_dir, id_list)
    (REPORTS_DIR / "annotation_schema_audit.json").write_text(json.dumps(anno_audit, indent=2), encoding="utf-8")

    pdf_audit = audit_pdfs(pdf_dir, id_list)
    (REPORTS_DIR / "dataset_inventory.json").write_text(json.dumps(pdf_audit, indent=2), encoding="utf-8")

    input_val = {
        "valid_for_split_creation": (
            anno_audit["ids_match_exactly"]
            and anno_audit["expected_unique_id_count"] == 350
            and pdf_audit["present_pdf_count"] == 350
            and len(pdf_audit["corrupt_pdf_docs"]) == 0
        ),
        "annotation_files": anno_audit["annotation_file_count"],
        "pdf_files": pdf_audit["present_pdf_count"],
        "corrupt_pdfs": len(pdf_audit["corrupt_pdf_docs"]),
        "total_pages": pdf_audit["total_pages_across_corpus"],
        "multi_page_docs": pdf_audit["multi_page_document_count"],
        "searchable_text_docs": pdf_audit["docs_with_searchable_text_layer"],
        "duplicate_label_docs": len(anno_audit["documents_with_duplicate_labels"]),
        "tesseract_available": env["tesseract_binary"] is not None,
    }
    (REPORTS_DIR / "input_validation.json").write_text(json.dumps(input_val, indent=2), encoding="utf-8")
    typer.echo(json.dumps(input_val, indent=2))


@split_app.command("create")
def cmd_split_create(
    input_dir: pathlib.Path = typer.Option(PROJECT_ROOT / "data" / "raw", "--input", help="Dataset root folder."),
    dev_size: int = typer.Option(200, "--dev-size"),
    test_size: int = typer.Option(150, "--test-size"),
    seed: int = typer.Option(DEFAULT_SPLIT_SEED, "--seed"),
    overwrite: bool = typer.Option(False, "--overwrite"),
) -> None:
    """Create the deterministic group-aware frozen split manifest (non-annotation metadata only)."""
    if SPLIT_MANIFEST_CSV.exists() and not overwrite:
        typer.echo(f"ERROR: Frozen split manifest already exists at {SPLIT_MANIFEST_CSV}. Never modify frozen splits.", err=True)
        raise typer.Exit(code=1)
    id_list = input_dir / "inv_cdip" / "test_set.txt" if (input_dir / "inv_cdip" / "test_set.txt").exists() else TEST_SET_LIST_PATH
    pdf_dir = input_dir / "pdfs" if (input_dir / "pdfs").exists() else RAW_PDF_DIR
    meta = create_frozen_split(
        id_list_path=id_list,
        pdf_dir=pdf_dir,
        out_dir=SPLITS_DIR,
        dev_size=dev_size,
        test_size=test_size,
        seed=seed,
    )
    typer.echo(json.dumps({
        "cluster_count": meta["cluster_count"],
        "multi_doc_cluster_count": meta["multi_doc_cluster_count"],
        "multi_doc_clusters": meta["multi_doc_clusters"],
        "manifest_csv_sha256": meta["manifest_csv_sha256"],
    }, indent=2))


@split_app.command("validate")
def cmd_split_validate() -> None:
    """Validate frozen 200/150 split manifest and record reports/split_validation.json + sha256."""
    res = validate_split_manifest(SPLIT_MANIFEST_CSV, SPLIT_MANIFEST_JSON, TEST_SET_LIST_PATH)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "split_validation.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (REPORTS_DIR / "split_manifest.sha256").write_text(f"{res['manifest_csv_sha256']}  data/splits/frozen_split_manifest.csv\n", encoding="utf-8")
    (REPORTS_DIR / "split_manifest_canonical_lf.sha256").write_text(
        f"{res['manifest_csv_canonical_lf_sha256']}  data/splits/frozen_split_manifest.csv\n",
        encoding="utf-8",
    )
    typer.echo(json.dumps(res, indent=2))


@app.command("render")
def cmd_render(
    split: str = typer.Option(..., "--split", help="dev or test"),
    dpi: int = typer.Option(DEFAULT_RENDER_DPI, "--dpi"),
    limit: int | None = typer.Option(None, "--limit"),
    overwrite: bool = typer.Option(False, "--overwrite"),
) -> None:
    """Render every page of every PDF in the selected split to PNG."""
    res = run_render_split(split=split, dpi=dpi, limit=limit, overwrite=overwrite)
    typer.echo(json.dumps(res, indent=2))


@app.command("ocr")
def cmd_ocr(
    split: str = typer.Option(..., "--split", help="dev or test"),
    engine: str = typer.Option("tesseract", "--engine"),
    preprocess: str = typer.Option("original", "--preprocess"),
    psm: int = typer.Option(3, "--psm"),
    limit: int | None = typer.Option(None, "--limit"),
    overwrite: bool = typer.Option(False, "--overwrite"),
) -> None:
    """Run OCR on rendered pages of the selected split and save unmodified TSV output."""
    if engine != "tesseract":
        raise typer.BadParameter(f"Unsupported engine {engine!r}; baseline CLI supports 'tesseract'.")
    res = run_ocr_split(split=split, preprocess_mode=preprocess, psm=psm, limit=limit, overwrite=overwrite)
    typer.echo(json.dumps(res, indent=2))


@app.command("predict")
def cmd_predict(
    split: str = typer.Option(..., "--split", help="dev or test"),
    system: str = typer.Option(..., "--system", help="baseline, spatial_lines, spatial_rows, or final"),
    preprocess: str = typer.Option("original", "--preprocess"),
    ranker_model: pathlib.Path | None = typer.Option(None, "--ranker-model"),
    strict_abstain: bool = typer.Option(False, "--strict-abstain"),
    limit: int | None = typer.Option(None, "--limit"),
    overwrite: bool = typer.Option(False, "--overwrite"),
) -> None:
    """Run extraction + grounded proposal generation without touching ground truth."""
    res = run_predict_split(
        split=split,
        system=system,
        preprocess_mode=preprocess,
        ranker_model_path=ranker_model,
        strict_abstain=strict_abstain,
        limit=limit,
        overwrite=overwrite,
    )
    typer.echo(json.dumps(res, indent=2))


@app.command("propose")
def cmd_propose(
    split: str = typer.Option(..., "--split", help="dev"),
    system: str = typer.Option("final", "--system"),
    preprocess: str = typer.Option("original", "--preprocess"),
) -> None:
    """Generate/refresh grounded proposals JSONL (wrapper around predict with immutable review copy)."""
    if split != "dev":
        typer.echo("NOTE: propose for test should use `predict --split test --system baseline|final`.", err=True)
        raise typer.Exit(code=1)
    res = run_predict_split(split=split, system=system, preprocess_mode=preprocess, overwrite=True)
    typer.echo(json.dumps(res, indent=2))


@app.command("validate")
def cmd_validate(
    split: str = typer.Option(..., "--split", help="dev or test"),
    system: str = typer.Option("final", "--system"),
) -> None:
    """Validate extraction JSONL and proposal JSONL against JSON Schemas & split manifest."""
    res = validate_outputs_split(split=split, system=system)
    typer.echo(json.dumps(res, indent=2))


@app.command("score")
def cmd_score(
    split: str = typer.Option(..., "--split", help="dev or test"),
    system: str = typer.Option("final", "--system"),
    iou_threshold: float = typer.Option(0.50, "--iou-threshold"),
) -> None:
    """Score saved frozen predictions against ground truth without rerunning OCR/inference."""
    from invoice_lab.evaluation.scorer import score_predictions, write_disagreements_csv

    validate_split_manifest()
    if split == "test":
        # Enforce test-set protection: test predictions MUST be saved and hashed before scoring!
        hashes_p = PROJECT_ROOT / "artifacts" / "test_prediction_hashes.json"
        if not hashes_p.exists():
            typer.echo(
                "ERROR: Test predictions have not been hashed yet! Run `invoice-lab hash-test` before scoring test.",
                err=True,
            )
            raise typer.Exit(code=1)
        recorded = json.loads(hashes_p.read_text(encoding="utf-8"))["artifacts"]
        ext_p, prop_p, _ = resolve_output_paths("test", system)
        ext_key = f"test_{system}_extraction"
        prop_key = f"test_{system}_proposals"
        if ext_key not in recorded or recorded[ext_key]["sha256"] != sha256_file(ext_p):
            typer.echo(f"ERROR: Hash mismatch or missing hash entry for {ext_key}. Scoring aborted.", err=True)
            raise typer.Exit(code=1)
        if prop_key not in recorded or recorded[prop_key]["sha256"] != sha256_file(prop_p):
            typer.echo(f"ERROR: Hash mismatch or missing hash entry for {prop_key}. Scoring aborted.", err=True)
            raise typer.Exit(code=1)

    ext_p, prop_p, status_p = resolve_output_paths(split, system)
    recs = get_split_records(split)
    rep, disagreements = score_predictions(
        split=split,
        system_name=system,
        extraction_jsonl=ext_p,
        proposals_jsonl=prop_p,
        anno_dir=RAW_ANNO_DIR,
        split_records=recs,
        status_sidecar_path=status_p,
        iou_threshold=iou_threshold,
        manifest_csv_path=SPLIT_MANIFEST_CSV,
    )
    out_dir = REPORTS_DIR / ("development" if split == "dev" else "test")
    out_dir.mkdir(parents=True, exist_ok=True)
    if split == "test":
        rep_p = REPORTS_DIR / f"test_{system}_metrics.json"
        dis_p = out_dir / f"test_{system}_per_document_disagreements.csv"
    else:
        rep_p = out_dir / f"dev_{system}_metrics.json"
        dis_p = out_dir / f"dev_{system}_per_document_disagreements.csv"
    rep_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    write_disagreements_csv(disagreements, dis_p)
    typer.echo(json.dumps({
        "report": str(rep_p.relative_to(PROJECT_ROOT).as_posix()),
        "value_macro": rep["value_metrics"]["macro"],
        "joint_macro": rep["joint_metrics"]["macro"],
        "disagreements": len(disagreements),
    }, indent=2))


@app.command("freeze")
def cmd_freeze(
    chosen_system: str = typer.Option("spatial_rows", "--chosen-system"),
    rules_version: str = typer.Option("spatial_e3_rows_cols_v1", "--rules-version"),
    preprocess_mode: str = typer.Option("original", "--preprocess"),
    cross_encoder_decision: str = typer.Option("excluded (see notebook 09)", "--cross-encoder-decision"),
    model_path: pathlib.Path | None = typer.Option(None, "--model-path"),
    notes: str = typer.Option("", "--notes"),
) -> None:
    """Create artifacts/final_solution_config.json freezing final system before test inference."""
    from invoice_lab.extraction.field_resolver import DEFAULT_ABSTAIN_THRESHOLDS
    from invoice_lab.reproducibility.freeze import create_final_solution_freeze

    validate_split_manifest()
    models = []
    if model_path is not None and model_path.exists():
        meta_p = model_path.with_suffix(".meta.json")
        mmeta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
        models.append(
            {
                "role": "candidate_ranker",
                "name": mmeta.get("kind", "sklearn_ranker"),
                "path": str(model_path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()),
                "sha256": sha256_file(model_path),
                "license": "BSD-3-Clause (scikit-learn)",
                "parameter_count": mmeta.get("parameter_count", "tabular"),
            }
        )
    payload = create_final_solution_freeze(
        chosen_system=chosen_system,
        rules_version=rules_version,
        preprocess_mode=preprocess_mode,
        models=models,
        cross_encoder_decision=cross_encoder_decision,
        confidence_thresholds=DEFAULT_ABSTAIN_THRESHOLDS,
        notes=[n for n in [notes] if n],
    )
    typer.echo(json.dumps(payload, indent=2))


@app.command("hash-test")
def cmd_hash_test() -> None:
    """Hash all saved test baseline and final outputs BEFORE scoring against held-out GT."""
    from invoice_lab.reproducibility.freeze import hash_test_predictions

    files = {
        "test_baseline_extraction": EXTRACTIONS_DIR / "test_baseline.jsonl",
        "test_final_extraction": EXTRACTIONS_DIR / "test_final.jsonl",
        "test_baseline_proposals": PREDICTIONS_DIR / "test_baseline_proposals.jsonl",
        "test_final_proposals": PREDICTIONS_DIR / "test_final_proposals.jsonl",
    }
    res = hash_test_predictions(files)
    typer.echo(json.dumps(res, indent=2))


@ls_app.command("export")
def cmd_ls_export(
    split: str = typer.Option("dev", "--split"),
    doc_ids_file: pathlib.Path | None = typer.Option(None, "--doc-ids-file"),
    all_candidates: bool = typer.Option(False, "--all-candidates"),
) -> None:
    """Export offline Label Studio config, import_tasks.json, and import_predictions.json (dev only)."""
    from invoice_lab.evaluation.scorer import load_jsonl
    from invoice_lab.label_studio.export import build_label_studio_tasks, write_label_config

    if split != "dev":
        typer.echo("ERROR: Label Studio export is restricted to dev split.", err=True)
        raise typer.Exit(code=1)
    validate_split_manifest()
    prop_p = PROPOSALS_DIR / "dev.jsonl"
    if not prop_p.exists():
        raise FileNotFoundError(f"Dev proposals missing: {prop_p}")
    props = load_jsonl(prop_p)
    selected = None
    if doc_ids_file and doc_ids_file.exists():
        selected = [ln.strip() for ln in doc_ids_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    write_label_config(LABEL_STUDIO_DIR / "label_config.xml")
    tasks, preds = build_label_studio_tasks(
        proposals=props,
        rendered_dir=RENDERED_DIR / "dev",
        selected_doc_ids=selected,
        split="dev",
        include_only_selected=not all_candidates,
    )
    (LABEL_STUDIO_DIR / "import_tasks.json").write_text(json.dumps(tasks, indent=2), encoding="utf-8")
    (LABEL_STUDIO_DIR / "import_predictions.json").write_text(json.dumps(preds, indent=2), encoding="utf-8")
    # Also preserve immutable copy of original proposals in artifacts/review/original_proposals.jsonl.
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    orig_copy = REVIEW_DIR / "original_proposals.jsonl"
    if not orig_copy.exists():
        orig_copy.write_text(prop_p.read_text(encoding="utf-8"), encoding="utf-8")
    typer.echo(json.dumps({"tasks": len(tasks), "predictions": len(preds), "xml": "label_studio/label_config.xml"}, indent=2))


@ls_app.command("diff")
def cmd_ls_diff(
    reviewed_export: pathlib.Path = typer.Option(REVIEW_DIR / "reviewed_export.json", "--reviewed"),
    original_proposals: pathlib.Path = typer.Option(REVIEW_DIR / "original_proposals.jsonl", "--originals"),
    out_changes: pathlib.Path = typer.Option(REVIEW_DIR / "review_changes.jsonl", "--out"),
    reviewer: str = typer.Option("rudranarayan_sahu", "--reviewer"),
) -> None:
    """Compute immutable review_changes.jsonl from a Label Studio reviewed export JSON."""
    from invoice_lab.evaluation.scorer import load_jsonl
    from invoice_lab.label_studio.export import compute_review_changes

    orig_list = load_jsonl(original_proposals)
    orig_by_id = {p["proposal_id"]: p for p in orig_list}
    rev_data = json.loads(reviewed_export.read_text(encoding="utf-8"))
    changes = compute_review_changes(rev_data, orig_by_id, reviewer=reviewer)
    out_changes.parent.mkdir(parents=True, exist_ok=True)
    out_changes.write_text("\n".join(json.dumps(c) for c in changes) + ("\n" if changes else ""), encoding="utf-8")
    typer.echo(json.dumps({"changes": len(changes), "out": str(out_changes.as_posix())}, indent=2))


if __name__ == "__main__":
    app()
