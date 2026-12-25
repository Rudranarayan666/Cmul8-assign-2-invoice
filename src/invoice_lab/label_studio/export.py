"""Offline Label Studio project export & reviewed-export change logger.

Uses official Label Studio percentage coordinates:
  x = 100 * x1 / image_width
  y = 100 * y1 / image_height
  width = 100 * (x2 - x1) / image_width
  height = 100 * (y2 - y1) / image_height
Never copies the Label Studio repository; produces standalone XML + JSON files.
"""

from __future__ import annotations

import collections
import json
import pathlib
from typing import Any

from invoice_lab.config import CANONICAL_FIELDS, pdf_source_url, utc_now_iso
from invoice_lab.layout.geometry import (
    bbox_iou,
    label_studio_percent_to_pixels,
    pixels_to_label_studio_percent,
)

LABEL_STUDIO_XML_TEMPLATE = """<View>
  <Header value="CMUL8 Invoice Review — Doc: $document_id | Page: $page/$page_count"/>
  <RectangleLabels name="label" toName="image" strokeWidth="2" opacity="0.25">
    <Label value="invoice_number" background="#1f77b4"/>
    <Label value="purchase_order_number" background="#ff7f0e"/>
    <Label value="invoice_date" background="#2ca02c"/>
    <Label value="due_date" background="#d62728"/>
    <Label value="amount_due" background="#9467bd"/>
    <Label value="total_amount" background="#8c564b"/>
    <Label value="total_tax" background="#e377c2"/>
  </RectangleLabels>
  <View visibleWhen="region-selected" style="padding: 8px; margin: 6px 0; border: 1px solid #d9d9d9; border-radius: 6px; background: #fafafa;">
    <Header value="Selected Box Review — edit transcription and pick action" size="6"/>
    <Choices name="review_action" toName="image" perRegion="true" choice="single" showInline="true">
      <Choice value="accepted"/>
      <Choice value="rejected"/>
      <Choice value="corrected_value"/>
      <Choice value="corrected_box"/>
      <Choice value="added_missing_field"/>
    </Choices>
    <TextArea name="transcription" toName="image" editable="true" perRegion="true"
              required="false" maxSubmissions="1" rows="1"
              placeholder="Exact transcribed value (edit if OCR misread)"/>
    <TextArea name="reviewer_notes" toName="image" editable="true" perRegion="true"
              required="false" rows="1" placeholder="Optional reason / note"/>
  </View>
  <Image name="image" value="$image" zoom="true" zoomControl="true" rotateControl="false"/>
</View>
"""


def write_label_config(out_path: pathlib.Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(LABEL_STUDIO_XML_TEMPLATE, encoding="utf-8")


def build_label_studio_tasks(
    proposals: list[dict[str, Any]],
    rendered_dir: pathlib.Path,
    selected_doc_ids: list[str] | None = None,
    split: str = "dev",
    image_url_prefix: str = "/data/local-files/?d=rendered/dev",
    include_only_selected: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate import_tasks.json (with inline predictions) and standalone import_predictions.json.

    One page image per task, strictly restricted to dev split.
    """
    if split != "dev":
        raise ValueError("Label Studio review export for tuning/demonstration is restricted to split='dev'.")

    by_doc_page: dict[tuple[str, int], list[dict[str, Any]]] = collections.defaultdict(list)
    for pr in proposals:
        if selected_doc_ids is not None and pr["document_id"] not in selected_doc_ids:
            continue
        by_doc_page[(pr["document_id"], int(pr["page"]))].append(pr)

    # Also ensure pages with zero proposals still appear as tasks if document is in selected_doc_ids.
    doc_ids_to_cover = sorted(set(selected_doc_ids)) if selected_doc_ids is not None else sorted({k[0] for k in by_doc_page})
    tasks: list[dict[str, Any]] = []
    standalone_preds: list[dict[str, Any]] = []
    task_id = 0

    for doc_id in doc_ids_to_cover:
        meta_p = rendered_dir / doc_id / "render_meta.json"
        if not meta_p.exists():
            continue
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        n_pages = int(meta.get("page_count", 0))
        for pinfo in meta.get("pages", []):
            if pinfo.get("error"):
                continue
            pnum = int(pinfo["page"])
            pw = int(pinfo["image_width"])
            ph = int(pinfo["image_height"])
            rot = int(pinfo.get("page_rotation", 0))
            img_fname = pinfo["image_filename"]
            task_id += 1
            page_props = by_doc_page.get((doc_id, pnum), [])
            if include_only_selected:
                chosen_props = [p for p in page_props if p.get("selected_for_document", False)]
            else:
                chosen_props = page_props

            results: list[dict[str, Any]] = []
            model_ver = "unknown"
            scores: list[float] = []
            for p in chosen_props:
                model_ver = str(p.get("model_or_rule_version", model_ver))
                sc = float(p.get("candidate_score", 0.0))
                scores.append(sc)
                pct = pixels_to_label_studio_percent(p["bbox"], pw, ph)
                rid = str(p["proposal_id"])
                results.append(
                    {
                        "id": rid,
                        "from_name": "label",
                        "to_name": "image",
                        "type": "rectanglelabels",
                        "original_width": pw,
                        "original_height": ph,
                        "image_rotation": 0,
                        "score": round(sc, 4),
                        "value": {
                            "x": pct["x"],
                            "y": pct["y"],
                            "width": pct["width"],
                            "height": pct["height"],
                            "rotation": 0,
                            "rectanglelabels": [p["field"]],
                        },
                    }
                )
                results.append(
                    {
                        "id": rid,
                        "from_name": "transcription",
                        "to_name": "image",
                        "type": "textarea",
                        "original_width": pw,
                        "original_height": ph,
                        "image_rotation": 0,
                        "value": {
                            "x": pct["x"],
                            "y": pct["y"],
                            "width": pct["width"],
                            "height": pct["height"],
                            "rotation": 0,
                            "text": [str(p.get("normalized_value") or p.get("raw_value") or "")],
                        },
                    }
                )

            avg_score = round(sum(scores) / len(scores), 4) if scores else 0.0
            pred_obj = {
                "model_version": model_ver,
                "score": avg_score,
                "result": results,
            }
            task = {
                "id": task_id,
                "data": {
                    "image": f"{image_url_prefix}/{doc_id}/{img_fname}",
                    "document_id": doc_id,
                    "page": pnum,
                    "page_count": n_pages,
                    "page_width": pw,
                    "page_height": ph,
                    "pdf_source_rotation": rot,
                    "split": "dev",
                    "source_url": pdf_source_url(doc_id),
                },
                "predictions": [pred_obj],
            }
            tasks.append(task)
            standalone_preds.append({"task": task_id, "document_id": doc_id, "page": pnum, **pred_obj})
    return tasks, standalone_preds


def compute_review_changes(
    reviewed_export: list[dict[str, Any]],
    original_proposals_by_id: dict[str, dict[str, Any]],
    reviewer: str = "human_reviewer",
) -> list[dict[str, Any]]:
    """Diff a Label Studio reviewed export against immutable original proposals."""
    changes: list[dict[str, Any]] = []
    change_seq = 0

    for task in reviewed_export:
        task_id = task["id"]
        data = task["data"]
        doc_id = data["document_id"]
        page = int(data["page"])
        pw = int(data["page_width"])
        ph = int(data["page_height"])

        # Map original proposals belonging to this task's (doc, page) that were pre-loaded (selected).
        orig_on_page = {
            pid: p
            for pid, p in original_proposals_by_id.items()
            if p["document_id"] == doc_id and int(p["page"]) == page and p.get("selected_for_document", False)
        }

        anns = task.get("annotations") or []
        if not anns:
            continue
        ann = anns[-1]
        ts = ann.get("updated_at") or ann.get("created_at") or utc_now_iso()
        res_items = ann.get("result") or []

        # Aggregate per-region attributes by region id.
        regions: dict[str, dict[str, Any]] = collections.defaultdict(dict)
        for item in res_items:
            rid = str(item.get("id", ""))
            if not rid:
                continue
            fn = item.get("from_name")
            val = item.get("value") or {}
            if fn == "label":
                labels = val.get("rectanglelabels") or []
                regions[rid]["field"] = labels[0] if labels else None
                regions[rid]["bbox_px"] = label_studio_percent_to_pixels(val, pw, ph)
            elif fn == "transcription":
                txts = val.get("text") or []
                regions[rid]["text"] = str(txts[0]) if txts else None
            elif fn == "review_action":
                choices = val.get("choices") or []
                regions[rid]["explicit_action"] = choices[0] if choices else None
            elif fn == "reviewer_notes":
                ntxts = val.get("text") or []
                regions[rid]["notes"] = str(ntxts[0]) if ntxts else ""

        seen_orig: set[str] = set()
        for rid, reg in regions.items():
            field = reg.get("field")
            if field not in CANONICAL_FIELDS:
                continue
            after_val = reg.get("text")
            after_box = reg.get("bbox_px")
            notes = reg.get("notes", "")
            explicit = reg.get("explicit_action")

            if rid in orig_on_page:
                seen_orig.add(rid)
                op = orig_on_page[rid]
                before_val = op.get("normalized_value") or op.get("raw_value")
                before_box = [round(float(x), 2) for x in op["bbox"]]
                iou = bbox_iou(before_box, after_box) if after_box else 0.0
                if explicit in ("accepted", "rejected", "corrected_value", "corrected_box", "added_missing_field"):
                    action = explicit
                elif after_val != before_val:
                    action = "corrected_value"
                elif iou < 0.90:
                    action = "corrected_box"
                else:
                    action = "accepted"
                change_seq += 1
                changes.append(
                    {
                        "change_id": f"chg_{change_seq:04d}",
                        "reviewer": reviewer,
                        "task_id": task_id,
                        "document_id": doc_id,
                        "proposal_id": rid,
                        "page": page,
                        "field": field,
                        "action": action,
                        "before_value": before_val,
                        "after_value": None if action == "rejected" else after_val,
                        "before_bbox": before_box,
                        "after_bbox": None if action == "rejected" else after_box,
                        "coordinate_system": "page_image_pixels",
                        "timestamp_utc": ts,
                        "notes": notes or f"iou_before_after={iou:.3f}",
                    }
                )
            else:
                change_seq += 1
                changes.append(
                    {
                        "change_id": f"chg_{change_seq:04d}",
                        "reviewer": reviewer,
                        "task_id": task_id,
                        "document_id": doc_id,
                        "proposal_id": None,
                        "page": page,
                        "field": field,
                        "action": "added_missing_field",
                        "before_value": None,
                        "after_value": after_val,
                        "before_bbox": None,
                        "after_bbox": after_box,
                        "coordinate_system": "page_image_pixels",
                        "timestamp_utc": ts,
                        "notes": notes or "Added by reviewer (absent from original proposals)",
                    }
                )

        # Any original proposal omitted/deleted by reviewer -> rejected.
        for pid, op in orig_on_page.items():
            if pid not in seen_orig:
                change_seq += 1
                changes.append(
                    {
                        "change_id": f"chg_{change_seq:04d}",
                        "reviewer": reviewer,
                        "task_id": task_id,
                        "document_id": doc_id,
                        "proposal_id": pid,
                        "page": page,
                        "field": op["field"],
                        "action": "rejected",
                        "before_value": op.get("normalized_value") or op.get("raw_value"),
                        "after_value": None,
                        "before_bbox": [round(float(x), 2) for x in op["bbox"]],
                        "after_bbox": None,
                        "coordinate_system": "page_image_pixels",
                        "timestamp_utc": ts,
                        "notes": "Proposal removed by reviewer",
                    }
                )
    return changes
