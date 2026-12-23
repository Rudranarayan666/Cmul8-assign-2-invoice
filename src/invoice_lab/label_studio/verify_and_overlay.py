"""Verify offline Label Studio export schema/coordinate round-trip and render visual overlays."""

from __future__ import annotations

import json

import jsonschema
from PIL import Image, ImageDraw

from invoice_lab.config import LABEL_STUDIO_DIR, PROJECT_ROOT, RENDERED_DIR, REVIEW_DIR, SCHEMAS_DIR
from invoice_lab.layout.geometry import bbox_iou, label_studio_percent_to_pixels

FIELD_COLORS = {
    "invoice_number": "#1f77b4",
    "purchase_order_number": "#ff7f0e",
    "invoice_date": "#2ca02c",
    "due_date": "#d62728",
    "amount_due": "#9467bd",
    "total_amount": "#8c564b",
    "total_tax": "#e377c2",
}


def verify_and_render_overlays(doc_ids_for_overlay: tuple[str, ...] = ("jnkn0094", "fjvp0060", "frvp0060")) -> dict:
    schema = json.loads((SCHEMAS_DIR / "label_studio_task.schema.json").read_text(encoding="utf-8"))
    val = jsonschema.Draft202012Validator(schema)
    tasks = json.loads((LABEL_STUDIO_DIR / "import_tasks.json").read_text(encoding="utf-8"))
    orig: dict[str, dict] = {}
    for ln in (REVIEW_DIR / "original_proposals.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            o = json.loads(ln)
            orig[o["proposal_id"]] = o

    errs = 0
    rt_ok = 0
    rt_tot = 0
    out_ss = PROJECT_ROOT / "evidence" / "screenshots"
    out_ss.mkdir(parents=True, exist_ok=True)
    overlays = []

    for t in tasks:
        for e in val.iter_errors(t):
            print("SCHEMA ERR:", t["id"], e.message)
            errs += 1
        d = t["data"]
        pnum = int(d["page"])
        img_p = RENDERED_DIR / "dev" / d["document_id"] / f"page_{pnum:03d}.png"
        if not img_p.exists():
            raise FileNotFoundError(f"Missing rendered image: {img_p}")
        pw, ph = int(d["page_width"]), int(d["page_height"])
        for r in t["predictions"][0]["result"]:
            if r["type"] == "rectanglelabels":
                v = r["value"]
                assert 0.0 <= v["x"] <= 100.0
                assert 0.0 <= v["y"] <= 100.0
                assert 0.0 <= v["width"] <= 100.0
                assert 0.0 <= v["height"] <= 100.0
                px = label_studio_percent_to_pixels(v, pw, ph)
                ob = orig[r["id"]]["bbox"]
                rt_tot += 1
                if bbox_iou(px, ob) >= 0.99:
                    rt_ok += 1

        if pnum == 1 and d["document_id"] in doc_ids_for_overlay:
            im = Image.open(img_p).convert("RGB")
            draw = ImageDraw.Draw(im)
            for r in t["predictions"][0]["result"]:
                if r["type"] == "rectanglelabels":
                    fld = r["value"]["rectanglelabels"][0]
                    px = label_studio_percent_to_pixels(r["value"], pw, ph)
                    col = FIELD_COLORS[fld]
                    draw.rectangle(px, outline=col, width=4)
                    val_txt = str(orig[r["id"]]["normalized_value"] or orig[r["id"]]["raw_value"])
                    label_w = max(180, len(f"{fld}: {val_txt}") * 7 + 12)
                    top_y = max(0.0, px[1] - 20.0)
                    draw.rectangle([px[0], top_y, min(pw, px[0] + label_w), px[1]], fill=col)
                    draw.text((px[0] + 4, top_y + 3), f"{fld}: {val_txt}", fill="white")
            save_p = out_ss / f"dev_{d['document_id']}_p1_proposal_overlay.png"
            im.save(save_p)
            overlays.append(str(save_p.relative_to(PROJECT_ROOT).as_posix()))

    return {
        "tasks_validated": len(tasks),
        "schema_errors": errs,
        "coord_roundtrip_iou_ge_099": f"{rt_ok}/{rt_tot}",
        "overlays_written": overlays,
    }


if __name__ == "__main__":
    print(json.dumps(verify_and_render_overlays(), indent=2))
