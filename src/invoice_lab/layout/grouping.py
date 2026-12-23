"""Lightweight geometric layout layer: lines, blocks, rows, columns, and table/footer regions.

Preserves all original OCRWord instances, bounding boxes, and token IDs.
"""

from __future__ import annotations

from dataclasses import dataclass

from invoice_lab.layout.geometry import (
    horizontal_overlap_ratio,
    union_bboxes,
    vertical_overlap_ratio,
)
from invoice_lab.ocr.tesseract_engine import OCRWord


@dataclass
class TextLine:
    line_id: str
    page: int
    words: list[OCRWord]
    bbox: list[float]
    reading_order: int
    block_id: int
    row_id: int

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)

    @property
    def y_center(self) -> float:
        return 0.5 * (self.bbox[1] + self.bbox[3])

    @property
    def height(self) -> float:
        return max(1.0, self.bbox[3] - self.bbox[1])


@dataclass
class VisualRow:
    row_id: int
    page: int
    words: list[OCRWord]
    bbox: list[float]
    zone: str  # header / body / totals_footer

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)


@dataclass
class ColumnCluster:
    col_id: int
    x1: float
    x2: float
    x_center: float
    word_count: int


@dataclass
class PageLayout:
    document_id: str
    page: int
    page_width: int
    page_height: int
    words: list[OCRWord]
    lines: list[TextLine]
    rows: list[VisualRow]
    columns: list[ColumnCluster]
    word_to_line: dict[str, str]
    word_to_row: dict[str, int]
    word_to_col: dict[str, int]
    line_to_block: dict[str, int]


def _group_words_into_lines(words: list[OCRWord], page: int) -> list[TextLine]:
    if not words:
        return []
    # Sort top-to-bottom by y_center, then left-to-right.
    ordered = sorted(words, key=lambda w: (0.5 * (w.y1 + w.y2), w.x1))
    clusters: list[list[OCRWord]] = []
    cluster_boxes: list[list[float]] = []

    for w in ordered:
        wb = [w.x1, w.y1, w.x2, w.y2]
        wc_y = 0.5 * (w.y1 + w.y2)
        best_idx = -1
        best_dist = 1e9
        for i, cw in enumerate(clusters):
            cb = cluster_boxes[i]
            # Check vertical overlap or baseline proximity AND reasonable horizontal gap (avoid merging far columns).
            v_ov = vertical_overlap_ratio(wb, cb)
            c_y = 0.5 * (cb[1] + cb[3])
            c_h = max(1.0, cb[3] - cb[1])
            w_h = max(1.0, w.y2 - w.y1)
            avg_h = 0.5 * (c_h + w_h)
            if v_ov < 0.42 and abs(wc_y - c_y) > 0.55 * avg_h:
                continue
            # Require horizontal proximity to last word or cluster span (split wide column gaps).
            max_gap = max(2.8 * avg_h, 60.0)
            rightmost = max(x.x2 for x in cw)
            leftmost = min(x.x1 for x in cw)
            gap = min(abs(w.x1 - rightmost), abs(leftmost - w.x2))
            if w.x1 <= rightmost and w.x2 >= leftmost:
                gap = 0.0
            if gap > max_gap:
                continue
            dist = abs(wc_y - c_y) + 0.02 * gap
            if dist < best_dist:
                best_dist = dist
                best_idx = i
        if best_idx >= 0:
            clusters[best_idx].append(w)
            cluster_boxes[best_idx] = union_bboxes(
                [[x.x1, x.y1, x.x2, x.y2] for x in clusters[best_idx]]
            )
        else:
            clusters.append([w])
            cluster_boxes.append(wb)

    lines: list[TextLine] = []
    for cw in clusters:
        cw_sorted = sorted(cw, key=lambda x: x.x1)
        box = union_bboxes([[x.x1, x.y1, x.x2, x.y2] for x in cw_sorted])
        lines.append(
            TextLine(
                line_id="",
                page=page,
                words=cw_sorted,
                bbox=box,
                reading_order=0,
                block_id=-1,
                row_id=-1,
            )
        )
    lines.sort(key=lambda ln: (ln.bbox[1], ln.bbox[0]))
    for idx, ln in enumerate(lines, start=1):
        ln.reading_order = idx
        ln.line_id = f"p{page:03d}_l{idx:04d}"
    return lines


def _group_words_into_rows(words: list[OCRWord], page: int, page_height: int) -> list[VisualRow]:
    """Group words strictly by vertical row alignment (across columns)."""
    if not words:
        return []
    ordered = sorted(words, key=lambda w: (0.5 * (w.y1 + w.y2), w.x1))
    row_words: list[list[OCRWord]] = []
    row_boxes: list[list[float]] = []

    for w in ordered:
        wb = [w.x1, w.y1, w.x2, w.y2]
        wc_y = 0.5 * (w.y1 + w.y2)
        best_idx = -1
        best_dy = 1e9
        for i, rb in enumerate(row_boxes):
            rc_y = 0.5 * (rb[1] + rb[3])
            r_h = max(1.0, rb[3] - rb[1])
            w_h = max(1.0, w.y2 - w.y1)
            avg_h = 0.5 * (r_h + w_h)
            v_ov = vertical_overlap_ratio(wb, rb)
            if v_ov >= 0.45 or abs(wc_y - rc_y) <= 0.48 * avg_h:
                dy = abs(wc_y - rc_y)
                if dy < best_dy:
                    best_dy = dy
                    best_idx = i
        if best_idx >= 0:
            row_words[best_idx].append(w)
            row_boxes[best_idx] = union_bboxes([[x.x1, x.y1, x.x2, x.y2] for x in row_words[best_idx]])
        else:
            row_words.append([w])
            row_boxes.append(wb)

    rows: list[VisualRow] = []
    pairs = sorted(zip(row_words, row_boxes, strict=True), key=lambda p: p[1][1])
    totals_kw = {"total", "subtotal", "tax", "vat", "gst", "amount", "balance", "due", "payable", "grand"}
    for rid, (rws, rb) in enumerate(pairs, start=1):
        rws_sorted = sorted(rws, key=lambda x: x.x1)
        rel_y = 0.5 * (rb[1] + rb[3]) / max(float(page_height), 1.0)
        low_tokens = {w.text.lower().strip(":.,$") for w in rws_sorted}
        if rel_y < 0.34:
            zone = "header"
        elif rel_y >= 0.60 or (low_tokens & totals_kw and rel_y >= 0.45):
            zone = "totals_footer"
        else:
            zone = "body"
        rows.append(VisualRow(row_id=rid, page=page, words=rws_sorted, bbox=rb, zone=zone))
    return rows


def _group_lines_into_blocks(lines: list[TextLine], page_height: int) -> dict[str, int]:
    if not lines:
        return {}
    block_boxes: list[list[float]] = []
    block_members: list[list[TextLine]] = []
    for ln in lines:
        best = -1
        best_gap = 1e9
        for i, bb in enumerate(block_boxes):
            # Vertical gap small and some horizontal overlap.
            v_gap = ln.bbox[1] - bb[3]
            if v_gap > max(2.2 * ln.height, 0.03 * page_height):
                continue
            if v_gap < -ln.height * 0.5:
                continue
            h_ov = horizontal_overlap_ratio(ln.bbox, bb)
            if h_ov < 0.25:
                continue
            if v_gap < best_gap:
                best_gap = v_gap
                best = i
        if best >= 0:
            block_members[best].append(ln)
            block_boxes[best] = union_bboxes([m.bbox for m in block_members[best]])
        else:
            block_members.append([ln])
            block_boxes.append(list(ln.bbox))

    line_to_block: dict[str, int] = {}
    for bid, members in enumerate(block_members, start=1):
        for ln in members:
            ln.block_id = bid
            line_to_block[ln.line_id] = bid
    return line_to_block


def _detect_columns(words: list[OCRWord], page_width: int) -> tuple[list[ColumnCluster], dict[str, int]]:
    if not words:
        return [], {}
    # Cluster words by x_center tolerance (4.5% of page width).
    tol = max(35.0, 0.045 * page_width)
    # Use greedy median/mean clustering sorted left-to-right.
    ordered = sorted(words, key=lambda w: w.x1)
    clusters: list[list[OCRWord]] = []
    centers: list[float] = []
    for w in ordered:
        wc = w.x1
        best = -1
        best_d = 1e9
        for i, cx in enumerate(centers):
            d = abs(wc - cx)
            if d <= tol and d < best_d:
                best_d = d
                best = i
        if best >= 0:
            clusters[best].append(w)
            centers[best] = sum(x.x1 for x in clusters[best]) / len(clusters[best])
        else:
            clusters.append([w])
            centers.append(wc)

    cols: list[ColumnCluster] = []
    word_to_col: dict[str, int] = {}
    for cid, cw in enumerate(clusters, start=1):
        x1 = min(w.x1 for w in cw)
        x2 = max(w.x2 for w in cw)
        xc = 0.5 * (x1 + x2)
        cols.append(ColumnCluster(col_id=cid, x1=x1, x2=x2, x_center=xc, word_count=len(cw)))
        for w in cw:
            word_to_col[w.token_id] = cid
    return cols, word_to_col


def build_page_layout(
    document_id: str,
    page: int,
    page_width: int,
    page_height: int,
    words: list[OCRWord],
) -> PageLayout:
    lines = _group_words_into_lines(words, page)
    rows = _group_words_into_rows(words, page, page_height)
    line_to_block = _group_lines_into_blocks(lines, page_height)
    columns, word_to_col = _detect_columns(words, page_width)

    word_to_line: dict[str, str] = {}
    for ln in lines:
        for w in ln.words:
            word_to_line[w.token_id] = ln.line_id

    word_to_row: dict[str, int] = {}
    for r in rows:
        for w in r.words:
            word_to_row[w.token_id] = r.row_id

    for ln in lines:
        if ln.words:
            rids = [word_to_row.get(w.token_id, -1) for w in ln.words]
            ln.row_id = max(set(rids), key=rids.count)

    return PageLayout(
        document_id=document_id,
        page=page,
        page_width=page_width,
        page_height=page_height,
        words=words,
        lines=lines,
        rows=rows,
        columns=columns,
        word_to_line=word_to_line,
        word_to_row=word_to_row,
        word_to_col=word_to_col,
        line_to_block=line_to_block,
    )
