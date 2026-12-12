"""Building annotation files (``cv.annotation.v1``; ``docs/cv/CV-ANNOTATION-SPEC.md``, cv.eval.v2 §4).

One label file per image window records what two different people drew, independently of any model: a first pass, a
review, and the adjudication of every box they disagree on. The final boxes are *derived* from those three records,
never stored separately, so a label cannot exist without its review trail. Nothing here creates or repairs a label.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from fractions import Fraction
from typing import Any, Final

from aether.cv.canonical import canonical_sha256

ANNOTATION_VERSION: Final = "cv.annotation.v1"
CLASS: Final = "building"
IGNORE_SIDE_M: Final = 4.0  # cv.eval.v2 §4: shorter side < 4 m → neither TP nor FP
AGREEMENT_IOU: Final = Fraction(1, 2)
NEAR_DUPLICATE_IOU: Final = Fraction(9, 10)
MAX_OBJECTS: Final = 5000
# Scene-level confuser regions (cv.eval.v2 §4). They describe surfaces and structures, never vehicles or people, and
# are used only to break down false positives. They are never exported as training classes.
CONFUSER_CATEGORIES: Final = frozenset(
    {
        "agricultural_structure",
        "carport",
        "container_yard",
        "greenhouse",
        "parking_lot",
        "rock_outcrop",
        "solar_farm",
        "storage_tank",
        "tent",
    }
)
_PERSON = re.compile(r"^ann-[a-z0-9]{2,32}$")  # pseudonymous IDs (cv.eval.v2 §4)
_HEX64 = re.compile(r"^[0-9a-f]{64}$")

BoxQ = tuple[int, int, int, int]  # xmin, ymin, xmax, ymax in hundredths of a window pixel


class DatasetError(Exception):
    """The dataset, a label or an evaluation input is not acceptable. ``code`` is stable; nothing is repaired."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


def iou(a: BoxQ, b: BoxQ) -> Fraction:
    ix, iy = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if ix <= 0 or iy <= 0:
        return Fraction(0)
    inter = ix * iy
    return Fraction(inter, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def match_boxes(a: Sequence[BoxQ], b: Sequence[BoxQ], thr: Fraction = AGREEMENT_IOU) -> list[tuple[int, int]]:
    """Deterministic one-to-one pairs with IoU ≥ thr: highest IoU first, ties by index."""
    cand = sorted((-v, i, j) for i, x in enumerate(a) for j, y in enumerate(b) if (v := iou(x, y)) >= thr)
    used_a: set[int] = set()
    used_b: set[int] = set()
    out = []
    for _, i, j in cand:
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            out.append((i, j))
    return sorted(out)


@dataclass(frozen=True)
class Label:
    window_sha256: str
    item_id: str
    annotator: str
    reviewer: str
    first_date: str
    review_date: str
    first: tuple[BoxQ, ...]
    review: tuple[BoxQ, ...]
    confusers: tuple[tuple[str, BoxQ], ...]
    final: tuple[BoxQ, ...]
    agreed: int  # first/review pairs at IoU ≥ 0.5
    label_sha256: str


def _bad(code: str, msg: str) -> DatasetError:
    return DatasetError(code, msg)


def _keys(d: Any, want: set[str], where: str) -> Mapping[str, Any]:
    if not isinstance(d, dict) or set(d) != want:
        raise _bad("label_malformed", f"{where} must have exactly the keys {sorted(want)}")
    return d


def _box(raw: Any, w: int, h: int) -> BoxQ:
    if not isinstance(raw, list) or len(raw) != 4 or any(isinstance(v, bool) or not isinstance(v, int) for v in raw):
        raise _bad("box_malformed", "box_q must be four integers (hundredths of a pixel)")
    x0, y0, x1, y1 = raw
    if x1 <= x0 or y1 <= y0:
        raise _bad("box_degenerate", f"box {raw} has no positive area")
    if x0 < 0 or y0 < 0 or x1 > w * 100 or y1 > h * 100:
        raise _bad("box_out_of_bounds", f"box {raw} leaves the {w} × {h} px window")
    return x0, y0, x1, y1


def _pass(raw: Any, where: str, w: int, h: int) -> tuple[str, str, tuple[BoxQ, ...], tuple[tuple[str, BoxQ], ...]]:
    d = _keys(raw, {"annotator", "date", "objects"}, where)
    if not isinstance(d["annotator"], str) or not _PERSON.match(d["annotator"]):
        raise _bad("annotator_invalid", f"{where}.annotator must be a pseudonymous ID such as 'ann-01'")
    try:
        day = date.fromisoformat(d["date"]).isoformat()
    except (TypeError, ValueError):
        raise _bad("annotation_date_invalid", f"{where}.date must be an ISO date") from None
    if not isinstance(d["objects"], list) or len(d["objects"]) > MAX_OBJECTS:
        raise _bad("annotation_count_invalid", f"{where}.objects must be a list of at most {MAX_OBJECTS}")
    boxes: list[BoxQ] = []
    confusers: list[tuple[str, BoxQ]] = []
    for o in d["objects"]:
        if not isinstance(o, dict) or "class" not in o:
            raise _bad("label_malformed", f"{where}: every object needs a class")
        if o["class"] == CLASS:
            boxes.append(_box(_keys(o, {"class", "box_q"}, where)["box_q"], w, h))
        elif o["class"] == "confuser":
            c = _keys(o, {"class", "category", "box_q"}, where)
            if c["category"] not in CONFUSER_CATEGORIES:
                raise _bad("class_invalid", f"{where}: confuser category {c['category']!r} is not in the specification")
            confusers.append((c["category"], _box(c["box_q"], w, h)))
        else:
            raise _bad("class_invalid", f"{where}: class {o['class']!r} is not allowed (only 'building' and 'confuser')")
    for i, a in enumerate(boxes):
        if any(iou(a, b) >= NEAR_DUPLICATE_IOU for b in boxes[i + 1 :]):
            raise _bad("annotation_duplicate", f"{where}: box {list(a)} is drawn more than once (IoU ≥ {NEAR_DUPLICATE_IOU})")
    return d["annotator"], day, tuple(boxes), tuple(sorted(confusers))


def parse_label(raw: bytes, *, width: int, height: int, window_sha256: str, item_id: str) -> Label:
    """Strictly parse one label file against the window it claims to describe."""
    try:
        d = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise _bad("label_malformed", "label file is not UTF-8 JSON") from None
    keys = {"annotation_version", "method", "item_id", "window_sha256", "width", "height", "first_pass", "review", "adjudication"}
    d = _keys(d, keys, "label")
    if d["annotation_version"] != ANNOTATION_VERSION:
        raise _bad("label_malformed", f"annotation_version must be {ANNOTATION_VERSION}")
    if d["method"] != "manual":
        raise _bad("label_not_manual", "labels must be drawn by people from the pixels (method 'manual')")
    if not isinstance(d["window_sha256"], str) or not _HEX64.match(d["window_sha256"]):
        raise _bad("label_malformed", "window_sha256 must be 64 lowercase hex characters")
    if (d["window_sha256"], d["item_id"], d["width"], d["height"]) != (window_sha256, item_id, width, height):
        raise _bad("label_image_mismatch", "the label describes a different window")
    who1, day1, first, _ = _pass(d["first_pass"], "first_pass", width, height)
    who2, day2, review, confusers = _pass(d["review"], "review", width, height)
    if who1 == who2:
        raise _bad("reviewer_not_independent", "first pass and review must be done by two different people")
    if day2 < day1:
        raise _bad("annotation_date_invalid", "the review predates the first pass")
    pairs = match_boxes(first, review)
    open_items = {("first_pass", i) for i in range(len(first))} - {("first_pass", i) for i, _ in pairs}
    open_items |= {("review", j) for j in range(len(review))} - {("review", j) for _, j in pairs}
    if not isinstance(d["adjudication"], list):
        raise _bad("label_malformed", "adjudication must be a list")
    decided: dict[tuple[str, int], str] = {}
    for e in d["adjudication"]:
        e = _keys(e, {"pass", "index", "decision", "reason"}, "adjudication")
        key = (e["pass"], e["index"])
        if type(e["index"]) is not int or key not in open_items or key in decided:
            raise _bad("adjudication_invalid", f"{key} is not an open disagreement, or is decided twice")
        if e["decision"] not in ("keep", "drop") or not isinstance(e["reason"], str) or not e["reason"].strip():
            raise _bad("adjudication_invalid", "a decision is 'keep' or 'drop' with a written reason")
        decided[key] = e["decision"]
    if set(decided) != open_items:
        raise _bad("adjudication_incomplete", f"{len(open_items - set(decided))} disagreement(s) are unresolved")
    # Where both passes found the building, the reviewer's box is final.
    final = [review[j] for _, j in pairs]
    final += [(first if p == "first_pass" else review)[i] for (p, i), v in decided.items() if v == "keep"]
    return Label(
        window_sha256=window_sha256,
        item_id=item_id,
        annotator=who1,
        reviewer=who2,
        first_date=day1,
        review_date=day2,
        first=first,
        review=review,
        confusers=confusers,
        final=tuple(sorted(final)),
        agreed=len(pairs),
        label_sha256=canonical_sha256(d),
    )


def is_ignored(box: BoxQ, gsd_x: float, gsd_y: float) -> bool:
    return min((box[2] - box[0]) / 100 * gsd_x, (box[3] - box[1]) / 100 * gsd_y) < IGNORE_SIDE_M


def agreement(labels: Sequence[Label]) -> dict[str, Any]:
    """Box F1 at IoU 0.5 between first pass and review, pooled over all windows. Undefined (None) with no boxes."""
    n1, n2 = sum(len(x.first) for x in labels), sum(len(x.review) for x in labels)
    tp = sum(x.agreed for x in labels)
    return {
        "metric": "box_f1_iou_0.5.first_pass_vs_review",
        "first_pass_boxes": n1,
        "review_boxes": n2,
        "matched": tp,
        "f1": None if n1 + n2 == 0 else 2 * tp / (n1 + n2),
    }
