"""Programmatic reward for detailed-prompt -> SVG logo generations.

The assignment's hidden metric is not available, so this reward is deliberately
conservative: it rewards valid, safe, centered SVG logos with a moderate number
of visual elements, a compact palette, and some prompt-conditioned evidence.

The public entry points are:

- score_svg(prompt, svg): returns a JSON-serializable dict with components.
- reward_score(prompt, svg): returns only the scalar score in [0, 1].
"""

from __future__ import annotations

import argparse
import colorsys
import json
import math
import re
import statistics
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


SVG_RE = re.compile(r"<svg\b[\s\S]*?</svg>", re.IGNORECASE)
NUMBER_RE = re.compile(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?")
HEX_RE = re.compile(r"#(?:[0-9a-fA-F]{3,4}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})\b")
URL_REF_RE = re.compile(r"url\(\s*['\"]?(?!#)", re.IGNORECASE)

SAFE_TAGS = {
    "svg",
    "defs",
    "g",
    "path",
    "circle",
    "ellipse",
    "rect",
    "polygon",
    "polyline",
    "line",
    "linearGradient",
    "radialGradient",
    "stop",
    "clipPath",
    "mask",
    "use",
    "filter",
    "feGaussianBlur",
    "feOffset",
    "feBlend",
    "feColorMatrix",
    "feComponentTransfer",
    "feFuncR",
    "feFuncG",
    "feFuncB",
    "feFuncA",
    "feMerge",
    "feMergeNode",
    "feMorphology",
    "feDropShadow",
}

GRAPHIC_TAGS = {"path", "circle", "ellipse", "rect", "polygon", "polyline", "line", "use"}
GEOMETRY_ATTRS = {
    "x",
    "y",
    "cx",
    "cy",
    "r",
    "rx",
    "ry",
    "width",
    "height",
    "x1",
    "y1",
    "x2",
    "y2",
    "points",
    "d",
    "viewBox",
    "transform",
}
COLOR_ATTRS = {"fill", "stroke", "stop-color", "color", "flood-color", "lighting-color"}

COMPONENT_WEIGHTS = {
    "structure": 0.22,
    "safety": 0.12,
    "geometry": 0.17,
    "palette": 0.16,
    "prompt_alignment": 0.23,
    "anti_degenerate": 0.10,
}

COLOR_KEYWORDS = {
    "white": {"white", "cream", "off-white", "ivory", "pale", "light"},
    "black": {"black", "charcoal", "ink"},
    "gray": {"gray", "grey", "silver", "slate"},
    "blue": {"blue", "navy", "azure", "cyan"},
    "teal": {"teal", "turquoise", "aqua"},
    "green": {"green", "leaf", "sage", "olive", "forest", "mint"},
    "yellow": {"yellow", "gold", "golden", "mustard", "amber"},
    "orange": {"orange", "coral", "peach"},
    "red": {"red", "crimson", "rose", "pink", "magenta"},
    "purple": {"purple", "violet", "lavender"},
    "brown": {"brown", "walnut", "tan", "beige", "wood", "wooden"},
}

NAMED_COLORS = {
    "black": "#000000",
    "white": "#ffffff",
    "red": "#ff0000",
    "green": "#008000",
    "blue": "#0000ff",
    "yellow": "#ffff00",
    "orange": "#ffa500",
    "purple": "#800080",
    "pink": "#ffc0cb",
    "brown": "#8b4513",
    "gray": "#808080",
    "grey": "#808080",
    "navy": "#000080",
    "teal": "#008080",
    "cyan": "#00ffff",
    "gold": "#ffd700",
    "transparent": "none",
    "none": "none",
}


def _local_name(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _extract_svg(text: str) -> tuple[str | None, bool, int]:
    if not isinstance(text, str):
        return None, False, 0
    matches = list(SVG_RE.finditer(text))
    if not matches:
        return None, False, 0
    svg = matches[0].group(0)
    exact = text.strip() == svg.strip()
    return svg, exact, len(matches)


def _iter_nodes(root: ET.Element) -> Iterable[ET.Element]:
    yield root
    yield from root.iter()


def _all_elements(root: ET.Element) -> list[ET.Element]:
    # root.iter() already includes root; keep one copy only.
    return list(root.iter())


def _parse_float_list(text: str) -> list[float]:
    values: list[float] = []
    for match in NUMBER_RE.finditer(text):
        try:
            value = float(match.group(0))
        except ValueError:
            continue
        if math.isfinite(value):
            values.append(value)
    return values


def _normalize_hex(value: str) -> str | None:
    value = value.strip()
    if not value.startswith("#"):
        return None
    body = value[1:]
    if len(body) in (3, 4):
        body = "".join(ch * 2 for ch in body[:3])
    elif len(body) in (6, 8):
        body = body[:6]
    else:
        return None
    try:
        int(body, 16)
    except ValueError:
        return None
    return "#" + body.lower()


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int] | None:
    norm = _normalize_hex(hex_color)
    if not norm:
        return None
    return int(norm[1:3], 16), int(norm[3:5], 16), int(norm[5:7], 16)


def _color_category(rgb: tuple[int, int, int]) -> str:
    r, g, b = (v / 255.0 for v in rgb)
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    hue = h * 360.0
    if s < 0.10:
        if v > 0.88:
            return "white"
        if v < 0.18:
            return "black"
        return "gray"
    if 18 <= hue <= 48 and v < 0.72 and s > 0.25:
        return "brown"
    if hue < 12 or hue >= 345:
        return "red"
    if hue < 38:
        return "orange"
    if hue < 66:
        return "yellow"
    if hue < 145:
        return "green"
    if hue < 190:
        return "teal"
    if hue < 255:
        return "blue"
    if hue < 315:
        return "purple"
    return "red"


def _extract_colors(root: ET.Element, raw_svg: str) -> tuple[set[str], Counter[str]]:
    colors: set[str] = set()
    categories: Counter[str] = Counter()

    for hex_value in HEX_RE.findall(raw_svg):
        norm = _normalize_hex(hex_value)
        if norm:
            colors.add(norm)

    for node in _all_elements(root):
        for attr, value in node.attrib.items():
            attr_name = _local_name(attr)
            if attr_name not in COLOR_ATTRS and attr_name != "style":
                continue
            if value.strip().lower() in NAMED_COLORS:
                mapped = NAMED_COLORS[value.strip().lower()]
                if mapped != "none":
                    colors.add(mapped)
            if attr_name == "style":
                for _, color_value in re.findall(
                    r"(fill|stroke|stop-color)\s*:\s*([^;]+)", value, flags=re.IGNORECASE
                ):
                    lowered = color_value.strip().lower()
                    if lowered in NAMED_COLORS and NAMED_COLORS[lowered] != "none":
                        colors.add(NAMED_COLORS[lowered])

    for color in colors:
        rgb = _hex_to_rgb(color)
        if rgb:
            categories[_color_category(rgb)] += 1
    return colors, categories


def _score_structure(svg_text: str | None, exact_svg: bool, match_count: int, root: ET.Element | None) -> tuple[float, list[str]]:
    reasons: list[str] = []
    if svg_text is None or root is None:
        return 0.0, ["missing_or_unparseable_svg"]

    score = 0.25
    if _local_name(root.tag) == "svg":
        score += 0.15
    else:
        reasons.append("root_is_not_svg")

    view_box = root.attrib.get("viewBox") or root.attrib.get("viewbox")
    if view_box:
        values = _parse_float_list(view_box)
        if len(values) == 4:
            score += 0.18
            if all(abs(a - b) < 1e-6 for a, b in zip(values, [0, 0, 256, 256])):
                score += 0.12
            else:
                reasons.append("viewBox_not_0_0_256_256")
        else:
            reasons.append("malformed_viewBox")
    else:
        reasons.append("missing_viewBox")

    if "xmlns" in root.attrib or "}" in root.tag:
        score += 0.08
    else:
        reasons.append("missing_xmlns")

    if exact_svg:
        score += 0.12
    else:
        reasons.append("extra_text_or_code_fence")

    if match_count == 1:
        score += 0.10
    else:
        reasons.append("multiple_svg_documents")

    return _clamp(score), reasons


def _score_safety(root: ET.Element | None, raw_svg: str) -> tuple[float, list[str]]:
    if root is None:
        return 0.0, ["unparseable_svg"]

    reasons: list[str] = []
    tags = [_local_name(node.tag) for node in _all_elements(root)]
    unsafe = sorted({tag for tag in tags if tag not in SAFE_TAGS})
    score = 1.0
    if unsafe:
        score -= min(0.55, 0.12 * len(unsafe))
        reasons.append("unsupported_tags:" + ",".join(unsafe[:8]))

    lowered = raw_svg.lower()
    if any(token in lowered for token in ("<script", "<foreignobject", "javascript:", "onload=", "onclick=")):
        score -= 0.55
        reasons.append("active_or_script_content")
    external_href = re.search(r"(?:xlink:)?href\s*=\s*['\"](?!#)", raw_svg, flags=re.IGNORECASE)
    if "<image" in lowered or external_href:
        score -= 0.25
        reasons.append("external_or_image_reference")
    if URL_REF_RE.search(raw_svg):
        score -= 0.30
        reasons.append("external_url_reference")

    return _clamp(score), reasons


def _score_geometry(root: ET.Element | None) -> tuple[float, dict[str, Any], list[str]]:
    if root is None:
        return 0.0, {"graphic_elements": 0}, ["unparseable_svg"]

    reasons: list[str] = []
    elements = _all_elements(root)
    graphic_elements = [node for node in elements if _local_name(node.tag) in GRAPHIC_TAGS]
    tag_counts = Counter(_local_name(node.tag) for node in elements)

    count = len(graphic_elements)
    if count == 0:
        return 0.0, {"graphic_elements": 0, "tag_counts": dict(tag_counts)}, ["no_graphic_elements"]
    if count < 4:
        count_score = 0.35 + 0.12 * count
        reasons.append("too_few_graphic_elements")
    elif count <= 45:
        count_score = 1.0
    elif count <= 85:
        count_score = 0.82
    else:
        count_score = 0.55
        reasons.append("too_many_graphic_elements")

    coords: list[float] = []
    for node in elements:
        for attr, value in node.attrib.items():
            attr_name = _local_name(attr)
            if attr_name in GEOMETRY_ATTRS:
                coords.extend(_parse_float_list(value))

    if not coords:
        bounds_score = 0.45
        spread_score = 0.30
        reasons.append("no_numeric_geometry")
    else:
        sane_values = [value for value in coords if abs(value) <= 20000]
        if len(sane_values) < len(coords):
            reasons.append("extreme_numeric_values")
        coord_like = [value for value in sane_values if abs(value) > 1e-9 or value == 0]
        in_frame = [value for value in coord_like if -64 <= value <= 320]
        bounds_score = len(in_frame) / max(1, len(coord_like))
        bounds_score = 0.35 + 0.65 * bounds_score

        xs_ys = [value for value in coord_like if -1000 <= value <= 1000]
        if len(xs_ys) >= 4:
            spread = max(xs_ys) - min(xs_ys)
            spread_score = _clamp(spread / 180.0)
            if spread < 35:
                reasons.append("tiny_or_collapsed_geometry")
        else:
            spread_score = 0.55

    filled_paths = 0
    closed_filled_paths = 0
    for node in graphic_elements:
        if _local_name(node.tag) != "path":
            continue
        d = node.attrib.get("d", "")
        fill = (node.attrib.get("fill") or "").strip().lower()
        if fill and fill != "none":
            filled_paths += 1
            if re.search(r"[zZ]\s*$", d):
                closed_filled_paths += 1
    if filled_paths:
        path_close_score = 0.55 + 0.45 * (closed_filled_paths / filled_paths)
    else:
        path_close_score = 0.85

    score = (
        0.35 * count_score
        + 0.30 * bounds_score
        + 0.20 * spread_score
        + 0.15 * path_close_score
    )
    details = {
        "graphic_elements": count,
        "tag_counts": dict(tag_counts),
        "coordinate_count": len(coords),
        "bounds_score": round(bounds_score, 4),
        "spread_score": round(spread_score, 4),
        "filled_paths": filled_paths,
        "closed_filled_paths": closed_filled_paths,
    }
    return _clamp(score), details, reasons


def _score_palette(root: ET.Element | None, raw_svg: str) -> tuple[float, dict[str, Any], list[str]]:
    if root is None:
        return 0.0, {"colors": []}, ["unparseable_svg"]

    reasons: list[str] = []
    colors, categories = _extract_colors(root, raw_svg)
    color_count = len(colors)

    if color_count == 0:
        color_count_score = 0.15
        reasons.append("no_explicit_colors")
    elif 3 <= color_count <= 10:
        color_count_score = 1.0
    elif color_count in (1, 2):
        color_count_score = 0.55 + 0.18 * color_count
        reasons.append("very_small_palette")
    elif color_count <= 16:
        color_count_score = 0.78
    else:
        color_count_score = 0.48
        reasons.append("overlarge_palette")

    has_fill = False
    has_stroke = False
    for node in _all_elements(root):
        fill = (node.attrib.get("fill") or "").strip().lower()
        stroke = (node.attrib.get("stroke") or "").strip().lower()
        has_fill = has_fill or bool(fill and fill != "none")
        has_stroke = has_stroke or bool(stroke and stroke != "none")
    style_score = 0.65 + 0.18 * has_fill + 0.17 * has_stroke

    non_neutral = sum(count for cat, count in categories.items() if cat not in {"white", "black", "gray"})
    if color_count > 0 and non_neutral == 0:
        harmony_score = 0.45
        reasons.append("neutral_only_palette")
    elif color_count > 0 and max(categories.values(), default=0) / max(1, sum(categories.values())) > 0.78:
        harmony_score = 0.72
        reasons.append("one_note_palette")
    else:
        harmony_score = 1.0

    score = 0.45 * color_count_score + 0.25 * style_score + 0.30 * harmony_score
    details = {
        "colors": sorted(colors),
        "color_count": color_count,
        "color_categories": dict(categories),
        "has_fill": has_fill,
        "has_stroke": has_stroke,
    }
    return _clamp(score), details, reasons


def _prompt_expected_colors(prompt: str) -> set[str]:
    prompt_l = prompt.lower()
    expected: set[str] = set()
    for category, words in COLOR_KEYWORDS.items():
        if any(word in prompt_l for word in words):
            expected.add(category)
    return expected


def _prompt_shape_expectations(prompt: str) -> dict[str, str]:
    p = prompt.lower()
    checks: dict[str, str] = {}
    if any(word in p for word in ("circle", "circular", "disc", "disk", "medallion", "coin", "round")):
        checks["circle_or_ellipse"] = "circle/round/badge cue"
    if any(word in p for word in ("square", "rounded-square", "rounded square", "rectangle", "badge")):
        checks["rect"] = "square/rectangle/badge cue"
    if any(word in p for word in ("ring", "outline", "border", "rim", "stroke", "linework")):
        checks["stroke"] = "outline/stroke cue"
    if any(word in p for word in ("dot", "dots", "bubble", "bubbles", "ticks")):
        checks["many_circles"] = "dot/bubble/tick cue"
    if any(word in p for word in ("ray", "rays", "sun", "spark", "sparkle", "star")):
        checks["angular_or_line"] = "ray/spark/star cue"
    if any(word in p for word in ("arrow", "roof", "house", "triangle", "column")):
        checks["path_or_polygon"] = "architectural/angular cue"
    if any(word in p for word in ("leaf", "sprout", "plant", "hand", "swirl", "ribbon", "brush", "bottle", "nut")):
        checks["path"] = "organic icon cue"
    if "gradient-free" in p or "no gradient" in p or "gradient free" in p:
        checks["no_gradient"] = "prompt forbids gradient"
    elif "gradient" in p:
        checks["gradient"] = "gradient cue"
    if "text" in p or "letter" in p or "word" in p:
        if "unlettered" not in p and "without text" not in p:
            checks["text"] = "text/letter cue"
    if "unlettered" in p or "without text" in p or "no text" in p:
        checks["no_text"] = "prompt forbids text"
    return checks


def _score_prompt_alignment(prompt: str, root: ET.Element | None, raw_svg: str) -> tuple[float, dict[str, Any], list[str]]:
    if root is None:
        return 0.0, {}, ["unparseable_svg"]

    reasons: list[str] = []
    colors, categories = _extract_colors(root, raw_svg)
    expected_colors = _prompt_expected_colors(prompt)
    output_categories = set(categories)
    if expected_colors:
        # Teal often satisfies green/blue visual language and vice versa.
        expanded_output = set(output_categories)
        if "teal" in output_categories:
            expanded_output.update({"green", "blue"})
        if "green" in output_categories:
            expanded_output.add("teal")
        if "yellow" in output_categories:
            expanded_output.add("orange")
        if "orange" in output_categories:
            expanded_output.add("yellow")
        matched = expected_colors & expanded_output
        color_score = len(matched) / len(expected_colors)
        missing_colors = sorted(expected_colors - expanded_output)
        if missing_colors:
            reasons.append("missing_prompt_colors:" + ",".join(missing_colors))
    else:
        matched = set()
        color_score = 1.0
        missing_colors = []

    tags = Counter(_local_name(node.tag) for node in _all_elements(root))
    has_stroke = any(
        (node.attrib.get("stroke") or "").strip().lower() not in {"", "none"}
        for node in _all_elements(root)
    )
    has_gradient = tags["linearGradient"] + tags["radialGradient"] > 0
    has_text = tags["text"] > 0
    checks = _prompt_shape_expectations(prompt)
    hits: dict[str, bool] = {}
    for key in checks:
        if key == "circle_or_ellipse":
            hits[key] = tags["circle"] + tags["ellipse"] >= 1
        elif key == "rect":
            hits[key] = tags["rect"] >= 1
        elif key == "stroke":
            hits[key] = has_stroke or tags["line"] >= 1
        elif key == "many_circles":
            hits[key] = tags["circle"] >= 3
        elif key == "angular_or_line":
            hits[key] = tags["line"] + tags["polygon"] + tags["path"] >= 1
        elif key == "path_or_polygon":
            hits[key] = tags["path"] + tags["polygon"] + tags["line"] >= 1
        elif key == "path":
            hits[key] = tags["path"] >= 1
        elif key == "gradient":
            hits[key] = has_gradient
        elif key == "no_gradient":
            hits[key] = not has_gradient
        elif key == "text":
            hits[key] = has_text
        elif key == "no_text":
            hits[key] = not has_text
        else:
            hits[key] = True

    if hits:
        shape_score = sum(1 for ok in hits.values() if ok) / len(hits)
        missed = [checks[key] for key, ok in hits.items() if not ok]
        if missed:
            reasons.append("missing_shape_evidence:" + ";".join(missed[:5]))
    else:
        shape_score = 1.0
        missed = []

    # Reward use of at least one prompt-specific color literal when prompts give
    # exact hex colors. This is a small bonus, not a hard requirement.
    prompt_hex = {_normalize_hex(value) for value in HEX_RE.findall(prompt)}
    prompt_hex = {value for value in prompt_hex if value}
    exact_hex_matches = sorted(prompt_hex & colors)
    if prompt_hex:
        exact_hex_score = len(exact_hex_matches) / len(prompt_hex)
    else:
        exact_hex_score = 1.0

    score = 0.45 * color_score + 0.45 * shape_score + 0.10 * exact_hex_score
    details = {
        "expected_color_categories": sorted(expected_colors),
        "output_color_categories": sorted(output_categories),
        "matched_color_categories": sorted(matched),
        "missing_color_categories": missing_colors,
        "shape_checks": hits,
        "prompt_hex_colors": sorted(prompt_hex),
        "exact_hex_matches": exact_hex_matches,
    }
    return _clamp(score), details, reasons


def _score_anti_degenerate(raw_output: str, svg_text: str | None, root: ET.Element | None) -> tuple[float, list[str]]:
    reasons: list[str] = []
    text = raw_output or ""
    score = 1.0
    stripped = text.strip()
    if not stripped:
        return 0.0, ["empty_output"]
    if "```" in text:
        score -= 0.20
        reasons.append("markdown_fence")
    if any(token in text.lower() for token in ("i cannot", "as an ai", "placeholder", "todo")):
        score -= 0.35
        reasons.append("prose_or_placeholder")
    if svg_text:
        length = len(svg_text)
        if length < 350:
            score -= 0.30
            reasons.append("very_short_svg")
        elif length > 9000:
            score -= 0.18
            reasons.append("very_long_svg")

        # Detect repeated snippets such as many identical circles from a stuck decoder.
        chunks = re.findall(r"<[^>]+>", svg_text)
        if len(chunks) >= 8:
            most_common = Counter(chunks).most_common(1)[0][1]
            if most_common / len(chunks) > 0.35:
                score -= 0.25
                reasons.append("repeated_identical_elements")

    if root is not None:
        tags = Counter(_local_name(node.tag) for node in _all_elements(root))
        total_graphics = sum(tags[tag] for tag in GRAPHIC_TAGS)
        if total_graphics and max(tags[tag] for tag in GRAPHIC_TAGS) / total_graphics > 0.82 and total_graphics > 12:
            score -= 0.15
            reasons.append("single_shape_spam")

    return _clamp(score), reasons


def score_svg(prompt: str, svg: str) -> dict[str, Any]:
    """Return a scalar reward and component diagnostics for one generated SVG."""

    svg_text, exact_svg, match_count = _extract_svg(svg)
    root: ET.Element | None = None
    parse_error: str | None = None
    if svg_text is not None:
        try:
            root = ET.fromstring(svg_text)
        except ET.ParseError as exc:
            parse_error = str(exc)

    structure, structure_reasons = _score_structure(svg_text, exact_svg, match_count, root)
    safety, safety_reasons = _score_safety(root, svg_text or svg or "")
    geometry, geometry_details, geometry_reasons = _score_geometry(root)
    palette, palette_details, palette_reasons = _score_palette(root, svg_text or svg or "")
    alignment, alignment_details, alignment_reasons = _score_prompt_alignment(prompt or "", root, svg_text or svg or "")
    anti_degenerate, anti_reasons = _score_anti_degenerate(svg or "", svg_text, root)

    components = {
        "structure": structure,
        "safety": safety,
        "geometry": geometry,
        "palette": palette,
        "prompt_alignment": alignment,
        "anti_degenerate": anti_degenerate,
    }
    raw_total = sum(COMPONENT_WEIGHTS[name] * components[name] for name in COMPONENT_WEIGHTS)

    # An unparsable/non-SVG answer should never receive a deceptively high score
    # from string-level heuristics.
    if root is None:
        raw_total = min(raw_total, 0.18)
    else:
        graphic_count = int(geometry_details.get("graphic_elements", 0))
        if graphic_count == 0:
            raw_total = min(raw_total, 0.30)
        elif graphic_count < 3:
            raw_total = min(raw_total, 0.62)

    reasons = {
        "structure": structure_reasons,
        "safety": safety_reasons,
        "geometry": geometry_reasons,
        "palette": palette_reasons,
        "prompt_alignment": alignment_reasons,
        "anti_degenerate": anti_reasons,
    }
    return {
        "score": round(_clamp(raw_total), 6),
        "components": {key: round(value, 6) for key, value in components.items()},
        "weights": COMPONENT_WEIGHTS,
        "details": {
            "parse_error": parse_error,
            "match_count": match_count,
            "exact_svg": exact_svg,
            "geometry": geometry_details,
            "palette": palette_details,
            "prompt_alignment": alignment_details,
        },
        "reasons": reasons,
    }


def reward_score(prompt: str, svg: str) -> float:
    return float(score_svg(prompt, svg)["score"])


def score_chat_record(record: dict[str, Any], assistant_index: int = 2) -> dict[str, Any]:
    messages = record.get("messages", [])
    prompt = ""
    output = ""
    for message in messages:
        if message.get("role") == "user":
            prompt = message.get("content", "")
        if message.get("role") == "assistant":
            output = message.get("content", "")
    if assistant_index != 2 and len(messages) > assistant_index:
        output = messages[assistant_index].get("content", output)
    return score_svg(prompt, output)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _summarize(scores: list[float]) -> dict[str, float]:
    if not scores:
        return {"count": 0, "mean": 0.0, "median": 0.0, "min": 0.0, "max": 0.0}
    return {
        "count": float(len(scores)),
        "mean": round(statistics.fmean(scores), 6),
        "median": round(statistics.median(scores), 6),
        "min": round(min(scores), 6),
        "max": round(max(scores), 6),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Score SVG logo generations.")
    parser.add_argument("--jsonl", type=Path, help="Chat-format JSONL file to score using assistant targets.")
    parser.add_argument("--prompt", type=str, help="Prompt text for a single example.")
    parser.add_argument("--svg", type=str, help="SVG output for a single example.")
    parser.add_argument("--pretty", action="store_true", help="Pretty-print JSON output.")
    args = parser.parse_args()

    if args.jsonl:
        rows = _load_jsonl(args.jsonl)
        scored = [score_chat_record(row) for row in rows]
        summary = _summarize([item["score"] for item in scored])
        payload = {"summary": summary, "examples": scored}
    else:
        if args.prompt is None or args.svg is None:
            parser.error("provide either --jsonl or both --prompt and --svg")
        payload = score_svg(args.prompt, args.svg)

    print(json.dumps(payload, ensure_ascii=False, indent=2 if args.pretty else None))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
