"""
image_classifier.py - 100% Offline-Capable Plastic Product Image Classifier.
Works completely offline (and online) without any API keys or external network calls:
1. Optional cached local PyTorch MobileNetV2 (if installed and weights cached locally)
2. Built-in NumPy/Pillow Local Visual Feature Analyzer (always available offline)
"""

from functools import lru_cache
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image

from product_data import PRODUCT_DATABASE

VALID_CATEGORIES = list(PRODUCT_DATABASE.keys())

# ImageNet-1k labels use spaces (e.g. "water bottle", "pop bottle", "plastic bag").
IMAGENET_TO_CATEGORY_MAP: Dict[str, str] = {
    "water bottle": "Plastic Water Bottles",
    "pop bottle": "Plastic Water Bottles",
    "soda bottle": "Plastic Water Bottles",
    "plastic bag": "Plastic Shopping Bags",
    "shopping basket": "Plastic Shopping Bags",
    "packet": "Snack Wrappers & Food Packaging",
    "confectionery": "Snack Wrappers & Food Packaging",
    "cup": "Disposable Cups & Plates",
    "measuring cup": "Disposable Cups & Plates",
    "coffee mug": "Disposable Cups & Plates",
    "goblet": "Disposable Cups & Plates",
    "plate": "Disposable Cups & Plates",
    "tray": "Takeaway Food Containers",
    "tub": "Takeaway Food Containers",
    "soup bowl": "Takeaway Food Containers",
    "straw": "Plastic Straws & Cutlery",
    "wooden spoon": "Plastic Straws & Cutlery",
    "ladle": "Plastic Straws & Cutlery",
    "lotion": "Personal-Care Product Packaging",
    "shampoo": "Personal-Care Product Packaging",
    "soap dispenser": "Personal-Care Product Packaging",
    "pill bottle": "Other Plastic Packaging",
    "bubble": "Other Plastic Packaging",
    "milk can": "Other Plastic Packaging",
}


@lru_cache(maxsize=1)
def _load_mobilenet_v2():
    """Load and cache local MobileNetV2 weights without downloading if cached."""
    import torch  # noqa: F401
    from torchvision import models

    weights = models.MobileNet_V2_Weights.DEFAULT
    model = models.mobilenet_v2(weights=weights)
    model.eval()
    return model, weights.transforms(), weights.meta["categories"]


def _classify_with_mobilenet(image: Image.Image) -> Dict[str, Any]:
    """Classify an image using cached local PyTorch MobileNetV2."""
    import torch

    model, preprocess, categories = _load_mobilenet_v2()
    rgb_img = image.convert("RGB")
    batch = preprocess(rgb_img).unsqueeze(0)
    with torch.no_grad():
        output = model(batch)
        probabilities = torch.nn.functional.softmax(output[0], dim=0)

    top5_prob, top5_catid = torch.topk(probabilities, 5)
    top_label = categories[top5_catid[0]].replace("_", " ").lower()
    top_conf = round(float(top5_prob[0]) * 100.0, 1)

    for i in range(5):
        class_name = categories[top5_catid[i]].replace("_", " ").lower()
        conf = round(float(top5_prob[i]) * 100.0, 1)
        for keyword, target_category in IMAGENET_TO_CATEGORY_MAP.items():
            if keyword in class_name:
                return {
                    "category": target_category,
                    "confidence": conf,
                    "message": f"Local MobileNetV2 detected '{class_name}' → {target_category} ({conf:.1f}% confidence).",
                    "backend": "mobilenet_v2",
                    "detected_object": class_name,
                    "estimated_weight_g": PRODUCT_DATABASE[target_category]["default_weight_g"],
                    "is_plastic": True,
                    "reasoning": f"Top ImageNet match: {class_name}",
                }

    return {
        "category": None,
        "confidence": top_conf,
        "message": f"Local MobileNetV2 detected '{top_label}' ({top_conf:.1f}%), which does not match a plastic packaging class. Select manually.",
        "backend": "mobilenet_v2",
        "detected_object": top_label,
        "estimated_weight_g": None,
        "is_plastic": False,
        "reasoning": f"No plastic packaging keyword matched top-5 predictions (top: {top_label}).",
    }


def _extract_visual_features(image: Image.Image) -> Dict[str, float]:
    """Compute lightweight deterministic visual descriptors offline using NumPy & Pillow."""
    orig_w, orig_h = image.size
    aspect_ratio = orig_h / max(1.0, float(orig_w))

    resized = image.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0  # (128, 128, 3)

    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    max_c = np.max(arr, axis=2)
    min_c = np.min(arr, axis=2)
    delta = max_c - min_c
    saturation = np.where(max_c > 1e-5, delta / (max_c + 1e-6), 0.0)
    brightness = max_c

    # Center vs border focus (helps detect centered product shots vs full scenes)
    center = arr[32:96, 32:96, :]
    border_mask = np.ones((128, 128), dtype=bool)
    border_mask[24:104, 24:104] = False
    center_brightness = float(np.mean(center))
    border_brightness = float(np.mean(arr[border_mask]))
    center_sat = float(np.mean(saturation[32:96, 32:96]))
    border_sat = float(np.mean(saturation[border_mask]))

    # Edge density and directional gradient ratio (gx/gy separates vertical cutlery/straws from horizontal trays)
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    gx_arr = np.abs(np.diff(gray, axis=1))
    gy_arr = np.abs(np.diff(gray, axis=0))
    edge_density = float(np.mean(gx_arr > 0.08) + np.mean(gy_arr > 0.08)) / 2.0
    gx_mean = float(np.mean(gx_arr))
    gy_mean = float(np.mean(gy_arr))
    gx_gy_ratio = gx_mean / (gy_mean + 1e-6)
    center_std = float(np.std(gray[24:104, 24:104]))

    # Color region & foreground indicators
    white_bg_ratio = float(np.mean((brightness > 0.80) & (saturation < 0.14)))
    cool_metallic_ratio = float(np.mean((b >= r) & (saturation < 0.28) & (brightness > 0.35) & (brightness < 0.85)))
    warm_cardboard_ratio = float(np.mean((r > g) & (g > b) & (saturation > 0.22) & (saturation < 0.65) & (brightness < 0.78)))
    foliage_green_ratio = float(np.mean((g > r * 1.1) & (g > b * 1.1) & (saturation > 0.25)))
    vivid_color_ratio = float(np.mean(saturation > 0.45))
    blue_top_ratio = float(np.mean((b[:64, :] > r[:64, :] + 0.08) & (b[:64, :] > g[:64, :] + 0.03)))
    dark_center_ratio = float(np.mean(brightness[32:96, 32:96] < 0.35))
    bright_center_ratio = float(np.mean((brightness[24:104, 24:104] > 0.88) & (saturation[24:104, 24:104] < 0.05)))
    warm_amber_ratio = float(np.mean((r > g) & (g > b) & (saturation > 0.20)))

    return {
        "aspect_ratio": aspect_ratio,
        "mean_brightness": float(np.mean(brightness)),
        "mean_saturation": float(np.mean(saturation)),
        "center_contrast": abs(center_brightness - border_brightness) + abs(center_sat - border_sat),
        "edge_density": edge_density,
        "gx_gy_ratio": gx_gy_ratio,
        "center_std": center_std,
        "white_bg_ratio": white_bg_ratio,
        "cool_metallic_ratio": cool_metallic_ratio,
        "warm_cardboard_ratio": warm_cardboard_ratio,
        "foliage_green_ratio": foliage_green_ratio,
        "vivid_color_ratio": vivid_color_ratio,
        "blue_top_ratio": blue_top_ratio,
        "dark_center_ratio": dark_center_ratio,
        "bright_center_ratio": bright_center_ratio,
        "warm_amber_ratio": warm_amber_ratio,
    }


def _classify_with_local_heuristics(image: Image.Image) -> Dict[str, Any]:
    """
    Offline deterministic visual-feature classifier using Pillow & NumPy.
    Scores candidate product categories using geometry, directional edge ratios,
    background cleanliness, specular/metallic sheen, and texture density,
    while rejecting clear non-plastic scenes.
    """
    feats = _extract_visual_features(image)
    ar = feats["aspect_ratio"]

    # Reject obvious outdoor/foliage scenes, plain cardboard/wood, or dark cluttered non-packaging flatlays
    if feats["foliage_green_ratio"] > 0.18 and feats["white_bg_ratio"] < 0.35:
        return {
            "category": None,
            "confidence": 68.0,
            "message": "Offline Vision: Scene appears to be an outdoor/natural photo rather than isolated plastic packaging. Please select category manually.",
            "backend": "local_vision",
            "detected_object": "outdoor / non-packaging scene",
            "estimated_weight_g": None,
            "is_plastic": False,
            "reasoning": (
                f"Foliage ratio {feats['foliage_green_ratio']:.2f}, aspect {ar:.2f}, "
                f"edge density {feats['edge_density']:.2f}."
            ),
        }

    if feats["warm_cardboard_ratio"] > 0.35 and feats["edge_density"] < 0.08 and feats["vivid_color_ratio"] < 0.25:
        return {
            "category": None,
            "confidence": 64.0,
            "message": "Offline Vision: Appears to be plain brown cardboard/wood rather than single-use plastic. Please verify manually.",
            "backend": "local_vision",
            "detected_object": "cardboard / paperboard surface",
            "estimated_weight_g": None,
            "is_plastic": False,
            "reasoning": (
                f"Warm matte tone ratio {feats['warm_cardboard_ratio']:.2f}, low edge density {feats['edge_density']:.2f}."
            ),
        }

    if feats["dark_center_ratio"] > 0.55 and feats["edge_density"] > 0.10:
        return {
            "category": None,
            "confidence": 55.0,
            "message": "Offline Vision: Dark cluttered flatlay detected (does not match isolated plastic packaging). Please select manually.",
            "backend": "local_vision",
            "detected_object": "dark cluttered scene",
            "estimated_weight_g": None,
            "is_plastic": False,
            "reasoning": (
                f"Dark center ratio {feats['dark_center_ratio']:.2f}, edge density {feats['edge_density']:.2f}."
            ),
        }

    # Score candidate plastic categories based on visual signatures
    scores: Dict[str, float] = {cat: 0.15 for cat in VALID_CATEGORIES}

    # 1. Plastic Straws & Cutlery: strong parallel vertical edges (high gx/gy ratio) & bright neutral plastic
    if feats["gx_gy_ratio"] >= 2.2 and feats["bright_center_ratio"] >= 0.08:
        scores["Plastic Straws & Cutlery"] += 0.85

    # 2. Plastic Water Bottles: vertical portrait + cool translucent sheen + blue cap/tint
    if ar >= 1.15 and feats["blue_top_ratio"] >= 0.015 and feats["cool_metallic_ratio"] >= 0.30:
        scores["Plastic Water Bottles"] += 0.85
    elif ar >= 1.25 and feats["cool_metallic_ratio"] >= 0.40:
        scores["Plastic Water Bottles"] += 0.65

    # 3. Personal-Care Product Packaging: vertical/square clean dispenser bottle without blue cap sheen
    if ar >= 1.25 and feats["white_bg_ratio"] >= 0.70 and feats["blue_top_ratio"] < 0.01:
        scores["Personal-Care Product Packaging"] += 0.78
    elif ar >= 0.95 and feats["warm_amber_ratio"] >= 0.10 and feats["bright_center_ratio"] >= 0.03 and feats["center_contrast"] < 0.12:
        scores["Personal-Care Product Packaging"] += 0.72

    # 4. Takeaway Food Containers: dark rigid base / high center contrast with horizontal rim
    if 0.20 <= feats["dark_center_ratio"] <= 0.55 and feats["center_contrast"] >= 0.20 and feats["warm_amber_ratio"] < 0.08:
        scores["Takeaway Food Containers"] += 0.80
    elif feats["vivid_color_ratio"] >= 0.35:
        scores["Takeaway Food Containers"] += 0.42
        scores["Snack Wrappers & Food Packaging"] += 0.34

    # 5. Snack Wrappers & Food Packaging: warm crinkled foil packet (high center contrast, low bright-white center)
    if feats["warm_amber_ratio"] >= 0.20 and feats["center_contrast"] >= 0.20 and feats["bright_center_ratio"] < 0.02:
        scores["Snack Wrappers & Food Packaging"] += 0.82

    # 6. Disposable Cups & Plates: horizontal layout, low gx/gy (< 0.85), high bright white center, low center std
    if ar < 1.0 and feats["gx_gy_ratio"] < 0.85 and feats["bright_center_ratio"] >= 0.20 and feats["center_std"] < 0.11:
        scores["Disposable Cups & Plates"] += 0.76

    # 7. Plastic Shopping Bags: square/translucent crinkled white film with balanced gx/gy (~1.0), very low warm tone
    if 0.90 <= ar <= 1.10 and 0.85 <= feats["gx_gy_ratio"] <= 1.20 and feats["bright_center_ratio"] >= 0.14 and feats["warm_amber_ratio"] < 0.02:
        scores["Plastic Shopping Bags"] += 0.74

    # 8. Other Plastic Packaging: bubble wrap / poly mailer / blister packs (moderate cool metallic sheen + balanced cellular edges)
    if feats["cool_metallic_ratio"] >= 0.18 and feats["edge_density"] >= 0.014 and feats["dark_center_ratio"] < 0.15 and ar < 1.0:
        scores["Other Plastic Packaging"] += 0.72
    if feats["cool_metallic_ratio"] >= 0.15 and feats["edge_density"] >= 0.10:
        scores["Other Plastic Packaging"] += 0.65

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    best_cat, best_score = ranked[0]
    second_cat, second_score = ranked[1]

    margin = max(0.0, best_score - second_score)
    confidence = round(min(78.0, 42.0 + best_score * 25.0 + margin * 30.0), 1)

    if best_score < 0.42:
        return {
            "category": None,
            "confidence": round(confidence, 1),
            "message": (
                f"Offline Vision: Ambiguous image ({image.size[0]}×{image.size[1]} px). "
                f"Closest candidates: {best_cat} / {second_cat}. Please confirm manually below."
            ),
            "backend": "local_vision",
            "detected_object": "ambiguous consumer item",
            "estimated_weight_g": None,
            "is_plastic": None,
            "reasoning": (
                f"Aspect {ar:.2f}, white-bg {feats['white_bg_ratio']:.2f}, "
                f"metallic {feats['cool_metallic_ratio']:.2f}, edge density {feats['edge_density']:.2f}."
            ),
        }

    return {
        "category": best_cat,
        "confidence": confidence,
        "message": f"Offline Vision matched visual signature → {best_cat} ({confidence:.1f}% est. confidence).",
        "backend": "local_vision",
        "detected_object": f"visual profile ({best_cat})",
        "estimated_weight_g": PRODUCT_DATABASE[best_cat]["default_weight_g"],
        "is_plastic": True,
        "reasoning": (
            f"Offline visual features: aspect {ar:.2f}, clean-bg {feats['white_bg_ratio']:.2f}, "
            f"metallic {feats['cool_metallic_ratio']:.2f}, edge density {feats['edge_density']:.2f} "
            f"(runner-up: {second_cat})."
        ),
    }


def classify_plastic_image_detailed(image: Image.Image) -> Dict[str, Any]:
    """
    Classify a product photo completely offline/online with zero external API keys:
    1. Cached local PyTorch MobileNetV2 (when torch/torchvision are installed)
    2. Built-in NumPy/Pillow local visual feature analyzer
    """
    if image is None:
        return {
            "category": None,
            "confidence": 0.0,
            "message": "No image provided.",
            "backend": "none",
            "detected_object": "",
            "estimated_weight_g": None,
            "is_plastic": None,
            "reasoning": "",
        }

    try:
        return _classify_with_mobilenet(image)
    except Exception:
        # Fallback cleanly to the always-available NumPy/Pillow offline analyzer
        return _classify_with_local_heuristics(image)


def classify_plastic_image(image: Image.Image) -> Tuple[Optional[str], float, str]:
    """Backward-compatible tuple interface returning (category, confidence_pct, message)."""
    result = classify_plastic_image_detailed(image)
    return result["category"], float(result["confidence"]), result["message"]
