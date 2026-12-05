import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.data.download import ROOT, OVERHEAD, split_ids
from src.settings import INGREDIENT_COUNT

TARGETS = ["total_mass", "total_calories", "total_protein", "total_fat", "total_carb"]
NATIVE = ["total_calories", "total_mass", "total_fat", "total_carb", "total_protein"]
OUT = Path("data/processed")

def numbers(values):
    result = list(map(float, values))
    if any(not math.isfinite(x) or x < 0 for x in result):
        raise ValueError("Nonfinite or negative nutrition")
    return result

def parse(row):
    dish, *fields = row
    totals = dict(zip(NATIVE, numbers(fields[:5]), strict=True))
    tail = fields[5:]
    if not tail or len(tail) % 7:
        raise ValueError("Expected groups of seven ingredient fields")
    ingredients = []
    for start in range(0, len(tail), 7):
        identifier, name, *raw = tail[start:start+7]
        if not identifier.startswith("ingr_") or not name.strip():
            raise ValueError("Invalid ingredient")
        grams, calories, fat, carb, protein = numbers(raw)
        ingredients.append(dict(dish_id=dish, ingredient_id=identifier, ingr_name=name,
                                ingr_grams=grams, calories=calories, fat=fat, carb=carb, protein=protein))
    if totals["total_mass"] <= 0 or (totals["total_calories"] == 0 and sum(i["calories"] for i in ingredients) > 1):
        raise ValueError("Invalid totals")
    return {"dish_id": dish, **totals, "num_ingrs": len(ingredients)}, ingredients

def groups(records, ingredients):
    previous = None
    group = None
    for record in sorted(records, key=lambda x: (x["cafe"], x["dish_id"])):
        dish = record["dish_id"]
        timestamp = int(dish.split("_")[1])
        amounts = defaultdict(float)
        for item in ingredients[dish]:
            amounts[item["ingredient_id"]] += item["ingr_grams"]
        if previous is None or previous[0] != record["cafe"] or timestamp - previous[1] > 180 or not all(
            amounts[key] >= value - 0.1 for key, value in previous[2].items()
        ):
            group = dish
        record["group_id"] = group
        previous = record["cafe"], timestamp, amounts

def inspect_image(path, depth=False):
    if not path.is_file():
        return None
    mode = cv2.IMREAD_UNCHANGED if depth else cv2.IMREAD_COLOR
    try:
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), mode)
    except cv2.error:
        return None
    if depth and (image is None or image.dtype.name != "uint16" or image.ndim != 2 or not ((image > 0) & (image <= 4000)).any()):
        return None
    return image

def preprocess(root, out, paired=False, omit=()):
    train_ids, test_ids = split_ids(root)
    rgb_train, rgb_test = split_ids(root, "rgb")
    if not (train_ids <= rgb_train and test_ids <= rgb_test):
        raise ValueError("Depth split does not agree with official RGB split")
    ignored, records, ingredients, seen = [], [], {}, set()
    for path in sorted((root / "metadata").glob("dish_metadata_cafe*.csv")):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.reader(stream):
                if not row or row[0] not in train_ids | test_ids:
                    continue
                dish = row[0]
                if dish in seen:
                    raise ValueError(f"Duplicate labels for {dish}")
                seen.add(dish)
                try:
                    record, details = parse(row)
                    record["cafe"] = path.stem
                    records.append(record)
                    ingredients[dish] = details
                except ValueError as error:
                    ignored.append({"dish_id": dish, "reason": str(error)})
    ignored.extend({"dish_id": dish, "reason": "missing label"} for dish in sorted((train_ids | test_ids) - seen))
    for official in (train_ids, test_ids):
        groups([record for record in records if record["dish_id"] in official], ingredients)
    accepted = []
    for record in records:
        dish = record["dish_id"]
        if dish in omit:
            ignored.append({"dish_id": dish, "reason": "omitted to reproduce the frozen training split"})
            continue
        folder = root / OVERHEAD / dish
        rgb, raw_depth = folder / "rgb.png", folder / "depth_raw.png"
        image = inspect_image(rgb)
        if image is None:
            ignored.append({"dish_id": dish, "reason": "missing or invalid rgb"})
            continue
        depth = inspect_image(raw_depth, depth=True)
        matched = depth is not None and depth.shape == image.shape[:2]
        if paired and not matched:
            ignored.append({"dish_id": dish, "reason": "missing or invalid depth"})
            continue
        record.update(rgb_path=rgb.as_posix(), depth_path=raw_depth.as_posix() if matched else "",
                      ingredient_ids=json.dumps(sorted({x["ingredient_id"] for x in ingredients[dish]})))
        accepted.append(record)
    frame = pd.DataFrame(accepted)
    if frame.empty:
        raise ValueError("No valid data")
    eligible = frame[frame.dish_id.isin(train_ids)].sort_values("dish_id")
    test = frame[frame.dish_id.isin(test_ids)].sort_values("dish_id")
    if test.empty or eligible.group_id.nunique() < 2:
        raise ValueError("Insufficient samples for independent validation/test")
    i, j = next(GroupShuffleSplit(n_splits=1, test_size=.15, random_state=42).split(eligible, groups=eligible.group_id))
    train, val = eligible.iloc[i], eligible.iloc[j]
    assert not set(train.group_id) & set(val.group_id)
    assert not set(test.dish_id) & (set(train.dish_id) | set(val.dish_id))
    counts = Counter(key for labels in train.ingredient_ids for key in json.loads(labels))
    ranked = sorted(counts, key=lambda x: (-counts[x], x))
    k = min(INGREDIENT_COUNT, len(ranked))
    coverage = {k: sum(counts[x] for x in ranked[:k]) / sum(counts.values())}
    source = pd.read_csv(root / "metadata/ingredients_metadata.csv")
    source.insert(0, "ingredient_id", source.id.map(lambda x: f"ingr_{int(x):010d}"))
    names = dict(zip(source.ingredient_id, source.ingr))
    out.mkdir(parents=True, exist_ok=True)
    source.to_csv(out / "ingredient_metadata.csv", index=False)
    frame.to_csv(out / "clean_dish_metadata.csv", index=False)
    pd.DataFrame([item for dish in frame.dish_id for item in ingredients[dish]]).to_csv(out / "dish_ingredients.csv", index=False)
    pd.DataFrame(ignored, columns=["dish_id", "reason"]).to_csv(out / "excluded.csv", index=False)
    pd.DataFrame([(x, names.get(x, x), counts[x]) for x in ranked], columns=["ingredient_id", "name", "dish_count"]).to_csv(out / "ingredient_frequency.csv", index=False)
    for name, table in zip(("train","val","test"), (train,val,test)):
        table.to_csv(out / f"{name}.csv", index=False)
    (out / "classes.json").write_text(json.dumps({"ranked": ranked, "default_k": k, "coverage": coverage, "names": names}, ensure_ascii=False), encoding="utf-8")
    message = f"# Nutrition5k 数据分析\n\n训练 {len(train)}，验证 {len(val)}，测试 {len(test)}，排除 {len(ignored)}。\n\n训练食材类别 {len(ranked)}，默认 Top-{k}。出现次数覆盖率 {coverage}。\n\n官方 Depth train/test 边界保持不变。验证集按食堂、180 秒与食材累加关系估算的扫描组抽样。真实扫描组缺少标识，仍可能有相近样本。\n"
    (out / "dataset_analysis.md").write_text(message, encoding="utf-8")
    from src.data.analysis import plots
    plots(out, train, val, test, counts)
    print(f"train={len(train)} val={len(val)} test={len(test)} excluded={len(ignored)} top_k={k}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--paired", action="store_true")
    parser.add_argument("--omit-dish", action="append", default=[], help="Reproduce a historical sample set")
    args = parser.parse_args()
    preprocess(args.root, args.out, args.paired, set(args.omit_dish))

if __name__ == "__main__":
    main()
