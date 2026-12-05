from pathlib import Path
import pandas as pd
import pytest
from src.data.preprocess import parse

def test_parse_real_shape():
    row=["dish_x","10","20","1","2","3","ingr_0000000001","rice","5","5","1","2","1"]
    record,items=parse(row)
    assert record["num_ingrs"]==1 and items[0]["ingr_name"]=="rice"

def test_processed_splits_exist():
    root=Path("data/processed")
    if not root.exists():
        pytest.skip("Run Nutrition5k preprocessing first")
    for name in ("train","val","test"):
        assert (root/f"{name}.csv").exists()
    assert (root/"classes.json").exists()

def test_no_split_overlap():
    if not Path("data/processed/train.csv").exists():
        pytest.skip("Run Nutrition5k preprocessing first")
    sets=[set(pd.read_csv(Path("data/processed")/f"{x}.csv").dish_id) for x in ("train","val","test")]
    assert not (sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
    train, val = [pd.read_csv(Path("data/processed") / f"{split}.csv") for split in ("train", "val")]
    assert set(train.group_id).isdisjoint(val.group_id)
