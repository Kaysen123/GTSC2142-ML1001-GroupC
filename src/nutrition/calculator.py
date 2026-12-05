import pandas as pd
def per_gram(path="data/processed/ingredient_metadata.csv"):
    return pd.read_csv(path).drop_duplicates("ingr", keep=False).set_index("ingr")
def calculate(items, path="data/processed/ingredient_metadata.csv"):
    table=per_gram(path); total={"calories":0., "protein":0., "fat":0., "carb":0.}
    for name, grams in items.items():
        if name not in table.index:
            raise ValueError(f"Unknown or ambiguous ingredient: {name}")
        row=table.loc[name]
        for nutrient, column in {"calories":"cal/g", "fat":"fat(g)", "carb":"carb(g)", "protein":"protein(g)"}.items():
            total[nutrient]+=grams*row[column]
    return total
