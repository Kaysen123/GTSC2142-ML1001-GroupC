import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

def plots(out, train, val, test, counts):
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, key in zip(axes.flat, ("total_calories", "total_mass", "total_protein", "total_fat", "total_carb")):
        ax.hist(train[key], bins=30)
        ax.set_title(key)
    axes.flat[5].bar(["train", "validation", "test"], [len(train), len(val), len(test)])
    fig.tight_layout()
    fig.savefig(out / "distributions.png")
    plt.close(fig)
    fig, ax = plt.subplots()
    ax.plot(sorted(counts.values(), reverse=True))
    ax.set_yscale("log")
    ax.set(xlabel="Ingredient rank", ylabel="Number of dishes")
    fig.savefig(out / "ingredient_frequency.png")
    plt.close(fig)
    fig, axes = plt.subplots(1, 4, figsize=(12, 4))
    for ax in axes:
        ax.axis("off")
    for ax, path in zip(axes, train.rgb_path.head(4)):
        with Image.open(path) as image:
            ax.imshow(image)
    fig.savefig(out / "examples.png")
    plt.close(fig)
