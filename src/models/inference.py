from PIL import ImageStat


def has_image_detail(image):
    return max(ImageStat.Stat(image).stddev) >= 2.0


def nutrition_supported(probabilities, embedding, state):
    threshold = state.get("confidence_limit", state.get("threshold", .5))
    accepted = probabilities.amax(dim=-1) >= threshold
    if "embedding_center" in state:
        distance = ((embedding - state["embedding_center"]) / state["embedding_scale"]).square().mean(dim=-1)
        accepted = accepted & (distance <= state["embedding_limit"])
    return accepted
