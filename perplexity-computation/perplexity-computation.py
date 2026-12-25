import math

def perplexity(prob_distributions: list, actual_tokens: list) -> float:
    """
    Returns the sequence perplexity.
    """
    logs=0.0
    p=0.0
    pp=0.0
    for tokens, prob in zip(actual_tokens, prob_distributions):
        p = prob[tokens]
        logs += math.log(p)
    h = -logs / len(prob_distributions)
    pp = math.exp(h)
    return pp
        