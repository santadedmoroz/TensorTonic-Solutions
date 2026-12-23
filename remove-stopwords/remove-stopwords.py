def remove_stopwords(tokens: list, stopwords: list) -> list:
    """
    Returns a list of tokens.
    """
    output=[]
    for i in tokens:
        if i not in stopwords:
            output.append(i)
    return output