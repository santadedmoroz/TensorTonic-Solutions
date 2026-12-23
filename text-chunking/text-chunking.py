def text_chunking(tokens: list, chunk_size: int, overlap: int) -> list:
    if not tokens:
        return []
        
    step = chunk_size - overlap
    output = []
    
    for i in range(0, len(tokens), step):
        output.append(tokens[i : i + chunk_size])
        # Останавливаемся, как только чанк дошёл до конца списка
        if i + chunk_size >= len(tokens):
            break
            
    return output