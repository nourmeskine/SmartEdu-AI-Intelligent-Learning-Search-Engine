def table_to_text(df):
    chunks = []

    for _, row in df.iterrows():
        row_text = " ; ".join(f"{col}: {row[col]}" for col in df.columns)
        chunks.append(row_text)

    return chunks
