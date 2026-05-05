import os
import fitz
import camelot



def load_all_pdfs(root_folder):

    texts = []
    paths = []


    for root, dirs, files in os.walk(root_folder):
        for file in files:

            if not file.endswith(".pdf"):
                continue

            path = os.path.join(root, file)
            print(f" Processing {file}")

            doc = fitz.open(path)

            for i, page in enumerate(doc):

                text = page.get_text()
                texts.append(text)
                paths.append(path)
                

                

    return texts, paths, 