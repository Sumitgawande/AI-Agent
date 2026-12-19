import re
from pathlib import Path 
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

ROOT = Path(__file__).resolve().parent.parent
METADATA_FILE = ROOT / "database_metadata.txt"
INDEX_DIR = ROOT / "faiss_index"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def main() -> None:
    text = METADATA_FILE.read_text(encoding="utf-8")
    sections = re.split(r"(?m)(?=^TABLE: )", text)

    documents = []
    for section in sections:
        if not section.startswith("TABLE: "):
            continue


        section = section.split("\nEMBEDDING GUIDANCE", 1)[0].strip()
        table_name = section.splitlines()[0].removeprefix("TABLE: ").strip()

        documents.append(
            Document(
                page_content=section,
                metadata={
                    "schema":"public",
                    "table": table_name,
                    "document_type":"database_schema"
                },
            )
        )    

    if not documents:
        raise RuntimeError("No table description found in database_metadata.txt")

    embeddings = HuggingFaceEmbeddings(
        model_name = EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    vector_store = FAISS.from_documents(documents, embeddings)
    vector_store.save_local(str(INDEX_DIR))

    print(f"Indexed {len(documents)} table descriptions in {INDEX_DIR}")


if __name__ == "__main__":
    main()    

