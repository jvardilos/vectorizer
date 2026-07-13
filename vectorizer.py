from langchain_community.document_loaders import UnstructuredPowerPointLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.retrievers import BM25Retriever
from pathlib import Path

# 1. Load PowerPoint files
def load_powerpoints(pptx_paths: list[str]) -> list:
    """Load documents from PowerPoint files."""
    documents = []
    
    for path in pptx_paths:
        loader = UnstructuredPowerPointLoader(path)
        docs = loader.load()
        documents.extend(docs)
    
    return documents

# 2. Split documents into chunks
def split_documents(documents: list, chunk_size: int = 1000, overlap: int = 200) -> list:
    """Split documents into manageable chunks."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", " ", ""]
    )
    return text_splitter.split_documents(documents)

# 3. Create BM25 retriever
def create_bm25_retriever(documents: list) -> BM25Retriever:
    """Create a BM25 retriever from documents."""
    retriever = BM25Retriever.from_documents(documents)
    retriever.k = 4  # Number of results to return
    return retriever

# 4. Main workflow
if __name__ == "__main__":
    # Specify your PowerPoint files
    pptx_files = [
        "Ciampa_CompTIASec+_7e_PPT_Mod01.pptx",
        "Ciampa_CompTIASec+_7e_PPT_Mod02.pptx",
        "Ciampa_CompTIASec+_7e_PPT_Mod03.pptx",
        "Ciampa_CompTIASec+_7e_PPT_Mod04.pptx",
        "Ciampa_CompTIASec+_7e_PPT_Mod05.pptx",
        "Ciampa_CompTIASec+_7e_PPT_Mod06.pptx",
        "Ciampa_CompTIASec+_7e_PPT_Mod07.pptx",
        "Ciampa_CompTIASec+_7e_PPT_Mod08.pptx",
        "Ciampa_CompTIASec+_7e_PPT_Mod09.pptx",
        "Ciampa_CompTIASec+_7e_PPT_Mod10.pptx",
        "Ciampa_CompTIASec+_7e_PPT_Mod11.pptx",
        "Ciampa_CompTIASec+_7e_PPT_Mod12.pptx",
        "Ciampa_CompTIASec+_7e_PPT_Mod13.pptx",
    ]
    
    # Load and process
    print("Loading PowerPoints...")
    docs = load_powerpoints(pptx_files)
    print(f"Loaded {len(docs)} documents")
    
    print("Splitting documents...")
    split_docs = split_documents(docs)
    print(f"Split into {len(split_docs)} chunks")
    
    print("Creating BM25 retriever...")
    retriever = create_bm25_retriever(split_docs)
    
    # Query example
    query = "your search query here"
    results = retriever.invoke(query)
    
    print(f"\nTop results for '{query}':")
    for i, result in enumerate(results, 1):
        print(f"{i}. {result.page_content[:200]}...")