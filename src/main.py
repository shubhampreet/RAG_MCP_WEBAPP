from src.config import DOCUMENTS_DIR
from src.ingestion import load_documents_dir
from src.vector_store import add_chunks,get_collection,reset_collection
from src.retrieval import build_bm25_index,clear_bm25_index,retrieve
from src.generation import generate_answer
async def setup_knowledge_base():
    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
    chunks = load_documents_dir(DOCUMENTS_DIR)
    await add_chunks(chunks)
    build_bm25_index()
    return get_collection().count()
async def answer_question(query,candidate_k=15,top_k=5):
    chunks = await retrieve(query,candidate_k=candidate_k,top_k=top_k)
    result = await generate_answer(query,chunks)
    return{
        "question":query,
        "chunks_used":chunks,
        "answer":result["answer"],
        "sources":result["sources"],
    }
def wipe_knowledge_base():
    reset_collection()
    clear_bm25_index()
    return "Knowledge base wiped off successfully"