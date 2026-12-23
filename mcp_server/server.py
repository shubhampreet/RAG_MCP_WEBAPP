import asyncio
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent#We could have imported this from config.py but importing it anyways would have required
#to change the Path first because we are in another folder so we re-defined it here only
#__file__ is path of current file, .parent.parent gets to parent directory
sys.path.insert(0,str(PROJECT_ROOT))#adds PROJECT_ROOT to very beginning of sys.path giving it highest priroity for system path
from mcp.server.fastmcp import FastMCP
from src.config import DOCUMENTS_DIR
from src.ingestion import load_document,chunk_text
from src.vector_store import add_chunks,get_collection,get_all_chunks
from src.retrieval import build_bm25_index
from src.main import setup_knowledge_base,answer_question,wipe_knowledge_base
mcp = FastMCP("RAG Knowledge Base")
@mcp.tool()
async def ask_question(question:str) -> dict:#The name of function, typehint and docstring are all used by AI to guess which function to call
    #Because of FastMCP we dont have to create a JSON schema for the functions
    """
    Answer a question using the documents in the knowledge base.
    Returns the answer text plus the sources it actually cited.
    """
    result = await answer_question(question)
    return {
        "answer":result["answer"],
        "sources":result["sources"],
    }

@mcp.tool()
async def add_document(filename:str) -> dict:
    """
    Add a document to the knowledge base. The file must already be saved
    inside the project`s documents/ folder, this tool reads it from there,
    splits it into chunks and indexes it.
    """
    filename = Path(filename).name#Extracting file name with extension from path
    file_path = DOCUMENTS_DIR/filename
    if not file_path.exists():
        return {"error":f"{filename} was not found in the documents folder. Save it there first."}
    text = load_document(file_path)
    chunks = chunk_text(text,document_name=filename)
    if not chunks:
        return {"error": f"{filename} appears to be empty"}
    await add_chunks(chunks)    
    build_bm25_index()
    return {
        "message":f"Added {filename} to the knowledge base.",
        "chunks_added":len(chunks),
        "total_chunks":get_collection().count(),
    }
@mcp.tool()
def list_documents() -> dict:
    """List every document currently stored in knowledge base"""
    chunks = get_all_chunks()    
    document_names = []
    for chunk in chunks:
        name = chunk["metadata"]["document"]
        if name not in document_names:
            document_names.append(name)
    return {"documents":document_names,"total_chunks":len(chunks)}                

@mcp.tool()
def reset_knowledge_base() -> dict:
    """Delete everything in the knowledge base (documents/ files on disk are kept)"""
    wipe_knowledge_base()
    return{"status":"success","message":"Database and BM25 index reset"}

if __name__=="__main__":#run this only if file is run directly 
    chunk_count = asyncio.run(setup_knowledge_base())#before server starts we make sure database is ready. asyncio.run is used to
    #manually run async function, setup_knowledge_base is async The await command only works if you are already submerged in the async world (inside an async def function).
    print(f"Knowledge base ready: {chunk_count} chunks",file=sys.stderr)#stderr not stdout because that is for MCP channel and printing there 
    #would corrupt it
    mcp.run()
    
    
