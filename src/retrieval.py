"""
Retrieval strategies: BM25 keyword search, reciprocal rank fusion, hybrid
search, cross-encoder reranking, and LLM-based query rewriting/expansion.
"""
import asyncio #python`s built in async library, we will push heavy CPU calculations(like CrossEncoder reranking) into background thread
#so they dont freeze the server
import re
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder#Imports the Hugging Face model architecture used for reranking. While normal embeddings (dense search) look at the query and document separately, a CrossEncoder feeds both the query and the document into the neural network at the same time to calculate a highly accurate relevance score.
from src.vector_store import dense_search,get_all_chunks
def get_score(item):
    return item["score"]#taking values of a key score from a dictionary item.
# ---------------------------------------------------------------------------
# BM25 keyword search
# ---------------------------------------------------------------------------
_bm25_index = None
_bm25_corpus = []
_bm25_token_sets = []  # for each chunk, the set of words it contains
def tokenize(text):#This tokenization is different from chunking we did before, rather than extracting fixed number of character paragraphs
#we extract literal words because bm25 is a keyword matching algorithm.
    """Split text into lowercase words, keeping only letters and numbers."""
    if not text:
        return []
    return re.findall(r'[a-z0-9]+',text.lower())#Only a-z and 0-9 are allowed, + means one or more so it will grab consecutive characters in words not individual chars.
    #Also text.lower() is executed before regex 
    #so no Capital letters will be skipped.
def build_bm25_index():    
    """(Re)build the in-memory BM25 index from whatever is currently stored
    in the vector store, so BM25 and dense search always see the same chunks.
    Call this again after ingesting new documents - it will not rebuild
    itself automatically once it has been built once.
    """
    global _bm25_index, _bm25_corpus, _bm25_token_sets #writing global in front of variable names will modify the global variables.
    _bm25_corpus = get_all_chunks() #getting chunks of data from vector_store
    if not _bm25_corpus: 
        _bm25_index = None
        _bm25_token_sets = []
        return#exits the function right here
    tokenized_chunks = []
    for chunk in _bm25_corpus:
        tokenized_chunks.append(tokenize(chunk["text"]))#Look at output of get_all_chunks in vector_store.py
    _bm25_token_sets = [set(tokens) for tokens in tokenized_chunks]
    _bm25_index = BM25Okapi(tokenized_chunks)#Sending final tokenized chunks to BM250Kapi

def bm25_search(query, top_k=5):
    if _bm25_index is None or not query or not query.strip():
        return []

    tokens = tokenize(query)
    if not tokens:
        return []

    scores = _bm25_index.get_scores(tokens)
    query_words = set(tokens)

    all_results = []
    for i in range(len(_bm25_corpus)):
        # Skip chunks that share no word with the query. They would score
        # 0 and only pad the list with arbitrary results.
        if query_words.isdisjoint(_bm25_token_sets[i]):
            continue

        chunk = _bm25_corpus[i]
        all_results.append({
            "id": chunk["id"],
            "text": chunk["text"],
            "metadata": chunk["metadata"],
            "score": float(scores[i]),
        })

    all_results.sort(key=get_score, reverse=True)
    return all_results[:top_k]#start from beginning of list till top_k

def reciprocal_rank_fusion(ranked_runs,k=60):#ranked_runs is a dictionary containing your different search results (e.g., {"dense": [list_of_chunks], "bm25": [list_of_chunks]}).
    #k=60 is a mathematical constant used to smooth out the scores so 1st place doesn't get way too many points compared to 2nd place.
    """Combine several ranked lists into one, using each item's rank (not
    its raw score) so results from different search methods can be
    compared fairly."""
    combined = {}
    for source_name in ranked_runs:
        doc_list = ranked_runs[source_name]#source_name is the key of dictionary, so doc_list will be assigned value of dictionary which is a list so doc_list is a list
        for rank,doc in enumerate(doc_list,start=1):        
            doc_id = doc["id"]
            if doc_id not in combined:
                combined[doc_id]={
                    "id":doc_id,
                    "text":doc.get("text",""),
                    "metadata":doc.get("metadata",{}),
                    "score":0.0,#we see the chunk for first time
                }
            combined[doc_id]["score"]+=1.0/(k+rank)#It will keep on adding score when it encounters same doc_id, k+rank in denominator means higher rank has higher score(1 is higher than 5)
    results = list(combined.values()) 
    results.sort(key=get_score,reverse=True)#list.sort(key=function) reverse = True will bring highest score at top
    return results
async def hybrid_search(query,top_k=5,candidate_k=10,k=60):#top_k=5 is the final number of results we are giving to user. candidate_k=10 is the number of results we get from each search method 
    #so we have enough results to filter from,k=60 is the math constant 
    if not query or not query.strip():       
        return[]
    dense_results = await dense_search(query,top_k=candidate_k)
    bm25_results = bm25_search(query,top_k = candidate_k)
    fused = reciprocal_rank_fusion({"dense":dense_results,
                                    "bm25":bm25_results},k=k)#ranked_runs is a dictionary
    return fused[:top_k]#Top 5 instead of combined top 20    

#Cross-Encoder Reranking
_reranker_model = None#global variable
async def rerank(query,documents,top_k=5):
    global _reranker_model#use the global variable otherwise it would create it as a local variable
    if not query or not documents:
        return []
    if _reranker_model is None:    
        _reranker_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    unique_documents = []
    seen_ids = set()    
    for doc in documents:#documents mean chunks.
        if doc["id"] not in seen_ids:
            seen_ids.add(doc["id"])
            unique_documents.append(doc)
    pairs = []        
    for doc in unique_documents:
        pairs.append([query,doc.get("text","")])#Cross Encoder requires query and text to be placed side by side so it can be read together
    scores = await asyncio.to_thread(_reranker_model.predict,pairs)#Even though reranker model is run locally we use await because it is very computationally heavy
    #and uses asyncio.to_thread to push job to background thread and await pauses function until AI finishes
    results = []        
    for i in range(len(unique_documents)):
        doc = unique_documents[i]
        results.append({
            "id":doc.get("id"),
            "text":doc.get("text",""),
            "metadata":doc.get("metadata",{}),
            "score":float(scores[i]),
        })
    results.sort(key=get_score,reverse=True)
    return results[:top_k] 
# ---------------------------------------------------------------------------
# The full retrieval step: hybrid search, then rerank
# ---------------------------------------------------------------------------

async def retrieve(query, candidate_k=15, top_k=5):
    """Find the best chunks for a question: hybrid (dense + BM25) search
    to get candidates, then a cross-encoder to pick the top few."""
    candidates = await hybrid_search(query, top_k=candidate_k, candidate_k=candidate_k)
    return await rerank(query, candidates, top_k=top_k)

def clear_bm25_index():
    #clear the bm25 in-memory index
    global _bm25_index,_bm25_corpus,_bm25_token_sets
    _bm25_index=None
    _bm25_corpus=[] 
    _bm25_token_sets = []   
        
        
        
        
        