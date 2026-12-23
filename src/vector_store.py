import chromadb
import voyageai
from src.config import CHROMA_DIR, load_env
load_env()
EMBEDDING_MODEL = "voyage-3-lite"
_voyage_client = voyageai.AsyncClient()#_Underscore variable means private variable do not import them in other files 
#Although it is just a naming convention not actually implemented. VoyageAI is an external cloud service, when we send text
#to Voyage for embeddings network latency is involved, using AsyncClient() tells Python to pause this task and meanwhile handle
#other user`s web requests
_chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))#Persistent means database saves its information on harddrive.
#If we use an in-memory client the vector db be wiped clean moment we stop python server. In python local file reading and SQL
#operations are inheritly synhronous. But this can be achieved by running Chroma outside Python app like sort of a web server.
#Here because we are storing locally path=str(CHROMA_DIR) tells where files are being stored.
def get_collection():#Again typical default synchronus function because we are dealing with Chroma Database
    return _chroma_client.get_or_create_collection(name="rag_documents")#It asks local chroma client to grab a bucket named
    #rag_collection, If it doesn`t exist we create a new bucket
async def embed_texts(texts,input_type="document",model=EMBEDDING_MODEL):#Here because we are dealing with sending data and waiting     
    #to receive data from server we use async function, also input_type = document because voyageAI calculates vectors slightly differently
    #depending upon whether its a document or query.
    """Turn a list of strings into a list of embedding vectors."""
    if not texts:
        return []
    try:    
        result = await _voyage_client.embed(texts,model=model,input_type=input_type)#await tells your FastAPI server to put this task on back burner
        #and meanwhile serve other requests while voyageai return back embeddings
        return result.embeddings#This returns a very large object containing things like tokens consumed we are interested in embeddings.
    except Exception as error:
        raise RuntimeError("Embedding request failed:" +str(error)) 

async def embed_query(query,model=EMBEDDING_MODEL):#input_type="query" because it is a query.
    if not query or not query.strip():#If query is None or query has empty space(query.strip removes them) 
        return []
    vectors = await embed_texts([query],input_type="query",model=model)#Turn query into a list.
    if not vectors:#If we receive nothing
        return []
    return vectors[0]#embed_texts return a list of vectors and because we sent 1 query we get list containing 1 item, so we extract
    #that single item at index [0]
async def add_chunks(chunks,model=EMBEDDING_MODEL):
    """Embed a batch of chunks and save them into the vector store."""    
    if not chunks:
        return #Not returning anything meaning we dont do anything and exit, no need for returning empty list because we are not expected to return anything
    texts = []    
    for chunk in chunks:
        texts.append(chunk.text)#Although chunks would be in list from ingestion.py but they are full chunk class objects stored in a list, we want to extract text from it and put into new list.
        #In some other file we will be putting chunk object from Chunk class into this so this is from Chunk.text
    vectors = await embed_texts(texts,input_type="document",model=model)    
    for i in range(len(chunks)):
        chunks[i].embedding = vectors[i]#Assigning newly generated vectors back to their corresponding chunks.
    ids = []
    documents = []
    embeddings = []
    metadatas = []
    for chunk in chunks:
        ids.append(chunk.get_id())#get_id is a function in Chunks class, no need to import function separately
        documents.append(chunk.text)
        embeddings.append(chunk.embedding)
        metadatas.append({"document": chunk.document,"chunk_index": chunk.chunk_id})
    try:
        #Saving data in Chroma DB
        collection = get_collection()#get_collection() function grabs the collection
        collection.upsert(ids=ids, documents=documents, embeddings=embeddings, metadatas=metadatas)
        #upsert is update and insert, meaning if a chunk id already exists it updates with new text and embeddings
        # this command pushes the four lists into the database, remember the left side of = are default chromaDB you cant change it
        
        # If a document is re-added and now has FEWER chunks than before,
        # upsert alone leaves the old extra chunks behind (e.g. chunk_004
        # and chunk_005 of a file that now only has 4 chunks). Remove any
        # stored chunk of these documents that is not in the new batch.
        new_ids = set(ids)#Converting ids list into ids set because of speed list will check everything one by one whereas set uses hash table to compare
        #so it will be much faster when we will do stale_ids = [stored_id for stored_id in existing["ids"] if stored_id not in new_ids]
        for document_name in {chunk.document for chunk in chunks}:#chunks has chunks from multiple files, for each file too there are multiple chunks
            #and each chunk from same file will have same chunk.document so we go through each chunk and see its chunk.document the set {} removes duplicates 
            # so for each file we will have only one unique chunk.document and for document_name in {} will go throuh each unique chunk.document for each file
            existing = collection.get(where={"document": document_name}, include=[])#collection.get will fetch from database, look for document tag with document_name value
            #by default chromaDB will send all data text,embeddings,metadata etc,passing [] empty list will only send id Passing an empty list [] tells ChromaDB: "Do not include any of that heavy stuff." 
            # Because ChromaDB always returns the chunk IDs no matter what, this trick forces it to return just the bare IDs and nothing else.
            stale_ids = [stored_id for stored_id in existing["ids"] if stored_id not in new_ids]#Go through the data returned by database check if it is in new_ids which we just saved in database
            #IF NOT then its stale leftover from past thus store in stale_ids
            if stale_ids:
                collection.delete(ids=stale_ids)#delete leftover chunks from past
    except Exception as error:
        raise RuntimeError("Vector store write failed: " + str(error))
def get_all_chunks():#Fetching data from local database
    """Fetch every chunk currently stored."""
    data = get_collection().get(include=["documents","metadatas"])#Queries active ChromaDB collection asking for documents and metadatas         
    chunks = []
    for i in range(len(data["ids"])):#So we are getting data from local stored ChromDB and storing it in chunks list. Because ChromaDB stores in a weird format
                                    #Even though we didnt ask to include ids it automatically does give us id rest we have to ask
        chunks.append({"id":data["ids"][i],"text":data["documents"][i],"metadata":data["metadatas"][i]})
    return chunks
async def dense_search(query,top_k=5):
    """Semantic search over the vector store. Lower score = closer match."""
    if not query or not query.strip(): #If no query or query just empty spaces
        return []
    vector = await embed_query(query)
    if not vector:    
        return []
    try:    
        result = get_collection().query(query_embeddings=[vector],n_results=top_k)#get_collection().query() matches query with potential answers using embeddings.
        #we pass vector as our query_embeddings, now issue is it expects list of multiple queries at once but we are sending one question at a time, so pack into a list[]
        #We used .query() instead of .get() is because .get() will fetch exact values from ChromaDB not match embeddings of query with possible answers this is what .query()
    except Exception as error:    
        raise RuntimeError("Vector store query failed:" +str(error))
    ids = result["ids"][0]#Because .query() expects multiple queries so it returns data in a list of lists format because we are passing only one query so we extract very first 
    #list [0]
    if not ids:
        return []
    documents = result["documents"][0]    
    metadatas = result["metadatas"][0]
    distances = result["distances"][0]#this comes automatically from get_collection().query() telling (cosine distance)
    results = []
    for i in range(len(ids)):
        results.append({"id":ids[i],
                        "text":documents[i],
                        "metadata":metadatas[i],
                        "score":distances[i],})
    return results
def reset_collection():    
    try:
        _chroma_client.delete_collection("rag_documents")
    except Exception:    
        pass#do nothing if deleting chroma client fails because its already deleted or never existed in the first place.
