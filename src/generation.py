"""
Generate an answer to a question using retrieved chunks as context, and
check which sources the answer actually cited.
"""
from anthropic import AsyncAnthropic
from src.config import load_env
import re
load_env()
client = AsyncAnthropic()
def find_cited_sources(answer_text):
    """Find every '[Source N]' citation in a piece of text.
    Example: 'See [Source 2] and [Source 5]' -> [2, 5]
    """
    # re.findall returns a list of all strings that match the capture group (the digits)
    matches = re.findall(r"\[Source\s*(\d+)\s*\]",answer_text)#in regex \(backslash) turns normal letter into special like s into \s(whitespace), d into \d(digit)
    #w into \w(character), it also turns special characters into literal characters like \. \? \*. Here r means raw string so treat \ as regex escape rather than python
    # string escape. Because [ is a special character so \[ means literal [, then literal word Source(case-sensitive) then \s* means zero or more spaces after Source. \d+
    # means one or more digits remember we didn`t use \d* because that would make it 0 or more we want to extract digits so 1 or more. The () around \d+ tells regex to only 
    # extract that and nothing around it. Again \s* after number so 0 or more spaces after number and  \] is literal ].
    
    # Convert the extracted string numbers into a list of integers
    return [int(match) for match in matches]#We are extracting () the digits from source and converting them into int.

async def generate_answer(question,retrieved_chunks,model="claude-haiku-4-5"):
    if not retrieved_chunks:
        return{
            "answer": "I don't have enough information in the provided context to answer that question.",
            "sources": [],
        }
    context_blocks = []    
    for i in range(len(retrieved_chunks)):
        chunk = retrieved_chunks[i]
        source_number = i+1 #Starting counting from 1 because other it would start from zero.
        metadata = chunk.get("metadata",{})#get metadata from chunk if not available return {} empty dictionary as fallback
        document = metadata.get("document","Unknown")#if document not there then is says "Unknown" to prevent crash
        chunk_index = metadata.get("chunk_index","Unknown")
        text = chunk.get("text","").strip()
        context_blocks.append( f"[Source {source_number}]\nDocument: {document}\nChunk: {chunk_index}\n\n{text}")
    context = "\n\n".join(context_blocks)#converting context_blocks list into one massive string separated by double newlines.
    prompt = f"""You are a question-answering assistant. Answer the user`s question using only provided context.
        Cite the sources you used using [Source N]. Only cite sources that directly support the statement being made.
        If the context does not contain enough information to answer the question, say that you dont have enough information.
        Context:
        {context}
        
        Question:
        {question}
        
        Answer:"""
    try:
        response = await client.messages.create(model = model, max_tokens=1024,temperature=0.0,messages = [{"role":"user","content":prompt}])
    except Exception as error:
        raise RuntimeError("Answer generation failed" +str(error))
    answer = response.content[0].text.strip()
    # Turn the [Source N] numbers into real source records, once each, in order.
    sources = []
    already_added = set()#Creating an empty Set. Set is used for instant lookups also to check that there is no duplicate Source number
    for number in sorted(find_cited_sources(answer)):#First, the hidden find_cited_sources function (which usually uses a pattern-matching tool called Regular Expressions) scans the AI's raw text and extracts just the numbers. For the example above, it would extract [2, 1, 2].
        #The sorted() command puts them in numerical order ([1, 2, 2]), and the for loop begins going through them one by one.
        if number in already_added or not (1 <= number <= len(retrieved_chunks)):#If the loop looks at the second 2 in the list, it checks the already_added set, sees we already processed Source 2, and skips it so the frontend doesn't show duplicate citations.
            #This is a crucial anti-hallucination guardrail. Sometimes, if you give an AI 5 chunks of context, it might hallucinate and write "[Source 99]". 
            # This math checks: "Is this number between 1 and the total number of chunks we actually provided?" 
            #If the AI made the number up, the code skips it to prevent your application from crashing.
            continue
        already_added.add(number)
    
        chunk = retrieved_chunks[number - 1]
        metadata = chunk.get("metadata", {})
        sources.append({
            "source_id": number,
            "chunk_id": chunk.get("id"),
            "document": metadata.get("document"),
            "chunk_index": metadata.get("chunk_index"),
        })
    
    return {"answer": answer, "sources": sources}