from pathlib import Path
import re
import sys
SUPPORTED_EXTENSIONS = {".md",".txt",".pdf"}
def make_safe_name(filename):
    #Turn a filename into a short, safe piece of text we can use in an id.
    #Example: 'my report.md' -> 'my_report'
    name_without_extension = Path(filename).stem#remove extension
    safe_name = re.sub(r'[^\w\-]','_',name_without_extension)#^ means not, \w means alphanumeric(A-Z,a-z,0-9 and _), 
    #\- means -(hyphen). Basically any character in name which is not alphanumeric or hyphen replace it with _.
    return safe_name
class Chunk:    
    def __init__(self,text,document,chunk_id,embedding=None):
        #embedding is None so that its optional its not mandatory to
        #provide embedding here. Anyway because it will be done in vectore_store.py, this is done just in case there is a chunk
        #with embedding already attached.
        self.text = text
        self.document = document
        self.chunk_id = chunk_id
        self.embedding = embedding
    def get_id(self):    
        document_part = make_safe_name(self.document)
        chunk_number = str(self.chunk_id).zfill(3)#str because zfill only works on strings, and zfill(3) fills left with zeroes until
        #3 numbers like 0 will become 000, 12 will 012.
        return document_part+"_chunk_"+chunk_number#This return will only work if we are specifically calling the get_id function
def load_text_file(file_path):    
    with open(file_path,"r",encoding="utf-8") as f:
        return f.read()
def load_pdf_file(file_path):        
    # Imported here, not at the top of the file, so people who never use
    # PDFs don't need the pymupdf library installed.    
    import base64 #Claude wont accept raw binary image data so we will later convert into text string
    from anthropic import Anthropic
    from src.config import load_env
    import pymupdf
    load_env()
    client = Anthropic()
    doc = pymupdf.open(str(file_path))
    pages_text = []
    for page in doc:
        #Extract Standard Text
        text = page.get_text()
        #Check for embedded images(this will return a list if images are present)
        if page.get_images():#This returns a list, if images are present list will be non empty and trigger below block.
            #Render the page 
            # to a png image
            pix = page.get_pixmap(dpi=150)#Covert page into pixmap(pixel map) @ 150 Dots per inch
            img_bytes = pix.tobytes("png")#Convert pixmap to raw binary png bytes
            img_base64 = base64.b64encode(img_bytes).decode("utf-8")#Encodes raw bytes to base64 and decode into utf-8 string.
            #Call claude same model whcich is used in generation and retrieval
            response = client.messages.create(
                model = "claude-haiku-4-5",
                max_tokens = 2048,
                messages = [
                    {"role":"user","content":[{"type":"image",
                                               "source":{"type":"base64",
                                                         "media_type":"image/png",
                                                         "data":img_base64,},},
                                              {"type":"text",
                                               "text":"Please transcribe all readable text from this image exactly as written. If there are any charts,graphs or diagrams also describe them and their data in complete detail. If the image contains no text or visual data reply 'NO_CONTENT_FOUND'."}

                        
                    ]}
                ]
            )
            description = response.content[0].text.strip()
            if "NO_CONTENT_FOUND" not in description:
                text+=f"\n\n--- [Content extracted by Claude] ---\n{description}\n------------\n"
        if text.strip():
            pages_text.append(text)
    doc.close()        
    return "\n\n".join(pages_text)#SO this will convert list elements into a giant string with newlines between them
def load_document(file_path):
    file_path = Path(file_path)#Converting raw python string like "documents/sample.pdf" into pathlib.Path object
    extension = file_path.suffix.lower()#grab suffix(extension) of file_path and put it to lowercase.
    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"\nFileType {extension} not supported only {SUPPORTED_EXTENSIONS} allowed")
    if extension == ".pdf":
        return load_pdf_file(file_path)
    else:
        return load_text_file(file_path)
def chunk_text(text,document_name="",chunk_size=500,overlap=50):#document_name is optional because we have given it a value
    if not text.strip():#If text is empty
        return []
    if overlap>=chunk_size:
        raise ValueError(f"Overlap must be less than Chunk_Size")
    chunks = []
    step = chunk_size - overlap
    chunk_number = 0
    start = 0
    while start<len(text):#remember index begins from 0 so it will end up in last.
        piece = text[start:start+chunk_size]#string slicing start from start till start+chunk_size-1 here too because index starts from 0 we will end up on last too.
        chunks.append(Chunk(piece,document_name,chunk_number))#Passing this data to the Chunk class object where piece will be stored as text,document_name as document,
        #chunk_number as chunk_id, so they will store in Chunk object where we can fetch them. REMEMBER always store the class objects in some variable or appending to a list
        #because otherwise python garbage collection will destroy it if isnt connected to some variable etc. If we store one object in a variable its simple chunk_data = Chunk(piece,document_name,chunk_number)
        #so chunk_data.text, chunk_data.document, chunk_data.chunk_id. BUT if its a list(like here) where we are storing multiple Chunk class objects in a loop we will index them like chunk_data[0].text
        #document_name will be passed when this function will be passed.
        chunk_number+=1
        if start+chunk_size>=len(text):
            break
        start+=step
    return chunks    
def load_documents_dir(dir_path,chunk_size=500,overlap=50):    
    """Load and chunk every supported file in a directory."""
    dir_path = Path(dir_path)#redundancy because anyways we are passing path object into it from config.py just in case a non Path object is passed
    all_chunks = []#chunks was list containing chunks of 1 file, this is for multiple files in directory.
    for file_path in sorted(dir_path.iterdir()):# iterdir iterates through files and subdirectories in a directory, sorted keeps them sorted in alphabetical order.
        if not file_path.is_file():
            continue# If during iteration we come across a folder skip that iteration, only read files.
        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        try:
            text = load_document(file_path)
        except Exception as error:
            print(f"Skipping {file_path.name}:{error}",file=sys.stderr)#sending through stderr rather than stdout which is standard output to avoid mixing with mcp
            #beacuse this function is imported by server as well
            continue    
        chunks = chunk_text(text,document_name=file_path.name,chunk_size=chunk_size,overlap=overlap)#file_path.name brings "random.pdf", not necessary to write document_name = , it is just for readability and order indipendence
        all_chunks.extend(chunks)#Because you use .extend() instead of .append(), you avoid creating a confusing "list of lists" (e.g., [[chunks from file 1], [chunks from file 2]]). 
        #Instead, you get a clean, flat, 1D list containing every single chunk from the entire folder, ready to be looped over and inserted into your vector database.
    return all_chunks        