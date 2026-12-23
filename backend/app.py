#This is the web backend. The frontend web html connects to this python file which connects to MCP server
#This file starts MCP server once keeps the connection open and reuses it to every request
import sys
import json
from pathlib import Path
from contextlib import asynccontextmanager,AsyncExitStack#asynccontextmanager sets resources for async code to run in and release them after.
#AsyncExitStack helps manage multiple of these contexts at same time
from fastapi import FastAPI, UploadFile#FastAPI will build a web server, UploadFiles helps receive files uploaded by user
from fastapi.responses import FileResponse #This lets web server send back a file response if required like image or a pdf rather than just text
from pydantic import BaseModel #BaseModel is a tool used to define type of data if its wrong we reject data and send error
from mcp import ClientSession, StdioServerParameters #ClientSession Manages live connection and communication between client and MCP Server,
#StdioServerParameters defines commands to run for launching MCP Server
from mcp.client.stdio import stdio_client#This imports stdio_client which connects to an MCP Server using Standard Input/Output(stdio)
PROJECT_ROOT = Path(__file__).resolve().parent.parent#Going to the parent directory
sys.path.insert(0,str(PROJECT_ROOT))#inserting path into sys.path at 0 index ensuring this path is given biggest priority when python looks for something
from src.config import DOCUMENTS_DIR
from src.ingestion import SUPPORTED_EXTENSIONS
MCP_SERVER_SCRIPT = PROJECT_ROOT/"mcp_server"/"server.py"
FRONTEND_FILE = PROJECT_ROOT/"frontend"/"index.html"
mcp_connection = {"session":None}#A dictionary which will eventually hold the connection to mcp server
@asynccontextmanager #This turns the function into an async context manager
async def lifespan(app:FastAPI):
    #Everything before yield runs once the FastAPI application starts
    exit_stack = AsyncExitStack()
    params = StdioServerParameters(command=sys.executable,args=[str(MCP_SERVER_SCRIPT)])#Command to run MCP_Server using sys.executable which is current python
    #executable on system, and args contain path to server.py
    read,write = await exit_stack.enter_async_context(stdio_client(params))#Launches MCP Server as a separate sub-process and establishes stdio pipes to communicate
    #with it(read and write) and this process is registered into exit_stack
    session = await exit_stack.enter_async_context(ClientSession(read,write))
    #This initializes an MCP client session using the above opened communication streams. This is also registered in exit_stack
    await session.initialize()#This performs the official handshake with MCP server making sure its ready to receive commands.
    mcp_connection["session"] = session#This saves current active session into global dictionary called mcp_connection. So this very same connection is
    #used by FastAPI route handlers(endpoints) to talk to MCP Server,remember we are not using global here because we are adding furniture to house not destroying the
    #house to replace it(in case of variables), we are adding value to dictionary not replacing it so no global keyword required unlike a variable which has
    #to be replaced.
    yield#This pauses the setup process. While paused the FastAPI server run handling user requests. It is paused here until server is stopped
    await exit_stack.aclose()#When FastAPI server shuts down, the code resumes here safely closing connection and shutting down background MCP server
app = FastAPI(lifespan=lifespan)#Initializes FastAPI application and tells it to use our lifespan function so it will run mcp server when app starts and stops it when we close it
async def call_tool(tool_name,arguments):
    #Call MCP server`s tool
    session = mcp_connection["session"]#grabs the already active MCP client session which was saved in mcp_connection dictionary
    result = await session.call_tool(tool_name,arguments)#Sends request to MCP Server to run a tool wait till server replies back. call_tool is a built in function in session object.
    text = result.content[0].text
    if result.isError:
        return {"error":text}
    return json.loads(text)#Reply from mcp server is in JSON string converting it into python dictionary.

class Question(BaseModel):#Data Schema using Pydantic BaseModel. It specifies what structure data must have
    question: str #This enforces that the incoming data must include a key named question and it must be string type.
@app.get("/")#FastAPI decorator telling app to listen for HTTP GET requests at root url(ex. http://localhost:8000/)
def serve_frontend():#When above decorator is triggered by going to root url this function is executed
    return FileResponse(FRONTEND_FILE)# This returns our frontend webpage to the user
@app.post("/api/ask")#Tells the app to listen to HTTP POST requests at /api/ask url. The html page sends these requests at this url and 
#server is listening it there POST is used because client is sending data to server,
async def ask(payload: Question):#Above decorator triggers this function, payload is validated against Question PyDantic above
    return await call_tool("ask_question",{"question":payload.question})#Call the call_tool function with,"ask_question" as tool_name argument which is a tool on MCP Server
#then the "arguments" argument will receive a dictionary where key is question and payload.question which is user input REMEMBER payload is a pydantic object so we cant access 
#it like payload["question"] instead payload.question, remember question is parameter in ask_question function in server.py and even though the ask_question takes str, all arguments to
#MCP Server tool function are send as JSON Object(Python dict)
@app.get("/api/documents")#Listen for HTTP GET request at /api/documents
async def list_documents():
    return await call_tool("list_documents",{})#Passes list_documents as tool_name to call_tool, since there is no arguments required we pass empty dictionary
@app.post("/api/documents")#Listen for HTTP POST request at /api/documents
async def upload_documents(file: UploadFile):#This typehint UploadFile is important because FastAPI reads typehint(we imported UploadFile from FastAPI), so it will know we are uploading a file and it shouldnt expect a text   
    filename = Path((file.filename or "").replace("\\","/")).name#file.filename will extract file name with extention filename is from FastAPI,So filename or empty string(because doing operations on None would cause errors)
    #but still old broswers can send whole path or someone maliciously send slashes in filename to change path where a file is saved. So we replace(.replace is done on string) \\ with / forward slashes, windows uses backslashes
    # linux and mac dont so we get uniformity for path library then convert it into Path object, .name from Path then extracts filename(if it wasnt already there)
    if Path(filename).suffix.lower() not in SUPPORTED_EXTENSIONS:#.suffix extracts extention from Path object
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))#.join will convert it into a single string separated by ","
        return {"error":f"Unsupported file type. Allowed types: {allowed}"}
    #Save the uploaded file into documents/ folder then tell MCP server to index it
    DOCUMENTS_DIR.mkdir(parents=True,exist_ok=True)#make the directory if it doesnt exist
    save_path = DOCUMENTS_DIR/filename
    file_bytes = await file.read()#.read() is an in-built async method belonging to UploadFile object of FastAPI 
    with open(save_path,"wb") as f:#Opening/Creating a file at our path and write binary
        f.write(file_bytes)#writing data into file and saving it
    return await call_tool("add_document",{"filename":filename})#add_document is the name of tool on mcp server, filename is name, this will add
    #document to index
@app.post("/api/reset")#Tell fastapi to listen to listen POST request at /api/reset
async def reset_db():
    return await call_tool("reset_knowledge_base",{})#{} because it doesnt require any arguments        
    
    
    

