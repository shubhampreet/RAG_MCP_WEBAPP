from pathlib import Path
from dotenv import load_dotenv
PROJECT_ROOT = Path(__file__).resolve().parent.parent#__file__ represents present file(config.py), .resolve() 
#finds the absolute full path to the file on computer and .parent.parent tells python to go up to the main folder
# of entire project.
DOCUMENTS_DIR = PROJECT_ROOT/"documents"
DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)#when config.py is imported in mcp_server this automatically created so if directory doesnt exist and we are using mcp_server the directory will be created
CHROMA_DIR = PROJECT_ROOT/"data"/"chroma"
def load_env():
    load_dotenv(PROJECT_ROOT/".env")
load_env()