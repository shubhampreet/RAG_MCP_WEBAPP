# RAG_MCP_WEBAPP
This is a RAG application which implements hybrid search (dense embeddings and BM25, combined with reciprocal rank fusion) followed by cross-encoder reranking.<br> Exposed the pipeline as MCP tools, serving both AI clients and a FastAPI web app from one backend. Added image-aware PDF ingestion, using Claude to describe pages containing images.<br><br>
<h1>How to use it</h1><br><br>
-After downloading the program add an .env file containing ANTHROPIC_API_KEY= and VOYAGE_API_KEY=<br>
-Then run pip install -r requirements.txt<br>
-This program can be run in 2 ways first it can be run as an mcp_server connected to an external AI Client.<br>
-Second it has a web backend called app.py which connects to mcp_server.py and also serves a frontend html.<br>
-Whenever the mcp server is started irrespective of through AI Client or through web frontend all files inside documents directory are processed<br>
-The web frontend gives the option to upload file to documents folder directly where they are processed on the go no need to restart server. <br>-Whereas if you`re running mcp_server alone on an external AI client you will need to first save file manually in documents folder which when server is started it will process it.<br>

