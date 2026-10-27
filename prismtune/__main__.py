import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "prismtune.app:app",
        host="localhost",
        port=6127,
        reload=True,
        ws_ping_interval=5,
        ws_ping_timeout=10,
    )
