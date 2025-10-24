from fastapi import FastAPI
from typing import Any, Optional
from agent import ARTISTS, RAG, find_similar_song

app = FastAPI(title="Artists AI Agent")

rag = RAG()

@app.post("/qa")
def query_agent(
    question: str,
    user_id: int,
    artist: Optional[str] = None
) -> dict[str, Any]:
    if artist and artist not in ARTISTS:
        return {"answer": f"Artist {artist} not found. Available artists: {', '.join(ARTISTS.keys())}", "status": "error"}
    answer = rag(question, artist=artist)
    return {"answer": answer, "status": "success"}

def test_query(question: str, user_id: int = 1, artist: str = None):
    result = query_agent(question, user_id, artist)
    print(f"Question: {question}")
    print(f"Answer: {result['answer']}")
    print(f"Status: {result['status']}")

def test_similar_song(song_title: str, source_artist: str, target_artist: str):
    similar_song = find_similar_song(song_title, source_artist, target_artist)
    print(f"Request: Find a song similar to '{song_title}' from {source_artist} in {target_artist}")
    print(f"Result: {similar_song}")

if __name__ == "__main__":
    import uvicorn
    test_query("amor intenso", artist="Mon Laferte")
    test_similar_song("Amor Completo", "Mon Laferte", "Miranda!")
    uvicorn.run(app, host="0.0.0.0", port=8000)