import wikipediaapi
from sentence_transformers import SentenceTransformer, util
from llama_index.core import (
    VectorStoreIndex,
    StorageContext,
    load_index_from_storage,
    Document
)
import os
from dotenv import load_dotenv
import dspy

load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")
dspy.settings.configure(lm=dspy.LM("openai/gpt-4o-mini", api_key=openai_api_key))

BASE_PERSIST_DIR = "artist_indices"

ARTISTS = {
    "Kjarkas": "8988_Kjarkas.txt",
    "Los Autenticos Decadentes": "los_autenticos_decadentes.txt",
    "La Mosca Tse Tse": "la_mosca_tse_tse.txt",
    "Mon Laferte": "mon_laferte.txt",
    "Miranda!": "miranda.txt"
}

model = SentenceTransformer('all-MiniLM-L6-v2')

all_lyrics = {}
for artist, filename in ARTISTS.items():
    subfolder = artist.lower().replace(' ', '_')
    file_path = os.path.join(BASE_PERSIST_DIR, subfolder, filename)
    if os.path.exists(file_path):
        with open(file_path) as file:
            data = file.read()
        songs = data.split("===")
        songs.pop(0).strip()
        all_lyrics[artist] = [song.strip() for song in songs if song.strip()]

def get_artist_documents(artist: str, filename: str) -> list[Document]:
    try:
        subfolder = artist.lower().replace(' ', '_')
        file_path = os.path.join(BASE_PERSIST_DIR, subfolder, filename)
        with open(file_path) as file:
            data = file.read()
        songs = data.split("===")
        artist_name = songs.pop(0).strip()

        documents = [
            Document(
                text=song,
                metadata={"category": "music", "artist": artist_name}
            )
            for song in songs if song.strip()
        ]
        return documents
    except FileNotFoundError:
        print(f"Error: {filename} not found in {os.path.join(BASE_PERSIST_DIR, artist.lower().replace(' ', '_'))}")
        return []

indices = {}
for artist, filename in ARTISTS.items():
    persist_dir = os.path.join(BASE_PERSIST_DIR, artist.lower().replace(' ', '_'))
    file_path = os.path.join(BASE_PERSIST_DIR, artist.lower().replace(' ', '_'), filename)

    if os.path.exists(persist_dir) and os.path.exists(os.path.join(persist_dir, 'docstore.json')):
        try:
            storage_context = StorageContext.from_defaults(persist_dir=persist_dir)
            index = load_index_from_storage(storage_context)
            print(f"Loaded index for {artist} from {persist_dir}")
        except Exception as e:
            print(f"Error loading index for {artist}: {e}")
            if os.path.exists(file_path):
                documents = get_artist_documents(artist, filename)
                if documents:
                    index = VectorStoreIndex.from_documents(documents, show_progress=True)
                    index.storage_context.persist(persist_dir=persist_dir)
                    print(f"Created new index for {artist} in {persist_dir}")
                else:
                    print(f"No documents found for {artist}, skipping index creation")
                    continue
            else:
                print(f"File {filename} not found, skipping {artist}")
                continue
    else:
        if os.path.exists(file_path):
            os.makedirs(persist_dir, exist_ok=True)
            documents = get_artist_documents(artist, filename)
            if documents:
                index = VectorStoreIndex.from_documents(documents, show_progress=True)
                index.storage_context.persist(persist_dir=persist_dir)
                print(f"Created new index for {artist} in {persist_dir}")
            else:
                print(f"No documents found for {artist}, skipping index creation")
                continue
        else:
            print(f"File {filename} not found, skipping {artist}")
            continue

    indices[artist] = index.as_retriever()

def get_artist_wikipedia_info(artist: str) -> str:
    """Useful for getting artist information from Wikipedia."""
    wiki = wikipediaapi.Wikipedia("Test Wikipedia (eduardo.laruta@gmail.com)", "es")
    page = wiki.page(artist)
    if not page.exists():
        return f"Wikipedia page for {artist} does not exist"
    return f"{page.summary}\n{page.sections[0]}\n{page.sections[1]}"

def get_artist_relevant_song_lyrics(topic: str, artist: str = None) -> list[str]:
    """Useful for getting song lyrics based on a topic."""
    if artist and artist in indices:
        retriever = indices[artist]
        nodes = retriever.retrieve(topic)
        return [node.text for node in nodes]
    else:
        all_lyrics = []
        for artist_name, retriever in indices.items():
            nodes = retriever.retrieve(topic)
            all_lyrics.extend([node.text for node in nodes])
        return all_lyrics

def find_similar_song(song_title: str, source_artist: str, target_artist: str) -> str:
    """Find a song from target_artist similar to the given song from source_artist."""
    if source_artist not in all_lyrics or target_artist not in all_lyrics:
        return f"No lyrics available for {source_artist} or {target_artist}"

    source_lyrics = [lyric for lyric in all_lyrics[source_artist] if song_title.lower() in lyric.lower()]
    if not source_lyrics:
        return f"Song '{song_title}' not found for {source_artist}"

    source_embedding = model.encode(source_lyrics[0], convert_to_tensor=True)

    target_lyrics = all_lyrics[target_artist]
    if not target_lyrics:
        return f"No lyrics available for {target_artist}"

    target_embeddings = model.encode(target_lyrics, convert_to_tensor=True)
    similarities = util.pytorch_cos_sim(source_embedding, target_embeddings)[0]
    best_match_idx = similarities.argmax().item()
    best_similarity = similarities[best_match_idx].item()

    if best_similarity < 0.7:
        return f"No sufficiently similar song found for {target_artist} (best match: {best_similarity:.2f})"

    return f"Song similar to '{song_title}' from {source_artist}: {target_lyrics[best_match_idx][:50]}... (Similarity: {best_similarity:.2f})"

class ContextQA(dspy.Signature):
    history: dspy.History = dspy.InputField()
    question: str = dspy.InputField()
    answer: str = dspy.OutputField(desc="Should be detailed, outputting excerpts from the original context")

class RAG(dspy.Module):
    def __init__(self):
        self.respond = dspy.ReAct(
            signature=ContextQA,
            tools=[get_artist_wikipedia_info, get_artist_relevant_song_lyrics],
            max_iters=4
        )
        self.refine_question = dspy.Predict("question -> main_topic")
        self.chat_history = dspy.History(messages=[])

    def forward(self, question, artist=None):
        if artist:
            question = f"{question} by {artist}"
        outputs = self.respond(history=self.chat_history, question=question)
        self.chat_history.messages.append({"question": question, **outputs})
        return outputs.answer