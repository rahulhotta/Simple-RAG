from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sympy import true

from config import QDRANT_URL, COLLECTION_NAME, EMBEDDING_DIMENSION

class QdrantService:
    def __init__(self):
        self.client = QdrantClient(url=QDRANT_URL)
        self.collection_name = COLLECTION_NAME
        self.create_collection_if_not_exist()

    def create_collection_if_not_exist(self):
        collections = self.client.get_collections().collections
        collection_names = [collection.name for collection in collections]

        if self.collection_name not in collection_names:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=EMBEDDING_DIMENSION,
                    distance=Distance.COSINE
                )
            )
            print(f"Collection '{self.collection_name}' created")

        else:
            print(f"Collection '{self.collection_name}' already exists")

    def store_embeddings(self, records):
        """
                records format:

                [
                    {
                        "id": str,
                        "vector": [...],
                        "payload": {...}
                    }
                ]
        """

        points = []

        for record in records:

            point = PointStruct(
                id=record["id"],
                vector=record["vector"],
                payload=record["payload"]
            )

            points.append(point)

            self.client.upsert(
                collection_name=self.collection_name,
                points=points,
                wait=True
            )

            print(f"{len(points)} embeddings stored in Qdrant")
    def search(self, query_embedding, limit=5):
        result = self.client.query_points(
            collection_name=self.collection_name,
            query=query_embedding,
            limit=limit
        )
        return result
