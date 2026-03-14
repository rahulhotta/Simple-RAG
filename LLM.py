import ollama

def generate_context(results,user_query):
    context_parts = []

    for point in results.points:
        payload = point.payload
        context_parts.append(
            f"""
    Document: {payload['source']}
    Chunk ID: {payload['chunk_id']}

    {payload['chunk_text']}
    """
        )

    context =  "\n".join(context_parts)
    prompt = f"""
    You are an AI assistant answering questions using retrieved document chunks.

    The chunks may contain overlapping text because they were split from the same document.

    Instructions:
    - Treat all chunks as parts of the same document.
    - Ignore duplicated or repeated text caused by chunk overlap.
    - Use the information across chunks to construct the best answer.
    - If the answer is not present in the context, say:
      "The answer was not found in the provided document."

    Context:
    {context}

    Question:
    {user_query}

    Answer:
    """
    return prompt

class LlmService:
    def __init__(self):
        self.model = "qwen2.5:3b"

    def call_model(self, query):
        response = ollama.chat(
            model=self.model,
            messages=[
                {"role": "user", "content": query}
            ]
        )

        return {"response": response['message']['content']}

