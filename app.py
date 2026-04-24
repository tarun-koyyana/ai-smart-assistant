from flask import Flask, render_template, request, jsonify
from transformers import pipeline

app = Flask(__name__)

# Load model once
chatbot = pipeline("text-generation", model="distilgpt2")

def generate_response(user_input):
    prompt = (
        "You are a helpful AI assistant. "
        "Answer clearly and briefly.\n\n"
        f"User: {user_input}\nAI:"
    )

    response = chatbot(
        prompt,
        max_new_tokens=30,
        do_sample=True,
        temperature=0.6,
        top_k=40,
        top_p=0.85,
        repetition_penalty=1.3
    )

    output = response[0]['generated_text']

    # Clean output
    reply = output.split("AI:")[-1].strip()

    # Remove repeated lines
    reply = reply.split("\n")[0]

    # Safety fallback
    if len(reply) < 3:
        reply = "I'm not sure, but I can help with general questions!"

    return reply