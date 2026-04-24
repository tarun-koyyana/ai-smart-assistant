from transformers import pipeline

chatbot = pipeline("text-generation", model="distilgpt2")

print("AI Chatbot (type 'exit' to quit)\n")

while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        break

    prompt = f"User: {user_input}\nAI:"

    response = chatbot(
        prompt,
        max_new_tokens=40,
        do_sample=True,
        temperature=0.7,
        top_k=50,
        top_p=0.9,
        repetition_penalty=1.2
    )

    output = response[0]['generated_text']

    # Clean response properly
    reply = output.split("AI:")[-1].split("\n")[0].strip()

    print("AI:", reply)