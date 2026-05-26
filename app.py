import gradio as gr
from transformers import pipeline

# Load NER pipeline
ner_pipeline = pipeline(
    "ner",
    model="dslim/bert-base-NER",
    aggregation_strategy="simple"
)

# Function
def recognize_entities(text):

    results = ner_pipeline(text)

    if not results:
        return "No entities found."

    output = ""

    for entity in results:
        output += (
            f"Entity: {entity['word']}\n"
            f"Type: {entity['entity_group']}\n"
            f"Score: {round(entity['score'], 2)}\n\n"
        )

    return output

# Gradio Interface
interface = gr.Interface(
    fn=recognize_entities,
    inputs=gr.Textbox(
        lines=5,
        placeholder="Enter text here..."
    ),
    outputs="text",
    title="🧠 Named Entity Recognition (NER)",
    description="Detects names, organizations, locations, dates, and other entities using Hugging Face Transformers."
)

# Launch app
interface.launch()