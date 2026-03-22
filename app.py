# app.py
from agent import run_agentic_ai
import gradio as gr

iface = gr.Interface(
    fn=run_agentic_ai,
    inputs="text",
    outputs="text",
    title="Software Architecture Research Assistant",
    description="Ask about software architecture patterns, microservices, cloud architectures, and best practices."
)

iface.launch()