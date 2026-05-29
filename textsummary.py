import torch

import gradio as gr

# use a pipeline as a high level helper
from transformers import pipeline

# for locally deployment
# model_path= "../Models/models--sshleifer--distilbart-cnn-12-6/snapshots/a4f8f3ea906ed274767e9906dbaede7531d660ff"

# Download the model in to the local machine
text_summary = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6",  torch_dtype=torch.bfloat16)
# text_summary = pipeline("summarization", model=model_path, torch_dtype=torch.bfloat16)

# text= "Palestine,[i][g] officially the State of Palestine,[ii] is a country in West Asia. It encompasses the West Bank, including East Jerusalem, and the Gaza Strip, both of which are occupied by Israel. These territories are collectively known as the Palestinian territories, or occupied Palestinian territory. They share the vast majority of their borders with Israel, with the West Bank bordering Jordan to the east and the Gaza Strip bordering Egypt to the southwest. It has a total land area of 6,020 square kilometers (2,320 sq mi) while its population exceeds five million. Its proclaimed capital is Jerusalem, while Ramallah serves as its de facto administrative center. Gaza was its largest city prior to Israel's forced evacuations in 2023.[2][3]"
# print(text_summary(text))

def summary(text):
    output = text_summary(text)
    return output[0]['summary_text']

# using gr
gr.close_all()

# demo = gr.Interface(fn= summary, inputs="text", outputs="text")
# demo.launch()

demo = gr.Interface(fn= summary,
                    inputs=[gr.Textbox(label="Input text to summarize", lines=6)],
                    outputs=[gr.Textbox(label="Summarize text", lines=4)],
                    title="Text Summarizer",
                    description="This application will be used to summarize the input text.")
demo.launch()

