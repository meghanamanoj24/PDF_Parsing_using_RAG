"""
Image captioning using Google Gemini's vision capability (Item 4).

For each significant image extracted from a PDF, we ask Gemini to generate
a short 1–2 sentence description of what the chart, diagram, or photo shows.

The caption is stored in the chunk's metadata AND indexed as a separate
"image_caption" text chunk so keyword/semantic text searches can also
surface relevant images.

Gracefully returns an empty string if:
- GOOGLE_API_KEY is not set
- The Gemini API call fails for any reason
"""

import os
import logging
from typing import Optional

from app.core.logger import get_logger

logger = get_logger("image_captioner")

_CAPTION_PROMPT = (
    "You are analysing an image extracted from a PDF document. "
    "In 1–2 concise sentences, describe what this image shows: "
    "is it a chart, table, diagram, photograph, or other figure? "
    "If it is a chart or graph, mention what data it represents. "
    "Be factual and specific. Do not include phrases like 'the image shows'."
)


def caption_image(image_base64: str, image_format: str = "PNG") -> str:
    """
    Generate a short textual caption for the given Base64-encoded image.

    Returns an empty string on failure so the calling code can treat
    captioning as optional without crashing the upload pipeline.
    """
    api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        logger.warning("GOOGLE_API_KEY not set — skipping image captioning.")
        return ""

    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
        from langchain_core.messages import HumanMessage

        fmt = image_format.lower() if image_format else "png"
        if fmt == "jpeg":
            fmt = "jpg"

        llm = ChatGoogleGenerativeAI(
            model="gemini-1.5-flash",   # Use Flash for speed/cost on captioning
            temperature=0.1,
            max_output_tokens=128,
        )

        message_content = [
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/{fmt};base64,{image_base64}"},
            },
            {"type": "text", "text": _CAPTION_PROMPT},
        ]

        response = llm.invoke([HumanMessage(content=message_content)])
        caption = response.content.strip()
        logger.info(f"Caption generated: '{caption[:80]}…'" if len(caption) > 80 else f"Caption generated: '{caption}'")
        return caption

    except Exception as exc:
        logger.warning(f"Image captioning failed: {exc}")
        return ""
