from pathlib import Path
import sys

import streamlit as st
import pandas as pd

ROOT = Path(__file__).resolve().parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline import Pipeline, InputError, ModelsMissingError

st.set_page_config(
    page_title="SciIE Entity Extractor",
    page_icon="🔬",
    layout="wide",
)

st.title("🔬 SciIE — Scientific Information Extractor")
st.caption(
    "Lightweight scientific named-entity and relation extraction demo"
)


@st.cache_resource
def load_pipeline():
    return Pipeline.load(ROOT / "models")


try:
    pipeline = load_pipeline()

except Exception as exc:
    st.error("Could not load the trained SciIE models.")
    st.code(f"{type(exc).__name__}: {exc}")
    st.info(
        "Check that the trained model files and "
        "models/pipeline.json exist."
    )
    st.stop()


with st.sidebar:
    st.header("Model information")
    st.write(
        "**NER model:**",
        pipeline.meta.get("ner", "Unknown")
    )
    st.write(
        "**Relation model:**",
        pipeline.meta.get("re", "Unknown")
    )
    st.caption(
        "Models are loaded from this project's models/ folder."
    )


example = (
    "We propose a graph-based neural network for relation extraction. "
    "The model uses BERT embeddings to improve scientific named "
    "entity recognition."
)

text = st.text_area(
    "Enter scientific text",
    value=example,
    height=180,
    max_chars=20000,
    placeholder=(
        "Paste an abstract, sentence, or scientific paragraph here..."
    ),
)


if st.button(
    "Extract entities and relations",
    type="primary",
    use_container_width=True,
):
    if not text.strip():
        st.warning("Please enter some text first.")

    else:
        try:
            with st.spinner(
                "Extracting entities and relations..."
            ):
                result = pipeline.extract(text)

            entities = result.get("entities", [])
            relations = result.get("relations", [])
            meta = result.get("meta", {})

            st.success(
                f"Extraction complete in "
                f"{meta.get('elapsed_ms', '—')} ms"
            )

            c1, c2, c3 = st.columns(3)

            c1.metric("Entities found", len(entities))
            c2.metric("Relations found", len(relations))
            c3.metric(
                "Sentences",
                meta.get("sentences", "—")
            )

            # Entity results
            st.subheader("Named entities")

            if entities:
                entity_df = pd.DataFrame([
                    {
                        "ID": e.get("id"),
                        "Text": e.get("text"),
                        "Entity type": e.get("type"),
                        "Confidence": e.get("confidence"),
                        "Start": e.get("start_char"),
                        "End": e.get("end_char"),
                    }
                    for e in entities
                ])

                st.dataframe(
                    entity_df,
                    use_container_width=True,
                    hide_index=True,
                )

            else:
                st.info(
                    "No entities were predicted for this text."
                )

            # Highlight entities
            st.subheader("Entity-highlighted text")

            if entities:
                highlighted = text

                # Process spans from right to left to preserve offsets.
                for e in sorted(
                    entities,
                    key=lambda x: x.get("start_char", 0),
                    reverse=True,
                ):
                    start = e.get("start_char", 0)
                    end = e.get("end_char", 0)

                    if 0 <= start < end <= len(highlighted):
                        label = str(e.get("type", "ENTITY"))
                        fragment = highlighted[start:end]

                        highlighted = (
                            highlighted[:start]
                            + f" **[{fragment} · {label}]** "
                            + highlighted[end:]
                        )

                st.markdown(highlighted)

            else:
                st.write(text)

            # Relation results
            st.subheader("Relations")

            if relations:
                relation_df = pd.DataFrame([
                    {
                        "Head entity": r.get("head_text"),
                        "Relation": r.get("label"),
                        "Tail entity": r.get("tail_text"),
                        "Confidence": r.get("confidence"),
                    }
                    for r in relations
                ])

                st.dataframe(
                    relation_df,
                    use_container_width=True,
                    hide_index=True,
                )

            else:
                st.info(
                    "No relations were predicted for this text."
                )

            # Technical information
            with st.expander("Technical details"):
                st.json(meta)

        except InputError as exc:
            st.warning(str(exc))

        except Exception as exc:
            st.error("Extraction failed.")
            st.code(f"{type(exc).__name__}: {exc}")
            st.caption(
                "Check the terminal output for more details."
            )