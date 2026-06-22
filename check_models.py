"""Lista los modelos disponibles en Google AI Studio usando el SDK moderno google-genai."""

import os
from dotenv import load_dotenv
from google import genai


def list_models():
    load_dotenv()

    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("❌ Error: No se encontró la variable GOOGLE_API_KEY en el archivo .env")
        print("Por favor, asegúrate de que tu archivo .env tiene la clave configurada.")
        return

    client = genai.Client(api_key=api_key)

    print("🔍 Consultando modelos disponibles en Google AI Studio...\n")
    try:
        # Collect all models into a list (the pager can only be iterated once)
        all_models = list(client.models.list())

        print("=== Modelos para Generación de Texto / Chat ===")
        for m in all_models:
            actions = getattr(m, "supported_actions", None) or []
            if "generateContent" in actions:
                print(f"✅ {m.name}")
                if m.display_name:
                    print(f"   Display Name: {m.display_name}")
                if m.description:
                    print(f"   Descripción: {m.description}")
                if m.input_token_limit:
                    print(f"   Tokens entrada: {m.input_token_limit}")
                if m.output_token_limit:
                    print(f"   Tokens salida: {m.output_token_limit}")
                print()

        print("=== Modelos para Embeddings ===")
        for m in all_models:
            actions = getattr(m, "supported_actions", None) or []
            if "embedContent" in actions:
                print(f"🌐 {m.name}")
                if m.description:
                    print(f"   Descripción: {m.description}")
                print()

        # Summary
        gen_count = sum(
            1 for m in all_models
            if "generateContent" in (getattr(m, "supported_actions", None) or [])
        )
        emb_count = sum(
            1 for m in all_models
            if "embedContent" in (getattr(m, "supported_actions", None) or [])
        )
        print(f"📊 Total: {gen_count} modelos de generación, {emb_count} modelos de embeddings")

    except Exception as e:
        print(f"❌ Error al consultar la API de Google: {e}")


if __name__ == "__main__":
    list_models()
