# api.py

import google.generativeai as genai

# 🔐 Replace with your actual API key
genai.configure(api_key="your-gemini-api-key")

def get_remedies_from_llm(deficiency_name):
    """
    Uses Gemini to return remedy advice for a given vitamin deficiency.
    """
    prompt = f"""
You are a certified nutritionist. A person has been identified with a '{deficiency_name}' deficiency
based on thermal face analysis. Provide natural remedies and dietary/lifestyle suggestions to correct the deficiency.
Keep the language simple and friendly. Avoid medical jargon.
    """

    try:
        model = genai.GenerativeModel("gemini-pro")
        response = model.generate_content(prompt)
        return response.text.strip()
    
    except Exception as e:
        return f"❌ Error retrieving remedy from Gemini API: {e}"

# Make sure API_AVAILABLE is available for import
__all__ = ['get_remedies_from_llm', 'API_AVAILABLE', 'configure_gemini_api', 'test_api_connection']
