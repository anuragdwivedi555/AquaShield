"""
AquaShield AI - Gemma 4 Integration Module
Uses Gemma 4 for intelligent analysis, risk assessment, and recommendations.
NOTE: Gemma does NOT detect pollution. CNN handles detection.
      Gemma ONLY explains results, generates risk analysis, and provides recommendations.
"""

import json
import requests
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from config.config import (
    GEMMA_BACKEND,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    GEMMA_MAX_TOKENS,
    GEMMA_TEMPERATURE,
    HF_TOKEN,
    GEMMA_MODEL_NAME,
)


class GemmaAnalyzer:
    """Gemma 4 integration for intelligent pollution analysis.

    Responsibilities (POST-DETECTION only):
    - Explain CNN detection results in natural language
    - Generate environmental risk assessment
    - Provide actionable recommendations
    - Create smart alert reports
    - Suggest containment and remediation strategies
    """

    def __init__(self, backend: str = GEMMA_BACKEND):
        self.backend = backend
        self.is_available = False
        self._check_availability()

    def _check_availability(self):
        """Check if the Gemma backend is available."""
        if self.backend == "ollama":
            try:
                response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
                if response.status_code == 200:
                    models = response.json().get("models", [])
                    model_names = [m.get("name", "") for m in models]
                    if any(OLLAMA_MODEL.split(":")[0] in name for name in model_names):
                        self.is_available = True
                        print(f"✅ Gemma 4 available via Ollama ({OLLAMA_MODEL})")
                    else:
                        print(f"⚠️ Model '{OLLAMA_MODEL}' not found in Ollama.")
                        print(f"   Available models: {model_names}")
                        print(f"   Run: ollama pull {OLLAMA_MODEL}")
                        self.is_available = False
            except requests.exceptions.ConnectionError:
                print("⚠️ Ollama not running. Start with: ollama serve")
                self.is_available = False
            except Exception as e:
                print(f"⚠️ Ollama connection error: {e}")
                self.is_available = False

        elif self.backend == "huggingface":
            if HF_TOKEN:
                self.is_available = True
                print("✅ Gemma 4 available via Hugging Face")
            else:
                print("⚠️ HF_TOKEN not set. Set it in .env file.")
                self.is_available = False

    def _call_ollama(self, prompt: str) -> str:
        """Call Gemma via Ollama API."""
        try:
            response = requests.post(
                f"{OLLAMA_BASE_URL}/api/generate",
                json={
                    "model": OLLAMA_MODEL,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": GEMMA_TEMPERATURE,
                        "num_predict": GEMMA_MAX_TOKENS,
                    },
                },
                timeout=120,
            )
            if response.status_code == 200:
                return response.json().get("response", "No response generated.")
            else:
                return f"Ollama API error: {response.status_code}"
        except Exception as e:
            return f"Ollama connection error: {str(e)}"

    def _call_huggingface(self, prompt: str) -> str:
        """Call Gemma via Hugging Face Inference API."""
        try:
            headers = {"Authorization": f"Bearer {HF_TOKEN}"}
            response = requests.post(
                f"https://api-inference.huggingface.co/models/{GEMMA_MODEL_NAME}",
                headers=headers,
                json={
                    "inputs": prompt,
                    "parameters": {
                        "max_new_tokens": GEMMA_MAX_TOKENS,
                        "temperature": GEMMA_TEMPERATURE,
                    },
                },
                timeout=120,
            )
            if response.status_code == 200:
                result = response.json()
                if isinstance(result, list) and len(result) > 0:
                    return result[0].get("generated_text", "No response.")
                return str(result)
            else:
                return f"HuggingFace API error: {response.status_code}"
        except Exception as e:
            return f"HuggingFace connection error: {str(e)}"

    def _generate(self, prompt: str) -> str:
        """Generate response from Gemma."""
        if not self.is_available:
            return self._generate_fallback(prompt)

        if self.backend == "ollama":
            return self._call_ollama(prompt)
        elif self.backend == "huggingface":
            return self._call_huggingface(prompt)
        else:
            return self._generate_fallback(prompt)

    def _generate_fallback(self, prompt: str) -> str:
        """Generate a structured fallback response when Gemma is unavailable."""
        # Extract key info from the prompt to generate meaningful fallback
        return "[Gemma 4 is currently offline. Connect Ollama or set HF_TOKEN for AI-powered analysis.]"

    def analyze_pollution(
        self,
        pollution_class: str,
        severity: str,
        confidence: float,
        severity_score: float,
        location: str = "Unknown",
        water_indices: dict = None,
    ) -> dict:
        """Generate comprehensive pollution analysis using Gemma 4.

        This is the main analysis function called AFTER CNN detection.
        Gemma explains and interprets the CNN results.
        """
        prompt = self._build_analysis_prompt(
            pollution_class, severity, confidence, severity_score, location, water_indices
        )

        response = self._generate(prompt)

        # If Gemma is unavailable, generate structured fallback
        if not self.is_available:
            response = self._structured_fallback(
                pollution_class, severity, confidence, severity_score, location
            )

        return {
            "analysis": response,
            "pollution_class": pollution_class,
            "severity": severity,
            "confidence": confidence,
            "location": location,
            "model_used": self.backend if self.is_available else "fallback",
        }

    def _build_analysis_prompt(
        self,
        pollution_class: str,
        severity: str,
        confidence: float,
        severity_score: float,
        location: str,
        water_indices: dict = None,
    ) -> str:
        """Build structured prompt for Gemma analysis."""
        indices_info = ""
        if water_indices:
            indices_info = f"""
Water Quality Indices:
- NDWI (Normalized Difference Water Index): {water_indices.get('ndwi', 'N/A'):.4f}
- Green-Blue Ratio: {water_indices.get('gb_ratio', 'N/A'):.4f}
- Turbidity Index: {water_indices.get('turbidity', 'N/A'):.4f}
"""

        prompt = f"""You are AquaShield AI, an expert environmental analyst for water pollution monitoring.

A CNN-based pollution detection system has analyzed a satellite image and produced the following results:

DETECTION RESULTS:
- Pollution Type: {pollution_class}
- Severity Level: {severity}
- Detection Confidence: {confidence:.1%}
- Severity Score: {severity_score:.2f}/1.00
- Location: {location}
{indices_info}

Based on these CNN detection results, provide a structured analysis with the following sections:

1. **Environmental Risk Assessment**: Assess the environmental risk level and potential impact on the ecosystem, aquatic life, and nearby communities.

2. **Pollution Analysis**: Explain what this type of pollution means, its likely sources, and how it affects water quality.

3. **Health Impact**: Describe potential health risks to humans and wildlife from this pollution type at this severity level.

4. **Recommended Actions**: Provide specific, actionable recommendations for:
   - Immediate containment measures
   - Water treatment approaches
   - Monitoring frequency
   - Regulatory notifications needed

5. **Alert Priority**: Rate the urgency (CRITICAL / HIGH / MODERATE / LOW) and explain why.

Keep the response concise, professional, and actionable. Focus on practical recommendations."""

        return prompt

    def generate_risk_report(
        self, pollution_class: str, severity: str, confidence: float, severity_score: float, location: str = "Unknown"
    ) -> str:
        """Generate a focused risk assessment report."""
        prompt = f"""As AquaShield AI environmental analyst, generate a brief risk assessment report:

Detection: {pollution_class} (Confidence: {confidence:.1%})
Severity: {severity} (Score: {severity_score:.2f})
Location: {location}

Provide:
1. Risk Level (CRITICAL/HIGH/MODERATE/LOW)
2. Key environmental concerns (2-3 points)
3. Immediate recommended actions (2-3 points)
4. Monitoring recommendation

Keep response under 200 words. Be specific and actionable."""

        return self._generate(prompt)

    def generate_alert_message(
        self, pollution_class: str, severity: str, confidence: float, location: str = "Unknown"
    ) -> str:
        """Generate an alert message for the early warning system."""
        if not self.is_available:
            return self._alert_fallback(pollution_class, severity, confidence, location)

        prompt = f"""Generate a concise early warning alert message for:

⚠️ POLLUTION ALERT
Type: {pollution_class}
Severity: {severity}
Confidence: {confidence:.1%}
Location: {location}

Write a 2-3 sentence alert message suitable for environmental monitoring authorities. Include the risk level and immediate action needed."""

        return self._generate(prompt)

    def _structured_fallback(
        self, pollution_class: str, severity: str, confidence: float, severity_score: float, location: str
    ) -> str:
        """Generate structured analysis when Gemma is unavailable."""
        risk_levels = {
            "Clean Water": "LOW",
            "Algal Bloom": "MODERATE" if severity != "High" else "HIGH",
            "Oil Spill": "CRITICAL" if severity == "High" else "HIGH",
            "Sewage": "HIGH" if severity != "Low" else "MODERATE",
            "Industrial Waste": "CRITICAL" if severity == "High" else "HIGH",
        }

        sources = {
            "Clean Water": "No significant pollution sources detected.",
            "Algal Bloom": "Excess nutrient runoff (nitrogen, phosphorus) from agricultural or urban sources causing eutrophication.",
            "Oil Spill": "Petroleum-based contamination likely from industrial discharge, maritime accidents, or pipeline leaks.",
            "Sewage": "Untreated or partially treated wastewater discharge from municipal or residential sources.",
            "Industrial Waste": "Chemical and heavy metal contamination from manufacturing, mining, or industrial processing facilities.",
        }

        actions = {
            "Clean Water": "Continue regular monitoring. No immediate action required.",
            "Algal Bloom": "1) Deploy aeration systems to increase dissolved oxygen. 2) Investigate upstream nutrient sources. 3) Monitor for cyanotoxins. 4) Issue advisory for recreational water use.",
            "Oil Spill": "1) IMMEDIATELY deploy containment booms. 2) Activate oil spill response team. 3) Notify environmental protection authorities. 4) Begin skimming/recovery operations. 5) Monitor wildlife impact.",
            "Sewage": "1) Identify and block discharge source. 2) Deploy chlorination/UV treatment units. 3) Test for pathogenic bacteria (E. coli, Coliform). 4) Issue public health advisory for surrounding areas.",
            "Industrial Waste": "1) IMMEDIATELY identify and shut down discharge source. 2) Collect water samples for heavy metal analysis. 3) Notify environmental regulatory authority. 4) Deploy neutralization agents if pH is affected. 5) Evacuate if toxic fumes detected.",
        }

        health_impacts = {
            "Clean Water": "No significant health risks at current levels.",
            "Algal Bloom": "Potential exposure to cyanotoxins causing skin irritation, gastrointestinal issues, and liver damage. Harmful to aquatic ecosystem balance.",
            "Oil Spill": "Carcinogenic compounds (benzene, PAHs) pose serious long-term health risks. Acute exposure may cause respiratory issues and skin conditions.",
            "Sewage": "High risk of waterborne diseases including cholera, typhoid, and hepatitis. Pathogenic bacteria and viruses present significant public health threat.",
            "Industrial Waste": "Heavy metals (lead, mercury, cadmium) cause neurological damage, kidney failure, and cancer. Persistent organic pollutants bioaccumulate in the food chain.",
        }

        risk_level = risk_levels.get(pollution_class, "MODERATE")

        return f"""## 🔬 Environmental Risk Assessment

**Risk Level: {risk_level}**

### Pollution Analysis
**Detected:** {pollution_class} | **Severity:** {severity} | **Confidence:** {confidence:.1%}
**Location:** {location}

**Likely Sources:** {sources.get(pollution_class, 'Unknown pollution source.')}

### Health Impact Assessment
{health_impacts.get(pollution_class, 'Health impact assessment unavailable.')}

### Recommended Actions
{actions.get(pollution_class, 'Consult environmental specialists for appropriate response.')}

### Monitoring Recommendation
{'Increase monitoring frequency to every 6 hours.' if severity == 'High' else 'Monitor every 24 hours.' if severity == 'Medium' else 'Standard weekly monitoring sufficient.'}

---
*Analysis generated by AquaShield AI (Offline Mode) | Severity Score: {severity_score:.2f}/1.00*
*For AI-powered detailed analysis, connect Gemma 4 via Ollama or Hugging Face.*"""

    def _alert_fallback(
        self, pollution_class: str, severity: str, confidence: float, location: str
    ) -> str:
        """Generate alert message fallback."""
        urgency = {
            "Low": "ADVISORY",
            "Medium": "WARNING",
            "High": "CRITICAL ALERT",
        }

        return (
            f"🚨 {urgency.get(severity, 'ALERT')}: {pollution_class} detected at {location} "
            f"with {severity} severity ({confidence:.1%} confidence). "
            f"{'Immediate action required. Deploy response team.' if severity == 'High' else 'Increased monitoring recommended. Investigate pollution source.'}"
        )
