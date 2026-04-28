from __future__ import annotations

import json
import os
from urllib import error, request

from dotenv import load_dotenv

load_dotenv()

GEMMA_BACKEND = os.getenv("GEMMA_BACKEND", "ollama").strip().lower()
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma3:4b")
HF_MODEL_ID = os.getenv("GEMMA_MODEL_NAME", "google/gemma-3-1b-it")
GEMMA_MAX_TOKENS = int(os.getenv("GEMMA_MAX_TOKENS", "300"))
GEMMA_TEMPERATURE = float(os.getenv("GEMMA_TEMPERATURE", "0.7"))

_tokenizer = None
_model = None


def get_gemma_backend() -> str:
    return GEMMA_BACKEND


def get_gemma_model_id() -> str:
    if GEMMA_BACKEND == "ollama":
        return OLLAMA_MODEL
    return HF_MODEL_ID


def _load_huggingface_model():
    global _tokenizer, _model
    if _model is not None and _tokenizer is not None:
        return _tokenizer, _model

    hf_token = os.getenv("HF_TOKEN")
    if not hf_token:
        raise RuntimeError("HF_TOKEN is not set.")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _tokenizer = AutoTokenizer.from_pretrained(HF_MODEL_ID, token=hf_token)

    model_kwargs = {"token": hf_token}
    try:
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
        )
        model_kwargs["device_map"] = "auto"
    except Exception:
        model_kwargs["torch_dtype"] = torch.float32

    try:
        _model = AutoModelForCausalLM.from_pretrained(HF_MODEL_ID, **model_kwargs)
    except Exception:
        _model = AutoModelForCausalLM.from_pretrained(
            HF_MODEL_ID,
            token=hf_token,
            torch_dtype=torch.float32,
        )

    return _tokenizer, _model


def _build_prompt(prediction: dict, location: str = "Unknown") -> str:
    label = prediction["label"].replace("_", " ").title()
    confidence = prediction["confidence"]
    severity = prediction["severity"]
    polluted = prediction["is_polluted"]

    if not polluted:
        system_prompt = (
            "You are AquaShield AI, an environmental water quality expert system. "
            "Provide brief, factual, professional analysis. No markdown formatting. "
            "Keep response under 150 words."
        )
        user_prompt = (
            f"A CNN model analyzed a satellite water image at location '{location}' "
            f"and detected: Clean Water with {confidence}% confidence.\n"
            "Provide a brief positive assessment confirming water quality is acceptable "
            "and note any standard monitoring recommendations."
        )
    else:
        system_prompt = (
            "You are AquaShield AI, an environmental water quality expert system. "
            "Provide structured analysis in exactly this format:\n"
            "RISK LEVEL: [level]\n"
            "ENVIRONMENTAL IMPACT: [2 sentences]\n"
            "HEALTH CONCERNS: [1-2 sentences]\n"
            "IMMEDIATE ACTIONS: [2-3 bullet points starting with -]\n"
            "LONG-TERM RECOMMENDATIONS: [1-2 bullet points starting with -]\n"
            "No extra text outside this format."
        )
        user_prompt = (
            "A CNN pollution detection model reported:\n"
            f"- Pollution Type: {label}\n"
            f"- Detection Confidence: {confidence}%\n"
            f"- Severity Level: {severity}\n"
            f"- Location: {location}\n\n"
            "Generate a complete environmental risk assessment and action plan."
        )

    return f"{system_prompt}\n\n{user_prompt}"


def _call_ollama(prompt: str) -> str:
    payload = json.dumps(
        {
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": GEMMA_TEMPERATURE,
                "num_predict": GEMMA_MAX_TOKENS,
            },
        }
    ).encode("utf-8")
    req = request.Request(
        f"{OLLAMA_BASE_URL}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=120) as response:
            data = json.loads(response.read().decode("utf-8"))
    except error.URLError as exc:
        raise RuntimeError(f"Ollama request failed: {exc}") from exc

    text = data.get("response", "").strip()
    if not text:
        raise RuntimeError("Ollama returned an empty response.")
    return text


def _call_huggingface(prompt: str) -> str:
    try:
        tokenizer, model = _load_huggingface_model()
        import torch
    except Exception as exc:
        raise RuntimeError(f"Hugging Face model load failed: {exc}") from exc

    try:
        if hasattr(tokenizer, "apply_chat_template"):
            messages = [{"role": "user", "content": prompt}]
            input_ids = tokenizer.apply_chat_template(
                messages,
                return_tensors="pt",
                add_generation_prompt=True,
            ).to(model.device)
        else:
            input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)

        pad_token_id = tokenizer.eos_token_id
        with torch.no_grad():
            output = model.generate(
                input_ids,
                max_new_tokens=300,
                temperature=0.7,
                do_sample=True,
                pad_token_id=pad_token_id,
            )
        decoded = tokenizer.decode(output[0][input_ids.shape[-1] :], skip_special_tokens=True)
        text = decoded.strip()
        if not text:
            raise RuntimeError("Hugging Face model returned an empty response.")
        return text
    except Exception as exc:
        raise RuntimeError(f"Hugging Face generation failed: {exc}") from exc


def generate_analysis_details(prediction: dict, location: str = "Unknown") -> dict:
    """
    Returns a dict with report text plus source metadata for dashboard/database usage.
    """
    prompt = _build_prompt(prediction, location)
    backend = get_gemma_backend()
    model_id = get_gemma_model_id()

    try:
        if backend == "ollama":
            report = _call_ollama(prompt)
            return {"report": report, "source": "ollama", "model_id": model_id, "error": None}
        if backend == "huggingface":
            report = _call_huggingface(prompt)
            return {"report": report, "source": "huggingface", "model_id": model_id, "error": None}
        raise RuntimeError(f"Unsupported GEMMA_BACKEND: {backend}")
    except Exception as exc:
        return {
            "report": generate_fallback_report(prediction),
            "source": "fallback",
            "model_id": None,
            "error": str(exc),
        }


def generate_analysis(prediction: dict, location: str = "Unknown") -> str:
    """
    prediction dict keys: label, confidence, severity, is_polluted
    Returns a structured Gemma-generated environmental report.
    """
    return generate_analysis_details(prediction, location)["report"]


FALLBACK_REPORTS = {
    "clean_water": (
        "Water quality appears normal. No contamination detected. "
        "Standard periodic monitoring is recommended to maintain quality."
    ),
    "algal_bloom": (
        "RISK LEVEL: {severity}\n"
        "ENVIRONMENTAL IMPACT: Harmful algal bloom detected. Excessive nutrient "
        "runoff is likely causing oxygen depletion and ecological stress.\n"
        "HEALTH CONCERNS: Toxic cyanobacteria may be present. Avoid direct water "
        "contact and do not consume water from this source.\n"
        "IMMEDIATE ACTIONS:\n"
        "- Issue a public health advisory for the affected water body\n"
        "- Collect water samples for toxin testing\n"
        "- Restrict recreational and fishing activities\n"
        "LONG-TERM RECOMMENDATIONS:\n"
        "- Investigate upstream nutrient runoff sources\n"
        "- Implement watershed nutrient reduction measures"
    ),
    "oil_spill": (
        "RISK LEVEL: {severity}\n"
        "ENVIRONMENTAL IMPACT: Oil contamination detected on the water surface. "
        "The slick can block oxygen exchange and seriously harm aquatic life and shore ecosystems.\n"
        "HEALTH CONCERNS: Water is unsafe for human use. Hydrocarbon compounds may create severe toxic exposure risks.\n"
        "IMMEDIATE ACTIONS:\n"
        "- Deploy containment booms immediately\n"
        "- Alert the environmental response team\n"
        "- Identify and stop the discharge source\n"
        "LONG-TERM RECOMMENDATIONS:\n"
        "- Conduct ecological damage assessment\n"
        "- Track remediation progress and legal accountability"
    ),
    "sewage": (
        "RISK LEVEL: {severity}\n"
        "ENVIRONMENTAL IMPACT: Sewage contamination detected. High bacterial load "
        "and organic waste can sharply degrade water quality.\n"
        "HEALTH CONCERNS: There is a high risk of waterborne disease exposure, including cholera, typhoid, and hepatitis.\n"
        "IMMEDIATE ACTIONS:\n"
        "- Shut off the identified sewage outfall point\n"
        "- Issue a public health warning and restrict access\n"
        "- Deploy emergency treatment if the source is used for supply\n"
        "LONG-TERM RECOMMENDATIONS:\n"
        "- Audit sewage treatment capacity and infrastructure\n"
        "- Install real-time monitoring at discharge points"
    ),
    "industrial_waste": (
        "RISK LEVEL: {severity}\n"
        "ENVIRONMENTAL IMPACT: Industrial chemical discharge detected. Heavy metals "
        "or toxic compounds may cause long-term ecological damage.\n"
        "HEALTH CONCERNS: Severe poisoning risk exists if the water or affected fish are consumed.\n"
        "IMMEDIATE ACTIONS:\n"
        "- Report to the pollution control authority immediately\n"
        "- Identify the responsible facility and stop discharge\n"
        "- Collect water and sediment samples for chemical analysis\n"
        "LONG-TERM RECOMMENDATIONS:\n"
        "- Require effluent treatment and compliance monitoring\n"
        "- Establish continuous downstream quality checks"
    ),
}


def generate_fallback_report(prediction: dict) -> str:
    label = prediction["label"]
    severity = prediction["severity"]
    template = FALLBACK_REPORTS.get(label, "Analysis unavailable.")
    return template.format(severity=severity)
