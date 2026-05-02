"""
NeuralShield AI - Generative AI Diagnostics Agent
Uses Google Gemini (new google-genai SDK) to analyze anomalies and generate remediation scripts.
"""

import json
import logging
import time
from typing import Dict, Any

try:
    from google import genai
    from google.genai import types
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False

logger = logging.getLogger(__name__)

# Minimum seconds between AI calls to respect free-tier rate limits
_MIN_CALL_INTERVAL = 30
_last_call_time = 0


class AIOpsAgent:
    def __init__(self, api_key: str | None = None):
        self.api_key = api_key
        self.is_ready = False

        if GENAI_AVAILABLE and self.api_key:
            self.client = genai.Client(api_key=self.api_key)
            self.is_ready = True
            logger.info("AIOpsAgent initialized successfully with Gemini.")
        else:
            if not GENAI_AVAILABLE:
                logger.warning("AIOpsAgent: google-genai library not installed.")
            else:
                logger.warning("AIOpsAgent: Missing GEMINI_API_KEY.")

    def analyze_anomaly(self, data_context: Dict[str, Any]) -> Dict[str, str]:
        """
        Send anomaly data to the LLM and get a diagnosis and remediation script.
        Returns a dictionary with 'diagnosis' and 'remediation_script'.
        """
        global _last_call_time

        if not self.is_ready:
            return {
                "diagnosis": "AI Diagnostics unavailable. Please configure GEMINI_API_KEY.",
                "remediation_script": "# AI not configured\necho 'Please set GEMINI_API_KEY'"
            }

        # Rate-limit: skip if called too recently
        now = time.time()
        elapsed = now - _last_call_time
        if elapsed < _MIN_CALL_INTERVAL:
            wait = int(_MIN_CALL_INTERVAL - elapsed)
            return {
                "diagnosis": f"AI Agent is cooling down. Please wait {wait}s before the next diagnosis.",
                "remediation_script": f"# Rate-limit active. Retry in {wait} seconds."
            }

        _last_call_time = now
        prompt = self._build_prompt(data_context)

        try:
            response = self.client.models.generate_content(
                model="gemini-2.0-flash",
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.2,
                    response_mime_type="application/json",
                ),
            )

            text = response.text.strip()
            result = json.loads(text)
            return {
                "diagnosis": result.get("diagnosis", "Failed to generate diagnosis."),
                "remediation_script": result.get("remediation_script", "# No script generated.")
            }

        except Exception as e:
            error_msg = str(e)
            if "429" in error_msg or "RESOURCE_EXHAUSTED" in error_msg:
                logger.warning("Gemini rate limit hit. Will retry after cooldown.")
                return {
                    "diagnosis": "AI Agent quota temporarily exhausted. It will auto-recover in ~60 seconds.",
                    "remediation_script": "# Gemini free-tier limit reached.\n# The system will automatically retry on the next anomaly."
                }
            logger.error(f"LLM Generation Error: {e}")
            return {
                "diagnosis": f"Error contacting AI Agent: {error_msg}",
                "remediation_script": "# Error occurred during generation."
            }

    def _build_prompt(self, context: Dict[str, Any]) -> str:
        """Construct the prompt for the LLM."""

        score = context.get('anomaly_score', 'Unknown')
        severity = context.get('severity', 'Unknown')
        values = context.get('recent_values', [])

        # Calculate some basic stats to help the LLM
        if values:
            avg = sum(values) / len(values)
            max_val = max(values)
            min_val = min(values)
            stats_str = f"Average: {avg:.2f}, Max: {max_val:.2f}, Min: {min_val:.2f}"
        else:
            stats_str = "No recent values provided."

        return f"""
        You are an elite Senior DevOps Engineer and Cybersecurity Expert working for NeuralShield AI.
        An automated anomaly detection system just flagged a critical event.
        
        CONTEXT:
        - Severity: {severity}
        - Anomaly Confidence Score: {score}
        - Recent Data Window Stats: {stats_str}
        - Raw Data Window (last 30 points): {values}
        
        INSTRUCTIONS:
        1. Analyze the data pattern. If there's a huge spike, it might be a DDoS attack or memory leak. If there's a huge drop, it might be a server crash or network failure.
        2. Provide a concise, highly technical 2-sentence 'diagnosis' explaining what likely happened.
        3. Provide a 'remediation_script' containing Bash commands to mitigate the issue (e.g., restarting services, blocking IPs via iptables, clearing cache). Ensure the script is safe and heavily commented.
        
        OUTPUT FORMAT:
        You must return a valid JSON object with EXACTLY these two keys:
        {{
            "diagnosis": "string",
            "remediation_script": "string"
        }}
        """
