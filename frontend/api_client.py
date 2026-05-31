# frontend/api_client.py
import requests
from typing import Dict, Optional


class APIClient:
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url

    def consult(
        self,
        symptoms: str,
        age: Optional[int] = None,
        gender: Optional[str] = None,
        medical_history: Optional[list] = None,
        session_id: Optional[str] = None,
    ) -> Dict:
        response = requests.post(
            f"{self.base_url}/api/consult",
            json={
                "symptoms": symptoms,
                "age": age,
                "gender": gender,
                "medical_history": medical_history or [],
                "session_id": session_id,
            },
            timeout=120,
        )
        response.raise_for_status()
        return response.json()

    def health_check(self) -> bool:
        try:
            r = requests.get(f"{self.base_url}/api/health", timeout=5)
            return r.status_code == 200
        except requests.RequestException:
            return False
