import requests
from typing import Dict, Any, Text
from rasa.nlu.components import Component
from rasa.nlu.training_data import Message

class ExternalNLU(Component):
    def __init__(self, config: Dict = None) -> None:
        super().__init__(config)
        self.nlu_api_url = self.component_config.get("url")
        
    def process(self, msg: Message, **kwargs: Any) -> None:
        try:
            res = requests.post(self.nlu_api_url, json={"text": msg.text})
            if res.status_code == 200:
                data = res.json()
                msg.set("intent", data.get("intent"), add_to_output=True)
                msg.set("entities", data.get("entities",), add_to_output=True)
            else: msg.set("intent", {"name": "nlu_fallback", "confidence": 1.0}, add_to_output=True)
        except requests.exceptions.RequestException:
            msg.set("intent", {"name": "nlu_fallback", "confidence": 1.0}, add_to_output=True)