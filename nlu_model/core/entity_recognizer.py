import re
from typing import List

class EntityRecognizer:
    def __init__(self):
        print("Inisialisasi Entity Recognizer (Regex)...")
        self.patterns = {
            'skin_type': {'patterns': [r'berminyak', r'kering', r'kombinasi', r'normal', r'oily']},
            'prod_ingredient': {'patterns': [r'niacinamide', r'vit c', r'vitamin c', r'AHA', r'BHA', r'PHA', r'alpha arbutin', r'retinol', r'hyaluron acid', r'salicylic acid', r'centella']},
            'prod_cat': {'patterns': [r'serum',  r'sunscreen', r'moisturizer', r'facialwach']},
            'prod_brand': {'patterns': [r'avoskin' ,r'azarine', r'biyu', r'carasun', r'emina', r'erha' r'glad2glow', r'hale', r'haple', r'harlette', r'kahf' r'kleveru' ,r'labore', r'NPure', r'scarlett', r'wardah', r'whitelab']}
        }
        print("Entity Recognizer siap.")

    def recognize(self, text: str) -> List[dict]:
        found_entities = []
        for entity_name, details in self.patterns.items():
            for pattern in details['patterns']:
                matches = re.finditer(r'\b' + pattern + r'\b', text, re.IGNORECASE)
                for match in matches:
                    found_entities.append({
                        "entity": entity_name,
                        "value": match.group(0),
                        "start": match.start(),
                        "end": match.end()
                    })
        return found_entities