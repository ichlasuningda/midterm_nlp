import mysql.connector
from typing import Any, Text, Dict, List
from rasa_sdk import Action, Tracker
from rasa_sdk.executor import CollectingDispatcher
from rasa_sdk.events import SlotSet

DB_CONFIG = {
    'host': 'localhost', 
    'user': 'root', 
    'password': '', 
    'database': 'skincare_db'
            }

class ActionGetSkincareRecommendation(Action):
    def name(self) -> Text: return "action_get_skincare_recommendation"
    def run(self, dispatcher: CollectingDispatcher, tracker: Tracker, domain: Dict) -> [List]:
        skin_type, prod_cat = tracker.get_slot("skin_type"), tracker.get_slot("prod_cat")
        excluded_ids = tracker.get_slot("excluded_ids") or []
        if not skin_type or not prod_cat:
            dispatcher.utter_message(text="Maaf, saya butuh info jenis kulit dan kategori produk.")
            return
        try:
            conn = mysql.connector.connect(**DB_CONFIG)
            cursor = conn.cursor(dictionary=True)
            query = "SELECT id, name, brand FROM products WHERE skin_type = %s AND category = %s"
            params = [skin_type, prod_cat]
            if excluded_ids:
                query += f" AND id NOT IN ({','.join(['%s'] * len(excluded_ids))})"
                params.extend(excluded_ids)
            query += " LIMIT 1"
            cursor.execute(query, tuple(params))
            product = cursor.fetchone()
            if product:
                msg = f"Untuk kulit {skin_type} dan kategori {prod_cat}, saya rekomendasikan {product['name']} dari {product['brand']}. Mau rekomendasi lain?"
                dispatcher.utter_message(text=msg)
                new_excluded_ids = excluded_ids + [product['id']]
                return
            else:
                dispatcher.utter_message(response="utter_no_more_products")
                return
        except mysql.connector.Error as err:
            print(f"Database Error: {err}")
            dispatcher.utter_message(text="Maaf, ada kesalahan saat terhubung ke database.")
            return
        finally:
            if 'conn' in locals() and conn.is_connected(): cursor.close(); conn.close()



class ActionQuerySimilarSkincare(Action):

    def name(self) -> Text:
        return "action_query_similar_skincare"

    def run(self, dispatcher: CollectingDispatcher,
            tracker: Tracker,
            domain: Dict) -> [List]:

        # 1. Ambil rekomendasi terakhir dan daftar penolakan
        last_rec = tracker.get_slot("last_recommendation")
        rejected_list = tracker.get_slot("rejected_recommendations") or []

        if not last_rec:
            dispatcher.utter_message(text="Sepertinya belum ada rekomendasi yang bisa saya berikan alternatifnya.")
            return

        # 2. Tambahkan ID produk yang ditolak ke daftar
        rejected_list.append(last_rec['id'])
        tracker.slots["rejected_recommendations"] = rejected_list
        # 3. Panggil kembali aksi pencarian utama dengan daftar penolakan yang diperbarui
        # Ini akan secara efektif mencari produk "serupa" (cocok kriteria, tapi bukan yang sudah ditolak)
        return