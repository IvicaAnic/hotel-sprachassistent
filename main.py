from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from google import genai
import speech_recognition as sr
import json
import io
import os
import time
from datetime import datetime
from zoneinfo import ZoneInfo

app = FastAPI()
client = genai.Client()

DB_FILE = "hotel_anfragen.json"

# --- 1. HOTEL-WISSEN & LIVE-AUFTRÄGE (JSON) ---

def lade_daten():
    if not os.path.exists(DB_FILE):
        daten = {
            "hotel_info": {
                "name": "Hotel Adriatik Split & Dalmatia",
                "wlan_name": "Adriatik_Guest_5G",
                "wlan_passwort": "Dalmatia2026",
                "fruehstueck": "07:00 bis 10:30 Uhr auf der Meerblick-Terrasse",
                "abendessen": "18:30 bis 21:30 Uhr",
                "pool_spa": "08:00 bis 21:00 Uhr (Handtücher an der Poolbar)",
                "checkout": "Bis 11:00 Uhr (Late Check-out bis 14:00 Uhr für 35 Euro möglich)",
                "flughafen_transfer": "Split Airport (SPU), Fahrzeit ca. 35 Min., Preis 45 Euro",
                "strand_info": "Privatstrand 80 Meter entfernt, Liegen für Hotelgäste kostenlos"
            },
            "wellness_slots": ["10:00", "11:30", "14:00", "16:00", "17:30"],
            "gebuchte_wellness": [
                {"zimmer": "204", "uhrzeit": "14:00", "leistung": "Dalmatinische Aroma-Massage"}
            ],
            "offene_aufgaben": [
                {
                    "id": 1,
                    "zeit": "09:15",
                    "zimmer": "108",
                    "abteilung": "Housekeeping",
                    "anliegen": "2 frische Strandtücher und extra Kopfkissen",
                    "status": "Offen"
                },
                {
                    "id": 2,
                    "zeit": "10:05",
                    "zimmer": "312",
                    "abteilung": "Rezeption",
                    "anliegen": "Flughafen-Taxi nach Split morgen um 08:30 Uhr",
                    "status": "Offen"
                }
            ]
        }
        speichere_daten(daten)
    with open(DB_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

def speichere_daten(daten):
    with open(DB_FILE, "w", encoding="utf-8") as f:
        json.dump(daten, f, ensure_ascii=False, indent=2)

# --- 2. PYDANTIC MODELLE ---

class HotelAntwort(BaseModel):
    antwort_text: str             # Wird dem Gast laut vorgelesen (ohne Sonderzeichen)
    erkannte_zimmernummer: str    # z.B. "204" oder ""
    abteilung: str                # "Rezeption", "Housekeeping", "Technik", "Wellness" oder "Info"
    aufgabe_erstellen: bool       # True, wenn Personal etwas erledigen/bringen/buchen muss
    aufgaben_text: str            # Kurze Zusammenfassung für das Hotel-Personal
    wellness_uhrzeit: str         # z.B. "16:00" falls Wellness gebucht wurde, sonst ""

class TextAnfrage(BaseModel):
    frage: str
    zimmer: str = ""
    sprache: str = "de-DE"

class DirekterAuftrag(BaseModel):
    zimmer: str
    abteilung: str
    anliegen: str

# --- 3. GEMINI HOTEL-CONCIERGE LOGIK ---

def verarbeite_gastanfrage(user_text: str, zimmer_nr: str = "", sprache: str = "de-DE") -> dict:
    jetzt = datetime.now(ZoneInfo("Europe/Berlin")).strftime("%H:%M")
    daten = lade_daten()
    info = daten["hotel_info"]

    belegt_wellness = [w["uhrzeit"] for w in daten["gebuchte_wellness"]]
    freie_wellness = [z for z in daten["wellness_slots"] if z not in belegt_wellness]

    sprache_hinweis = {
        "de-DE": "Antworte auf Deutsch.",
        "en-US": "Answer in English.",
        "hr-HR": "Odgovori na hrvatskom jeziku."
    }.get(sprache, "Antworte in der Sprache des Gastes (Deutsch, Englisch oder Kroatisch).")

    prompt = f"""Du bist der digitale 24/7 KI-Hotel-Concierge im '{info["name"]}' in Dalmatien (Kroatien).
Aktuelle Uhrzeit: {jetzt} Uhr.
Hinterlegte Zimmernummer des Gastes: "{zimmer_nr}" (falls leer, versuche sie aus dem Text zu erkennen).
{sprache_hinweis}

Hotel-Fakten (beantworte Fragen dazu sofort ohne Personal zu belasten):
- WLAN: Netzwerk '{info["wlan_name"]}', Passwort '{info["wlan_passwort"]}'
- Frühstück: {info["fruehstueck"]}
- Abendessen: {info["abendessen"]}
- Pool & Spa: {info["pool_spa"]}
- Check-out: {info["checkout"]}
- Flughafen-Transfer: {info["flughafen_transfer"]}
- Strand: {info["strand_info"]}
- Freie Massage/Spa-Termine heute: {", ".join(freie_wellness) if freie_wellness else "Heute ausgebucht"}

Anfrage des Gastes: "{user_text}"

Deine Regeln:
1. Wenn der Gast nur eine Info fragt (WLAN, Frühstück, Strand, Check-out), beantworte sie herzlich und setze 'aufgabe_erstellen' auf false.
2. Wenn der Gast etwas benötigt (Handtücher, Reinigung, Klimaanlage defekt, Taxi, Late Check-out, Massage-Termin):
   - Prüfe, ob die Zimmernummer bekannt ist (entweder '{zimmer_nr}' oder im Satz genannt).
   - Wenn KEINE Zimmernummer bekannt ist, frage höflich nach der Zimmernummer und setze 'aufgabe_erstellen' auf false.
   - Wenn die Zimmernummer bekannt ist, bestätige die Erledigung freundlich, setze 'aufgabe_erstellen' auf true, wähle die passende 'abteilung' ("Housekeeping", "Rezeption", "Technik" oder "Wellness") und schreibe eine klare kurze 'aufgaben_text' für das Personal.
3. WICHTIG für 'antwort_text': Keine Sternchen (*), Rauten (#) oder Sonderzeichen verwenden, damit die Sprachausgabe flüssig vorliest.
"""

    for versuch in range(2):
        try:
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": HotelAntwort,
                },
            )
            ergebnis = json.loads(response.text)
            break
        except Exception as e:
            if "429" in str(e) and versuch == 0:
                time.sleep(5)
                continue
            return {
                "status": "error",
                "text": user_text,
                "answer": "Entschuldigung, die Verbindung ist kurz unterbrochen. Bitte versuchen Sie es gleich noch einmal."
            }

    finale_zimmer = ergebnis.get("erkannte_zimmernummer") or zimmer_nr
    if ergebnis.get("aufgabe_erstellen") and finale_zimmer:
        neue_id = max([a["id"] for a in daten["offene_aufgaben"]], default=0) + 1
        daten["offene_aufgaben"].append({
            "id": neue_id,
            "zeit": jetzt,
            "zimmer": finale_zimmer,
            "abteilung": ergebnis.get("abteilung") or "Rezeption",
            "anliegen": ergebnis.get("aufgaben_text") or user_text,
            "status": "Offen"
        })
        if ergebnis.get("wellness_uhrzeit"):
            daten["gebuchte_wellness"].append({
                "zimmer": finale_zimmer,
                "uhrzeit": ergebnis["wellness_uhrzeit"],
                "leistung": ergebnis.get("aufgaben_text") or "Spa-Termin"
            })
        speichere_daten(daten)

    return {
        "status": "ok",
        "text": user_text,
        "answer": ergebnis.get("antwort_text", ""),
        "zimmer": finale_zimmer,
        "auftrag_gespeichert": ergebnis.get("aufgabe_erstellen", False)
    }

# --- 4. API ENDPOINTS ---

@app.get("/", response_class=HTMLResponse)
async def serve_guest_ui():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.get("/personal", response_class=HTMLResponse)
async def serve_staff_ui():
    """Eigene Tablet-Ansicht für Rezeption, Housekeeping, Technik & Wellness."""
    with open("personal.html", "r", encoding="utf-8") as f:
        return f.read()

@app.get("/daten")
async def get_hotel_daten():
    return lade_daten()

@app.post("/auftrag")
async def direkter_auftrag(auftrag: DirekterAuftrag):
    jetzt = datetime.now(ZoneInfo("Europe/Berlin")).strftime("%H:%M")
    daten = lade_daten()
    neue_id = max([a["id"] for a in daten["offene_aufgaben"]], default=0) + 1
    daten["offene_aufgaben"].append({
        "id": neue_id,
        "zeit": jetzt,
        "zimmer": auftrag.zimmer,
        "abteilung": auftrag.abteilung,
        "anliegen": auftrag.anliegen,
        "status": "Offen"
    })
    speichere_daten(daten)
    return {
        "status": "ok",
        "answer": f"Vielen Dank, Zimmer {auftrag.zimmer}. Wir haben {auftrag.abteilung} informiert: {auftrag.anliegen}."
    }

@app.post("/erledigt/{aufgabe_id}")
async def aufgabe_erledigt(aufgabe_id: int):
    daten = lade_daten()
    for a in daten["offene_aufgaben"]:
        if a["id"] == aufgabe_id:
            a["status"] = "Erledigt"
    speichere_daten(daten)
    return {"status": "ok"}

@app.delete("/aufgabe/{aufgabe_id}")
async def aufgabe_loeschen(aufgabe_id: int):
    """Erledigte oder Test-Aufgaben aus dem Board entfernen."""
    daten = lade_daten()
    daten["offene_aufgaben"] = [a for a in daten["offene_aufgaben"] if a["id"] != aufgabe_id]
    speichere_daten(daten)
    return {"status": "ok"}

@app.post("/ask-text")
async def ask_text_endpoint(anfrage: TextAnfrage):
    if not anfrage.frage.strip():
        return {"status": "error", "text": "", "answer": "Bitte stellen Sie Ihre Frage."}
    return verarbeite_gastanfrage(anfrage.frage.strip(), anfrage.zimmer.strip(), anfrage.sprache)

@app.post("/transcribe")
async def transcribe_and_answer(file: UploadFile = File(...), zimmer: str = "", sprache: str = "de-DE"):
    audio_bytes = await file.read()
    recognizer = sr.Recognizer()

    with sr.AudioFile(io.BytesIO(audio_bytes)) as source:
        audio_data = recognizer.record(source)

    try:
        user_text = recognizer.recognize_google(audio_data, language=sprache)
    except sr.UnknownValueError:
        return {
            "status": "error",
            "text": "",
            "answer": "Ich habe Sie akustisch leider nicht verstanden. Bitte tippen Sie auf den roten Knopf und sprechen Sie erneut."
        }
    except sr.RequestError as e:
        return {
            "status": "error",
            "text": "",
            "answer": f"Technisches Problem bei der Spracherkennung: {e}"
        }

    return verarbeite_gastanfrage(user_text, zimmer, sprache)
