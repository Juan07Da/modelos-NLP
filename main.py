import torch
import time
import logging
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import (
    BertTokenizer, BertForSequenceClassification,
    RobertaTokenizer, RobertaForSequenceClassification,
    DebertaTokenizer, DebertaForSequenceClassification,
    ElectraTokenizer, ElectraForSequenceClassification,
    DistilBertTokenizer, DistilBertForSequenceClassification,
    XLNetTokenizer, XLNetForSequenceClassification
)
import os

# =========================================================
# CONFIGURAR LOGGING
# =========================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] → %(message)s",
    handlers=[logging.StreamHandler()]
)

MAX_LEN = 256
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

logging.info(f"🖥 Usando dispositivo: {device}")

app = FastAPI()

# =========================================================
# DEFINICIÓN DE MODELOS
# =========================================================

MODELOS = {
    "biobert": {
        "ruta": "modelos/modelo_cancer_biobert",
        "tokenizer": BertTokenizer,
        "model": BertForSequenceClassification
    },
    "clinicalbert": {
        "ruta": "modelos/modelo_cancer_clinicalbert",
        "tokenizer": BertTokenizer,
        "model": BertForSequenceClassification
    },
    "deberta": {
        "ruta": "modelos/modelo_cancer_deberta",
        "tokenizer": DebertaTokenizer,
        "model": DebertaForSequenceClassification
    },
    "distilbert": {
        "ruta": "modelos/modelo_cancer_distilbert",
        "tokenizer": DistilBertTokenizer,
        "model": DistilBertForSequenceClassification
    },
    "electra": {
        "ruta": "modelos/modelo_cancer_electra",
        "tokenizer": ElectraTokenizer,
        "model": ElectraForSequenceClassification
    },
    "roberta": {
        "ruta": "modelos/modelo_cancer_roberta",
        "tokenizer": RobertaTokenizer,
        "model": RobertaForSequenceClassification
    },
    "xlnet": {
        "ruta": "modelos/modelo_cancer_xlnet",
        "tokenizer": XLNetTokenizer,
        "model": XLNetForSequenceClassification
    }
}

model_objects = {}
tokenizers = {}

# =========================================================
# CARGA DE MODELOS CON LOGS Y TIEMPOS
# =========================================================

logging.info("🚀 Iniciando carga de modelos NLP...\n")

for nombre, info in MODELOS.items():

    ruta = info["ruta"]

    if not os.path.exists(ruta):
        logging.warning(f"⚠ La carpeta del modelo '{nombre}' no existe → {ruta}")
        continue

    logging.info(f"📌 Cargando modelo '{nombre}'...")

    inicio = time.time()

    try:
        tokenizers[nombre] = info["tokenizer"].from_pretrained(ruta)
        model_objects[nombre] = info["model"].from_pretrained(ruta).to(device)
        fin = time.time()
        logging.info(f"✔ Modelo '{nombre}' cargado en {fin - inicio:.2f} segundos\n")

    except Exception as e:
        logging.error(f"❌ ERROR cargando modelo '{nombre}': {e}\n")

logging.info("🔥 Todos los modelos listos para recibir predicciones.\n")

# =========================================================
# MODELO DE ENTRADA
# =========================================================

class Input(BaseModel):
    text: str

# =========================================================
# FUNCIÓN DE PREDICCIÓN (MISMA LÓGICA DE TUS SCRIPTS)
# =========================================================

def predecir(texto, model, tokenizer):
    with torch.no_grad():

        encoding = tokenizer.encode_plus(
            texto,
            add_special_tokens=True,
            max_length=MAX_LEN,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt"
        )

        input_ids = encoding["input_ids"].to(device)
        attention_mask = encoding["attention_mask"].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)

        logits = outputs.logits
        probs = torch.softmax(logits, dim=1)[0]  # vector [prob_CO, prob_CRC]

        prob_co = float(probs[0].item() * 100)
        prob_crc = float(probs[1].item() * 100)

        pred_id = 1 if prob_crc > prob_co else 0
        prob_pred = prob_crc if pred_id == 1 else prob_co

        labels = {0: "Control Sano (CO)", 1: "Cáncer Colorrectal (CRC)"}
        pred_label = labels[pred_id]

        return pred_label, prob_pred, round(prob_co, 2), round(prob_crc, 2)




# =========================================================
# ENDPOINT PARA PREDICCIÓN CON LOS 7 MODELOS
# =========================================================

@app.post("/predict_all")
def predict_all(data: Input):

    logging.info(f"🧪 Petición MULTIMODELO → texto='{data.text[:60]}...'")

    resultados = {}
    votos_CO = 0
    votos_CRC = 0

    for nombre in model_objects.keys():
        model = model_objects[nombre]
        tokenizer = tokenizers[nombre]

        try:
            pred_label, prob_pred, prob_co, prob_crc = predecir(data.text, model, tokenizer)

            resultados[nombre] = {
                "modelo": nombre,
                "prediccion": pred_label,
                "probabilidad_CO": prob_co,
                "probabilidad_CRC": prob_crc
            }

            # 🗳 Contar votos para consenso final
            if pred_label == "Control Sano (CO)":
                votos_CO += 1
            else:
                votos_CRC += 1

            logging.info(f"✔ {nombre} → {pred_label}")

        except Exception as e:
            resultados[nombre] = {
                "modelo": nombre,
                "error": str(e)
            }
            logging.error(f"❌ Error en modelo '{nombre}': {e}")

    # ORDEN FIJO DEFINIDO POR TI
    ORDER = [
        "clinicalbert",
        "biobert",
        "roberta",
        "deberta",
        "electra",
        "xlnet",
        "distilbert"
    ]

    resultados_ordenados = [resultados[n] for n in ORDER if n in resultados]

    # ===============================================
    # CONSENSO GENERAL
    # ===============================================
    total_modelos = votos_CO + votos_CRC

    if total_modelos > 0:
        if votos_CRC > votos_CO:
            consenso_final = "Cáncer Colorrectal (CRC)"
            porcentaje = (votos_CRC / total_modelos) * 100
        elif votos_CO > votos_CRC:
            consenso_final = "Control Sano (CO)"
            porcentaje = (votos_CO / total_modelos) * 100
        else:
            consenso_final = "Empate"
            porcentaje = 50.0
    else:
        consenso_final = "No disponible"
        porcentaje = 0

    consenso = {
        "resultado_general": consenso_final,
        "votos_CO": votos_CO,
        "votos_CRC": votos_CRC,
        "porcentaje_acuerdo": round(porcentaje, 2)
    }

    return {
        "descripcion_recibida": data.text,
        "predicciones": resultados_ordenados,
        "consenso": consenso
    }

