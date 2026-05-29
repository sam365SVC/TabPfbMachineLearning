from fastapi import APIRouter, HTTPException
import pandas as pd
import numpy as np
import pickle
import joblib
import os
from tabpfn import TabPFNClassifier

# Importamos el DTO de Credit
from dto.CreditInput import CreditInput

# 1. Creamos el Router para el grupo Credit
router = APIRouter(
    prefix="/credit",           # Todas las rutas de este archivo empezarán con /credit
    tags=["Credit Prediction"]  # Etiqueta para agruparlo visualmente en /docs
)

# 2. Variables con las rutas a los modelos según tu imagen
MODEL_PATH = "modelos/credit/rf_model_german.pkl"
ENCODER_PATH = "modelos/credit/label_encoder_german.pkl"
TAB_PFN_PATH = "modelos/credit/tabpfn_model_german.pkl"

model_credit = None
le_credit = None
tabpfn_model_credit = None

# 3. Función para cargar los modelos en memoria al iniciar la API
def load_credit_models():
    global model_credit, le_credit, tabpfn_model_credit
    
    # --- Cargar Random Forest y Encoder ---
    if not os.path.exists(MODEL_PATH) or not os.path.exists(ENCODER_PATH):
        print("❌ Archivos .pkl de Credit (RF/Encoder) no encontrados en 'modelos/credit/'.")
    else:
        try:
            with open(MODEL_PATH, "rb") as f:
                model_credit = pickle.load(f)
            with open(ENCODER_PATH, "rb") as f:
                le_credit = pickle.load(f)
            print("💳 ¡Modelo de Crédito (Random Forest) cargado correctamente!")
        except Exception as e:
            print(f"❌ Error al cargar modelo RF de Crédito: {e}")

    # --- Cargar Modelo TabPFN ---
    if not os.path.exists(TAB_PFN_PATH):
        print("❌ Archivo .pkl de TabPFN de Crédito no encontrado en 'modelos/credit/'.")
    else:
        try:
            tabpfn_model_credit = joblib.load(TAB_PFN_PATH)
            print("⚡ ¡Modelo TabPFN de Crédito cargado correctamente!")
        except Exception as e:
            print(f"❌ Error al cargar modelo TabPFN de Crédito: {e}")


# 4. Endpoint para el modelo tradicional (Random Forest)
# 4. Endpoint para el modelo tradicional (Random Forest)
@router.post("/predict")
def predict_credit(data: CreditInput):
    if model_credit is None or le_credit is None:
        raise HTTPException(status_code=500, detail="El modelo RF de Crédito no está disponible.")
    
    try:
        # 🔥 CRUCIAL: Usamos by_alias=True para mantener las mayúsculas y espacios
        input_dict = data.model_dump(by_alias=True) if hasattr(data, 'model_dump') else data.dict(by_alias=True)
        df_input = pd.DataFrame([input_dict])
        
        # Predicción
        prediction_numeric = model_credit.predict(df_input)
        risk_label = le_credit.inverse_transform(prediction_numeric)[0]
        
        # Probabilidades
        probabilities = model_credit.predict_proba(df_input)
        confidence = float(np.max(probabilities))
        
        return {
            "status": "success",
            "model_used": "Random Forest",
            "prediction_code": int(prediction_numeric[0]),
            "risk_assessment": risk_label, # Ej: "Good" o "Bad"
            "confidence": round(confidence, 4)
        }
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error en la predicción de crédito (RF): {str(e)}")


# 5. Endpoint para el modelo TabPFN
@router.post("/predict-tabpfn")
def predict_credit_tabpfn(data: CreditInput):
    if tabpfn_model_credit is None or le_credit is None:
        raise HTTPException(status_code=500, detail="El modelo TabPFN de Crédito no está disponible.")
    
    try:
        # 🔥 CRUCIAL: Usamos by_alias=True para mantener las mayúsculas y espacios
        input_dict = data.model_dump(by_alias=True) if hasattr(data, 'model_dump') else data.dict(by_alias=True)
        df_input = pd.DataFrame([input_dict])
        
        # Predicción con TabPFN
        prediction_numeric = tabpfn_model_credit.predict(df_input)
        risk_label = le_credit.inverse_transform(prediction_numeric)[0]
        
        # Probabilidades
        probabilities = tabpfn_model_credit.predict_proba(df_input)
        confidence = float(np.max(probabilities))
        
        return {
            "status": "success",
            "model_used": "TabPFN",
            "prediction_code": int(prediction_numeric[0]),
            "risk_assessment": risk_label,
            "confidence": round(confidence, 4)
        }
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error en la predicción de crédito (TabPFN): {str(e)}")