from fastapi import APIRouter, HTTPException
import pandas as pd
import numpy as np
import pickle
import joblib # Importante para cargar el modelo TabPFN de forma segura
import os
from tabpfn import TabPFNClassifier # Importante para que Python reconozca la clase al cargar
import torch
# Importamos el DTO que creamos en el otro archivo
from dto.CropInput import CropInput

# 1. Creamos el "Controlador" (Router) para el grupo Crop
router = APIRouter(
    prefix="/crop",         # Todas las rutas de este archivo empezarán con /crop
    tags=["Crop Prediction"] # Etiqueta para agruparlo visualmente en /docs
)

# 2. Variables para los modelos
MODEL_PATH = "modelos/crop/rf_model_crop.pkl"
ENCODER_PATH = "modelos/crop/label_encoder_crop.pkl"
TAB_PFN_PATH="modelos/crop/tabpfn_model_crop.pkl"

model_crop = None
le_crop = None
tabpfn_model_crop = None # ⬅️ Variable global para el nuevo modelo

# 3. Función para cargar los modelos en memoria
def load_crop_models():
    global model_crop, le_crop, tabpfn_model_crop
    
    # --- Cargar Modelo Original y Encoder ---
    if not os.path.exists(MODEL_PATH) or not os.path.exists(ENCODER_PATH):
        print("❌ Archivos .pkl de Crop (RF/Encoder) no encontrados en 'modelos/'.")
    else:
        try:
            with open(MODEL_PATH, "rb") as f:
                model_crop = pickle.load(f)
            with open(ENCODER_PATH, "rb") as f:
                le_crop = pickle.load(f)
            print("🚜 ¡Modelo de Cultivos (Original) cargado correctamente!")
        except Exception as e:
            print(f"❌ Error al cargar modelo original Crop: {e}")

    # --- Cargar Modelo TabPFN ---
    if not os.path.exists(TAB_PFN_PATH):
        print("❌ Archivo .pkl de TabPFN no encontrado en 'modelos/'.")
    else:
        try:
            # Usamos joblib para TabPFN
            tabpfn_model_crop = joblib.load(TAB_PFN_PATH)
            print("⚡ ¡Modelo TabPFN cargado correctamente!")
        except Exception as e:
            print(f"❌ Error al cargar modelo TabPFN: {e}")
# 4. El endpoint de predicción (la ruta final será /api/v1/crop/predict)
@router.post("/predict")
def predict_crop(data: CropInput):
    if model_crop is None or le_crop is None:
        raise HTTPException(status_code=500, detail="El modelo de Cultivos no está disponible.")
    
    try:
        # Convertimos el DTO a DataFrame (data.dict() en Pydantic V1 o data.model_dump() en V2)
        input_dict = data.dict() if hasattr(data, 'dict') else data.model_dump()
        df_input = pd.DataFrame([input_dict])
        
        # Predicción
        prediction_numeric = model_crop.predict(df_input)
        crop_name = le_crop.inverse_transform(prediction_numeric)[0]
        
        # Probabilidades
        probabilities = model_crop.predict_proba(df_input)
        confidence = float(np.max(probabilities))
        
        return {
            "status": "success",
            "prediction_code": int(prediction_numeric[0]),
            "recommended_crop": crop_name,
            "confidence": round(confidence, 4)
        }
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error en la predicción: {str(e)}")
    
    # 5. NUEVO endpoint de predicción con TabPFN (Ruta: /api/v1/crop/predict-tabpfn)
@router.post("/predict-tabpfn")
def predict_crop_tabpfn(data: CropInput):
    if tabpfn_model_crop is None or le_crop is None:
        raise HTTPException(status_code=500, detail="El modelo TabPFN no está disponible.")
    
    try:
        # Convertimos el DTO a DataFrame
        input_dict = data.dict() if hasattr(data, 'dict') else data.model_dump()
        df_input = pd.DataFrame([input_dict])
        
        # Predicción con TabPFN
        prediction_numeric = tabpfn_model_crop.predict(df_input)
        
        # Asumiendo que TabPFN fue entrenado con las mismas etiquetas codificadas
        crop_name = le_crop.inverse_transform(prediction_numeric)[0]
        
        # Probabilidades con TabPFN
        probabilities = tabpfn_model_crop.predict_proba(df_input)
        confidence = float(np.max(probabilities))
        
        return {
            "status": "success",
            "model_used": "TabPFN",
            "prediction_code": int(prediction_numeric[0]),
            "recommended_crop": crop_name,
            "confidence": round(confidence, 4)
        }
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error en la predicción TabPFN: {str(e)}")