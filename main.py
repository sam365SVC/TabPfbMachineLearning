from fastapi import FastAPI

# Importar el controlador de cultivos y su función de carga
from controller.crop_controller import router as crop_router
from controller.crop_controller import load_crop_models

from controller.credit_controller import router as credit_router
from controller.credit_controller import load_credit_models

app = FastAPI(
    title="API de Predicciones ML - Arquitectura Modular",
    description="Backend separado por Controladores y DTOs",
    version="1.0"
)

# 1. Evento de inicio: Cargar modelos a la RAM
@app.on_event("startup")
def startup_event():
    print("Iniciando servicios...")
    load_crop_models()
    load_credit_models()
    # Cuando agregues creditos, llamarías a load_credit_models() aquí

# 2. Conectar los Controladores a la API Principal
# Le agregamos un prefijo /api/v1 para buenas prácticas de versionamiento
app.include_router(crop_router, prefix="/api/v1")
app.include_router(credit_router, prefix="/api/v1")

# Endpoint base de salud de la API
@app.get("/")
def home():
    return {"mensaje": "API Modular funcionando. Visita http://127.0.0.1:8000/docs"}