from pydantic import BaseModel


class CropInput(BaseModel):
    N: float          # Nitrógeno en el suelo
    P: float          # Fósforo
    K: float          # Potasio
    temperature: float # Temperatura en °C
    humidity: float    # Humedad relativa %
    ph: float          # pH del suelo
    rainfall: float    # Precipitaciones en mm

    # Ejemplo visual para la documentación interactiva de FastAPI (Swagger)
    class Config:
        json_schema_extra = {
            "example": {
                "N": 90.0,
                "P": 42.0,
                "K": 43.0,
                "temperature": 20.87,
                "humidity": 82.00,
                "ph": 6.50,
                "rainfall": 202.93
            }
        }