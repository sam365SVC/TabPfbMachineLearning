from pydantic import BaseModel, Field
from typing import Optional

class CreditInput(BaseModel):
    # Usamos alias para que coincidan EXACTAMENTE con las columnas del DataFrame
    age: int = Field(..., alias="Age")
    sex: str = Field(..., alias="Sex")
    job: int = Field(..., alias="Job")
    housing: str = Field(..., alias="Housing")
    
    # Optional porque en tu vista previa se ve que tienen valores "NaN"
    saving_accounts: Optional[str] = Field(None, alias="Saving accounts")
    checking_account: Optional[str] = Field(None, alias="Checking account")
    
    credit_amount: int = Field(..., alias="Credit amount")
    duration: int = Field(..., alias="Duration")
    purpose: str = Field(..., alias="Purpose")

    # Configuración para que FastAPI en /docs entienda los nombres reales
    model_config = {
        "populate_by_name": True, # Permite usar el nombre de la variable o el alias
        "json_schema_extra": {
            "example": {
                "Age": 67,
                "Sex": "male",
                "Job": 2,
                "Housing": "own",
                "Saving accounts": None,
                "Checking account": "little",
                "Credit amount": 1169,
                "Duration": 6,
                "Purpose": "radio/TV"
            }
        }
    }
    
    # NOTA: Si usas una versión antigua de Pydantic (V1) y 'model_config' te da error, 
    # borra 'model_config' y usa este bloque en su lugar:
    # class Config:
    #     allow_population_by_field_name = True