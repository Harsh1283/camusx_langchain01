from pydantic import BaseModel,EmailStr,Field
from typing import Optional

class Student(BaseModel):
    
    name:str='dev'
    age:Optional[int]=None
    email:EmailStr
    cgpa:float=Field(gt=0,lt=10,default=5,description='this is decimal value representing cgpa')
new_student={'age':'32','email':'abc@gmail.com','cgpa':3}

student=Student(**new_student)


print(student.__dict__)
