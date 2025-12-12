from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import uvicorn


from app.routes import register, recognize, webcam


app = FastAPI(title="Face Recognition App")


# serve static and templates from project root/static and templates
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")


# include routers
app.include_router(register.router)
app.include_router(recognize.router)
app.include_router(webcam.router)




from fastapi import Request
from fastapi.responses import HTMLResponse

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})




if __name__ == "__main__":
# use --reload-exclude when running during development to avoid watching venv
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)