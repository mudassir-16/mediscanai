@echo off
echo ========================================================
echo   Starting Rare Disease Diagnosis Web Application
echo ========================================================
echo.
echo Checking for trained model...
if not exist "models/vit_model.pth" (
    echo [ERROR] Model not found! 
    echo Please run 'python main.py' first to train the model.
    pause
    exit
)

echo.
echo Launching Flask Server...
echo Open your browser to: http://127.0.0.1:5000
echo.
python app.py
pause
