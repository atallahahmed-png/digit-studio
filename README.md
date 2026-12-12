# Digit Studio

Digit Studio is a full-stack handwritten digit classifier. A React interface lets users upload an image, while a FastAPI backend preprocesses the image and uses a trained scikit-learn Random Forest model to predict the digit 0–9.

## Features

- Drag-and-drop or file-picker image upload
- Image preview before classification
- Automatic grayscale conversion, inversion, cropping, resizing, and centering
- REST endpoint for uploaded-image classification
- React interface with loading, success, and error states

## Project Structure

```text
.
├── backend/
│   ├── main.py           # FastAPI application and prediction endpoint
│   ├── model.py          # MNIST data loading and model training
│   ├── mnist_model.pkl   # Serialized trained model
│   └── requirements.txt  # Python dependencies
└── frontend/
    ├── src/
    │   ├── App.jsx       # User interface and API request
    │   └── main.jsx      # React entry point
    └── package.json      # Frontend dependencies and scripts
```

## Requirements

- Python 3.10 or newer
- Node.js 18 or newer
- npm

## Backend Setup

Create and activate a virtual environment:

```bash
python -m venv env
source env/bin/activate
```

Install the Python dependencies:

```bash
python -m pip install -r backend/requirements.txt
```

Start the FastAPI server from the project root:

```bash
uvicorn backend.main:app --reload
```

The API is available at `http://127.0.0.1:8000`. Interactive documentation is provided by Swagger UI at `http://127.0.0.1:8000/docs`.

## Frontend Setup

Install dependencies and start the Vite development server:

```bash
cd frontend
npm install
npm run dev
```

Open the URL printed by Vite, usually `http://localhost:5173`.

By default, the frontend sends requests to `http://127.0.0.1:8000`. To use a different backend URL, create `frontend/.env.local`:

```dotenv
VITE_API_URL=http://127.0.0.1:8000
```

## Prediction API

### `POST /predict-image/`

Accepts an image file as `multipart/form-data`.

```bash
curl -X POST \
  "http://127.0.0.1:8000/predict-image/" \
  -F "file=@backend/digit1.jpeg"
```

Example response:

```json
{
  "prediction": 5
}
```

The backend returns `400 Bad Request` when the upload is not a valid image or no digit can be detected.

## Retraining the Model

`backend/model.py` downloads MNIST from OpenML, splits the data, trains a `RandomForestClassifier`, prints the test score, and overwrites `backend/mnist_model.pkl`.

```bash
python backend/model.py
```

Retraining requires network access the first time MNIST is downloaded and can take several minutes depending on the machine.
