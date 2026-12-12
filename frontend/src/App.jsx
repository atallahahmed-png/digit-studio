import { useEffect, useRef, useState } from "react";

const API_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

function ImageMark() {
  return (
    <svg viewBox="0 0 24 24" aria-hidden="true">
      <rect x="3.5" y="3.5" width="17" height="17" rx="4" />
      <circle cx="8.5" cy="8.5" r="1.5" />
      <path d="m5 18 5-5 3 3 2-2 4 4" />
    </svg>
  );
}

function App() {
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [prediction, setPrediction] = useState(null);
  const [error, setError] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [isDragging, setIsDragging] = useState(false);
  const inputRef = useRef(null);

  useEffect(() => {
    if (!file) {
      setPreviewUrl("");
      return undefined;
    }

    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  function chooseFile(nextFile) {
    setPrediction(null);
    setError("");

    if (!nextFile) return;
    if (!nextFile.type.startsWith("image/")) {
      setFile(null);
      setError("Choose an image file to continue.");
      return;
    }

    setFile(nextFile);
  }

  function handleDrop(event) {
    event.preventDefault();
    setIsDragging(false);
    chooseFile(event.dataTransfer.files[0]);
  }

  async function classifyImage() {
    if (!file || isLoading) return;

    setIsLoading(true);
    setPrediction(null);
    setError("");

    const formData = new FormData();
    formData.append("file", file);

    try {
      const response = await fetch(`${API_URL}/predict-image/`, {
        method: "POST",
        body: formData,
      });
      const result = await response.json();

      if (!response.ok) {
        throw new Error(result.detail || "The image could not be classified.");
      }

      setPrediction(result.prediction);
    } catch (requestError) {
      setError(
        requestError.message ||
          "Could not reach the classifier. Check that the backend is running.",
      );
    } finally {
      setIsLoading(false);
    }
  }

  function reset() {
    setFile(null);
    setPrediction(null);
    setError("");
    if (inputRef.current) inputRef.current.value = "";
  }

  return (
    <main className="page-shell">
      <header className="topbar">
        <a className="brand" href="/" aria-label="Digit Studio home">
          <span className="brand-mark">D</span>
          <span>digit<span className="brand-light">studio</span></span>
        </a>
        <span className="model-status">
          <span className="status-dot" />
          MNIST model
        </span>
      </header>

      <section className="workspace">
        <div className="intro">
          <p className="eyebrow">HANDWRITING RECOGNITION</p>
          <h1>What number<br />do you see?</h1>
          <p className="intro-copy">
            Give your handwritten digit a moment in the spotlight. Upload an
            image and let the model take a guess.
          </p>
        </div>

        <section className="classifier-card" aria-label="Digit classifier">
          <div
            className={`upload-zone${isDragging ? " is-dragging" : ""}${file ? " has-file" : ""}`}
            onDragEnter={(event) => {
              event.preventDefault();
              setIsDragging(true);
            }}
            onDragOver={(event) => event.preventDefault()}
            onDragLeave={(event) => {
              if (!event.currentTarget.contains(event.relatedTarget)) {
                setIsDragging(false);
              }
            }}
            onDrop={handleDrop}
          >
            <input
              ref={inputRef}
              className="file-input"
              type="file"
              accept="image/*"
              aria-label="Choose an image of a handwritten digit"
              onChange={(event) => chooseFile(event.target.files[0])}
            />
            {previewUrl ? (
              <img className="image-preview" src={previewUrl} alt="Selected digit" />
            ) : (
              <div className="upload-prompt">
                <span className="upload-icon"><ImageMark /></span>
                <p className="upload-title">Drop your image here</p>
                <p className="upload-subtitle">or browse files from your device</p>
                <button
                  className="browse-button"
                  type="button"
                  onClick={() => inputRef.current?.click()}
                >
                  Choose an image
                </button>
              </div>
            )}
            {file && (
              <div className="file-label">
                <span>{file.name}</span>
                <button type="button" onClick={reset} aria-label="Remove selected image">
                  ×
                </button>
              </div>
            )}
          </div>

          <div className="card-footer">
            <p className="file-hint">PNG, JPG, WEBP · Any image with a digit</p>
            <button
              className="classify-button"
              type="button"
              disabled={!file || isLoading}
              onClick={classifyImage}
            >
              {isLoading ? (
                <>
                  <span className="spinner" />
                  Thinking…
                </>
              ) : (
                <>
                  Classify digit <span aria-hidden="true">→</span>
                </>
              )}
            </button>
          </div>

          {(prediction !== null || error) && (
            <div
              className={`result-panel${error ? " is-error" : ""}`}
              role={error ? "alert" : "status"}
            >
              {error ? (
                <>
                  <span className="result-symbol">!</span>
                  <p>{error}</p>
                </>
              ) : (
                <>
                  <span className="result-caption">THE MODEL THINKS IT'S</span>
                  <span className="result-digit">{prediction}</span>
                  <span className="result-caption">Nice and clear.</span>
                </>
              )}
            </div>
          )}
        </section>

        <p className="privacy-note">
          Your image is sent to the local classifier and isn’t stored.
        </p>
      </section>

      <footer className="page-footer">
        <span>Digit Studio</span>
        <span>One image · One prediction</span>
      </footer>
    </main>
  );
}

export default App;
